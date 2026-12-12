from __future__ import annotations

import os
import time

import numpy as np

from shared.corpus import chunk_doc_text, load_chunks
from shared.paths import INDEX, MODELS

EMBEDDERS = {
    "bge-small": (MODELS / "bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    "embeddinggemma": (MODELS / "embeddinggemma-300m", "task: search result | query: ", "title: none | text: "),
    "embeddinggemma2": (MODELS / "embeddinggemma-2", "task: search result | query: ", "title: none | text: "),
    "qwen3-emb": (MODELS / "Qwen3-Embedding-0.6B",
                  "Instruct: Given a question about a product manual, retrieve passages that answer it\nQuery:", ""),
}
RERANKER = MODELS / "bge-reranker-v2-m3"


class BM25:
    def __init__(self, chunks: list[dict]):
        import bm25s
        import Stemmer
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25s = bm25s
        corpus = [chunk_doc_text(c) for c in chunks]
        tok = bm25s.tokenize(corpus, stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.model = bm25s.BM25()
        self.model.index(tok, show_progress=False)
        self.n = len(chunks)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = self.bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, show_progress=False)
        if not q.vocab:
            return []
        res, scores = self.model.retrieve(q, k=min(k, self.n), show_progress=False)
        return [(int(i), float(s)) for i, s in zip(res[0], scores[0]) if s > 0]


class Embedder:
    def __init__(self, name: str, device: str | None = None):
        device = device or os.environ.get("RAG_EMBED_DEVICE", "cuda")
        import torch
        from sentence_transformers import SentenceTransformer
        path, self.qp, self.dp = EMBEDDERS[name]
        self.name = name
        kw = {"model_kwargs": {"torch_dtype": torch.bfloat16}} if (name != "bge-small" and device != "cpu") else {}
        self.model = SentenceTransformer(str(path), device=device, **kw)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode_docs(self, texts: list[str], bs: int = 32) -> np.ndarray:
        return self.model.encode([self.dp + t for t in texts], batch_size=bs, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def encode_query(self, q: str) -> np.ndarray:
        return self.model.encode([self.qp + q], normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)


def doc_embeddings(emb: Embedder, chunks: list[dict], L: int, tag: str = "") -> np.ndarray:
    INDEX.mkdir(parents=True, exist_ok=True)
    p = INDEX / f"emb_{emb.name}_{L}{tag}.npy"
    if p.exists():
        E = np.load(p)
        if E.shape[0] == len(chunks):
            return E
    E = emb.encode_docs([chunk_doc_text(c) for c in chunks])
    np.save(p, E)
    return E


class FaissFlat:
    name = "faiss-flat"

    def __init__(self, E: np.ndarray):
        import faiss
        self.index = faiss.IndexFlatIP(E.shape[1])
        self.index.add(E)

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        D, I = self.index.search(q, k)
        return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]


def rrf(*rankings: list[tuple[int, float]], k: int = 60, top: int = 10) -> list[tuple[int, float]]:
    s: dict[int, float] = {}
    for r in rankings:
        for rank, (i, _) in enumerate(r):
            s[i] = s.get(i, 0.0) + 1.0 / (k + rank + 1)
    return sorted(s.items(), key=lambda x: -x[1])[:top]


def wfuse(sparse: list[tuple[int, float]], dense: list[tuple[int, float]], alpha: float = 0.7,
          top: int = 10) -> list[tuple[int, float]]:
    def mm(r):
        if not r:
            return {}
        v = [x for _, x in r]
        lo, hi = min(v), max(v)
        return {i: (x - lo) / (hi - lo) if hi > lo else 1.0 for i, x in r}
    a, b = mm(dense), mm(sparse)
    s = {i: alpha * a.get(i, 0.0) + (1 - alpha) * b.get(i, 0.0) for i in set(a) | set(b)}
    return sorted(s.items(), key=lambda x: -x[1])[:top]


class Reranker:
    def __init__(self, device: str | None = None):
        device = device or os.environ.get("RAG_EMBED_DEVICE", "cuda")
        import torch
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(str(RERANKER), device=device,
                                  model_kwargs={"torch_dtype": torch.bfloat16 if device != "cpu" else torch.float32},
                                  max_length=512)

    def rerank(self, query: str, cands: list[tuple[int, float]], chunks: list[dict], top: int) -> list[tuple[int, float]]:
        if not cands:
            return []
        scores = self.model.predict([(query, chunk_doc_text(chunks[i])) for i, _ in cands], batch_size=32,
                                    show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))[:top]
        return [(cands[j][0], float(scores[j])) for j in order]


class Retriever:
    def __init__(self, L: int = 256, embedder: str | None = "qwen3-emb", rerank: bool = False,
                 chunks: list[dict] | None = None, tag: str = "", alpha: float = 0.7):
        self.L = L
        self.alpha = alpha
        self.chunks = chunks if chunks is not None else load_chunks(L)
        self.bm25 = BM25(self.chunks)
        self.emb = Embedder(embedder) if embedder else None
        if self.emb:
            self.E = doc_embeddings(self.emb, self.chunks, L, tag)
            self.index = FaissFlat(self.E)
            for _ in range(3):
                self.emb.encode_query("warm up")
        self.reranker = Reranker() if rerank else None
        if self.reranker:
            self.reranker.rerank("warm up", [(0, 0.0), (1, 0.0)], self.chunks, 2)

    def search(self, query: str, mode: str, k: int) -> tuple[list[int], dict]:
        t = {}
        t0 = time.perf_counter()
        if mode == "bm25":
            r = self.bm25.search(query, k)
            t["sparse_ms"] = (time.perf_counter() - t0) * 1e3
        elif mode == "dense":
            q = self.emb.encode_query(query)
            t["embed_ms"] = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            r = self.index.search(q, k)
            t["search_ms"] = (time.perf_counter() - t1) * 1e3
        elif mode == "dense_rerank":
            q = self.emb.encode_query(query)
            t["embed_ms"] = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            r = self.index.search(q, max(20, k))
            t["search_ms"] = (time.perf_counter() - t1) * 1e3
            t2 = time.perf_counter()
            r = self.reranker.rerank(query, r, self.chunks, k)
            t["rerank_ms"] = (time.perf_counter() - t2) * 1e3
        elif mode in ("hybrid", "hybrid_rerank", "wfuse", "wfuse_rerank"):
            depth = max(50, k)
            q = self.emb.encode_query(query)
            t["embed_ms"] = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            d = self.index.search(q, depth)
            s = self.bm25.search(query, depth)
            top = 20 if mode.endswith("_rerank") else k
            r = wfuse(s, d, self.alpha, top) if mode.startswith("wfuse") else rrf(s, d, top=top)
            t["search_ms"] = (time.perf_counter() - t1) * 1e3
            if mode.endswith("_rerank"):
                t2 = time.perf_counter()
                r = self.reranker.rerank(query, r, self.chunks, k)
                t["rerank_ms"] = (time.perf_counter() - t2) * 1e3
        else:
            raise ValueError(mode)
        t["total_ms"] = (time.perf_counter() - t0) * 1e3
        return [i for i, _ in r[:k]], t

