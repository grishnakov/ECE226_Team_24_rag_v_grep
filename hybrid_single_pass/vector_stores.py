from __future__ import annotations

import shutil
import sqlite3

import numpy as np

from hybrid_single_pass.retrievers import FaissFlat
from shared.paths import CHROMA, INDEX

__all__ = ["FaissFlat", "FaissHNSW", "TorchFlat", "Chroma", "SqliteVec"]


class FaissHNSW:
    name = "faiss-hnsw32"

    def __init__(self, E: np.ndarray, ef_search: int = 64):
        import faiss
        self.index = faiss.IndexHNSWFlat(E.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = 80
        self.index.add(E)
        self.index.hnsw.efSearch = ef_search

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        D, I = self.index.search(q, k)
        return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]


class TorchFlat:
    name = "torch-gpu-flat"

    def __init__(self, E: np.ndarray):
        import torch
        self.torch = torch
        self.E = torch.from_numpy(E).to("cuda", dtype=torch.float16)

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        t = self.torch
        qv = t.from_numpy(q).to("cuda", dtype=t.float16)
        s, i = t.topk((qv @ self.E.T)[0], k)
        s, i = s.float().cpu().numpy(), i.cpu().numpy()
        return [(int(a), float(b)) for a, b in zip(i, s)]


class Chroma:
    name = "chromadb"

    def __init__(self, E: np.ndarray, tag: str):
        import chromadb
        path = CHROMA / tag
        if path.exists():
            shutil.rmtree(path)
        self.client = chromadb.PersistentClient(path=str(path))
        self.col = self.client.create_collection("chunks", metadata={"hnsw:space": "ip"})
        ids = [str(i) for i in range(E.shape[0])]
        for s in range(0, len(ids), 4096):
            self.col.add(ids=ids[s:s + 4096], embeddings=E[s:s + 4096])

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        r = self.col.query(query_embeddings=q, n_results=k)
        return [(int(i), 1.0 - float(d)) for i, d in zip(r["ids"][0], r["distances"][0])]


class SqliteVec:
    name = "sqlite-vec"

    def __init__(self, E: np.ndarray, tag: str):
        import sqlite_vec
        path = INDEX / f"vec_{tag}.db"
        INDEX.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        self.db = sqlite3.connect(str(path))
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.db.execute(f"create virtual table v using vec0(embedding float[{E.shape[1]}] distance_metric=cosine)")
        self.db.executemany("insert into v(rowid, embedding) values (?, ?)",
                            [(i, E[i].tobytes()) for i in range(E.shape[0])])
        self.db.commit()

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        rows = self.db.execute("select rowid, distance from v where embedding match ? and k = ? order by distance",
                               (q[0].tobytes(), k)).fetchall()
        return [(int(r), 1.0 - float(d)) for r, d in rows]

