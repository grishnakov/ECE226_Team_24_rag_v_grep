from __future__ import annotations

import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from grep_search.tools import grep_manual
from hybrid_single_pass.retrievers import BM25, Embedder, Reranker
from hybrid_single_pass.vector_stores import Chroma, FaissFlat, SqliteVec
from shared.corpus import chunk_doc_text, load_chunks, load_scope
from shared.paths import CHROMA, INDEX, RESULTS


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def main():
    choice = json.load(open(RESULTS / "retrieval" / "choice.json"))
    embs = sorted({choice["V1"]["embedder"], choice["V2"]["embedder"]})
    sc = load_scope("main")
    chunks = sc.chunks if sc.chunks is not None else load_chunks(256)
    texts = [chunk_doc_text(c) for c in chunks]
    n = len(chunks)
    base = {"scope": sc.name, "n_chunks": n, "corpus_tokens": int(sum(c["tokens"] for c in chunks))}
    rows = []

    files = sorted(sc.corpus.glob("*.md"))
    t0 = time.perf_counter()
    f = files[len(files) // 2]
    INDEX.mkdir(parents=True, exist_ok=True)
    tmp = INDEX / "rewrite_probe.md"
    tmp.write_text(f.read_text() + "\nRevision note.\n")
    rewrite_ms = (time.perf_counter() - t0) * 1e3
    tmp.unlink()
    g = [ms(lambda: grep_manual(p, corpus=sc.corpus))
         for p in ["relay", "VE\\.Bus", "error.*#\\d+", "firmware", "Modbus", "temperature"] * 3]
    rows.append({**base, "side": "grep", "component": "ripgrep corpus", "build_s": 0.0,
                 "update_one_section_s": rewrite_ms / 1e3, "disk_mb": dir_bytes(sc.corpus) / 1e6,
                 "gpu_mem_gb": 0.0, "load_s": 0.0, "query_ms_p50": float(np.median(g))})

    t0 = time.perf_counter()
    bm = BM25(chunks)
    b = time.perf_counter() - t0
    rows.append({**base, "side": "deterministic", "component": "BM25 (bm25s)", "build_s": b,
                 "update_one_section_s": b, "disk_mb": 0.0, "gpu_mem_gb": 0.0, "load_s": 0.0,
                 "query_ms_p50": float(np.median([ms(lambda: bm.search("relay current rating", 50)) for _ in range(20)]))})

    sec_ids = [c["section_id"] for c in chunks]
    mid = sec_ids[n // 3]
    changed = [i for i, s in enumerate(sec_ids) if s == mid]
    for e in embs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m0 = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        emb = Embedder(e)
        emb.encode_query("warm up")
        load = time.perf_counter() - t0
        mem_model = (torch.cuda.memory_allocated() - m0) / 1e9
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        E = emb.encode_docs(texts)
        torch.cuda.synchronize()
        emb_s = time.perf_counter() - t0
        peak = (torch.cuda.max_memory_allocated() - m0) / 1e9
        t0 = time.perf_counter()
        emb.encode_docs([texts[i] + " Revision note." for i in changed])
        upd_emb = time.perf_counter() - t0
        q = emb.encode_query("What is the maximum current of the relay?")
        for store in ("faiss-flat", "chromadb", "sqlite-vec"):
            t0 = time.perf_counter()
            if store == "faiss-flat":
                ix = FaissFlat(E)
                disk = E.nbytes
            elif store == "chromadb":
                ix = Chroma(E, f"fixed_{e}_{sc.name}")
                disk = dir_bytes(CHROMA / f"fixed_{e}_{sc.name}")
            else:
                ix = SqliteVec(E, f"fixed_{e}_{sc.name}")
                disk = (INDEX / f"vec_fixed_{e}_{sc.name}.db").stat().st_size
            build = time.perf_counter() - t0
            t0 = time.perf_counter()
            if store == "chromadb":
                ix.col.upsert(ids=[str(i) for i in changed], embeddings=E[changed])
            elif store == "sqlite-vec":
                ix.db.executemany("update v set embedding = ? where rowid = ?", [(E[i].tobytes(), i) for i in changed])
                ix.db.commit()
            else:
                ix = FaissFlat(E)
            upd_store = time.perf_counter() - t0
            qms = float(np.median([ms(lambda: ix.search(q, 50)) for _ in range(30)]))
            rows.append({**base, "side": "vector", "component": f"{e} + {store}", "embedder": e, "store": store,
                         "load_s": load, "gpu_mem_gb": mem_model, "gpu_peak_gb": peak, "embed_corpus_s": emb_s,
                         "build_s": emb_s + build, "store_build_s": build,
                         "update_one_section_s": upd_emb + upd_store, "changed_chunks": len(changed),
                         "disk_mb": disk / 1e6, "query_ms_p50": qms})
            print(rows[-1]["component"], {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)},
                  flush=True)
        del emb
    gc.collect()
    torch.cuda.empty_cache()
    m0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    rr = Reranker()
    rr.rerank("warm up", [(0, 0.0), (1, 0.0)], chunks, 2)
    rows.append({**base, "side": "vector", "component": "bge-reranker-v2-m3", "load_s": time.perf_counter() - t0,
                 "gpu_mem_gb": (torch.cuda.memory_allocated() - m0) / 1e9, "build_s": 0.0,
                 "update_one_section_s": 0.0, "disk_mb": 0.0,
                 "query_ms_p50": float(np.median([ms(lambda: rr.rerank("relay current", [(i, 0.0) for i in range(20)],
                                                                       chunks, 5)) for _ in range(10)]))})
    del rr
    shutil.rmtree(CHROMA, ignore_errors=True)
    for e in embs:
        (INDEX / f"vec_fixed_{e}_{sc.name}.db").unlink(missing_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "fixed_costs.csv", index=False)
    cols = ["component", "load_s", "gpu_mem_gb", "build_s", "update_one_section_s", "disk_mb", "query_ms_p50"]
    print(df[cols].round(3).to_markdown(index=False))


if __name__ == "__main__":
    main()

