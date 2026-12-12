from __future__ import annotations

import argparse
import time
import uuid

import pandas as pd

from hybrid_single_pass.pipeline import SYS_RAG
from hybrid_single_pass.retrievers import Retriever
from shared import llm
from shared.paths import RESULTS
from shared.runner import load_qa
from shared.trace import fmt_chunks

OUT = RESULTS / "context_injection"


def one(model: str, ret: Retriever, q: dict, k: int, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    if k:
        ids, tm = ret.search(q["question"], "hybrid", k)
    else:
        ids, tm = [], {"embed_ms": 0.0, "search_ms": 0.0, "total_ms": 0.0}
    t1 = time.perf_counter()
    ctx = fmt_chunks(ret.chunks, ids)
    nonce = f"[request {uuid.uuid4().hex[:12]}]\n"
    user = nonce + (f"Manual excerpts:\n\n{ctx}\n\nQuestion: {q['question']}" if ids else f"Question: {q['question']}")
    msgs = [{"role": "system", "content": SYS_RAG}, {"role": "user", "content": user}]
    build_ms = (time.perf_counter() - t1) * 1e3
    c = llm.chat(model, msgs, max_tokens=max_tokens, ignore_eos=True)
    return {"model": model, "qid": q["id"], "k": k, "L": ret.L, "max_tokens": max_tokens,
            "embed_ms": tm.get("embed_ms", 0.0), "search_ms": tm.get("search_ms", 0.0), "build_ms": build_ms,
            "ttft_ms": c.ttft * 1e3, "decode_ms": c.decode_time * 1e3, "total_ms": (time.perf_counter() - t0) * 1e3,
            "prompt_tokens": c.prompt_tokens, "cached_tokens": c.cached_tokens, "completion_tokens": c.completion_tokens,
            "ctx_tokens_est": sum(ret.chunks[i]["tokens"] for i in ids), "error": c.error}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen27")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--nq", type=int, default=16)
    a = ap.parse_args()
    if a.port:
        llm.register(a.model, a.port, a.model, {"enable_thinking": False})
    OUT.mkdir(parents=True, exist_ok=True)
    items = [q for q in load_qa() if q["qtype"] != "unanswerable"]
    items = items[:: max(1, len(items) // a.nq)][: a.nq]
    rows = []
    for L in (128, 256, 512):
        ret = Retriever(L, "qwen3-emb")
        for _ in range(3):
            one(a.model, ret, items[0], 5, 16)
        for k in (0, 1, 3, 5, 10, 20):
            for mt in (32, 128):
                for q in items:
                    rows.append(one(a.model, ret, q, k, mt))
                d = pd.DataFrame(rows[-len(items):])
                print(f"{a.model} L={L} k={k:2d} out={mt:3d}: prompt={d.prompt_tokens.mean():6.0f} "
                      f"cached={d.cached_tokens.mean():5.0f} ttft={d.ttft_ms.median():7.1f}ms "
                      f"decode={d.decode_ms.median():7.0f}ms retr={d.embed_ms.median() + d.search_ms.median():5.1f}ms",
                      flush=True)
        del ret
    pd.DataFrame(rows).to_csv(OUT / f"{a.model}_sweep.csv", index=False)


if __name__ == "__main__":
    main()

