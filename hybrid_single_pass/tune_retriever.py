from __future__ import annotations

import json

import numpy as np
import pandas as pd

from hybrid_single_pass.retrievers import Reranker, Retriever
from shared.grading import quote_covered
from shared.paths import RESULTS, TEACHER_QA
from shared.runner import load_qa

OUT = RESULTS / "retrieval"
KS = (1, 3, 5, 10)
ALPHAS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
EMBS = ("bge-small", "embeddinggemma", "embeddinggemma2", "qwen3-emb")


def dev_items() -> list[dict]:
    rows = [json.loads(l) for l in open(TEACHER_QA)]
    return [{"id": f"dev_{i:04d}", "qtype": "dev", "question": r["question"], "evidence_quotes": [r["quote"]]}
            for i, r in enumerate(rows)]


def evaluate(ret: Retriever, items: list[dict], mode: str, cover: dict) -> dict:
    lat, ev, mrr = [], {k: [] for k in KS}, []
    for q in items:
        ids, tm = ret.search(q["question"], mode, max(KS))
        lat.append(tm["total_ms"])
        for k in KS:
            top = set(ids[:k])
            ev[k].append(np.mean([1.0 if (cv & top) else 0.0 for cv in cover[q["id"]]]))
        anyc = set().union(*cover[q["id"]])
        mrr.append(next((1.0 / (r + 1) for r, i in enumerate(ids[:10]) if i in anyc), 0.0))
    row = {"n": len(items), "mrr10": float(np.mean(mrr)), "ms_p50": float(np.median(lat))}
    row.update({f"ev@{k}": float(np.mean(ev[k])) for k in KS})
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {"dev": dev_items(), "test": [q for q in load_qa() if q["qtype"] != "unanswerable"]}
    rets = {e: Retriever(256, e) for e in EMBS}
    reranker = Reranker()
    for r in rets.values():
        r.reranker = reranker
    chunks = rets["qwen3-emb"].chunks
    results = {}
    for split, items in sets.items():
        cover = {q["id"]: [set(i for i, c in enumerate(chunks) if quote_covered(e, c["text"], 0.6))
                           for e in q["evidence_quotes"]] for q in items}
        items = [q for q in items if all(cover[q["id"]])]
        rows = []
        methods = [("bm25", "bm25", "qwen3-emb", None)]
        for e in EMBS:
            methods += [(f"dense:{e}", "dense", e, None), (f"rrf:{e}", "hybrid", e, None),
                        (f"dense+rr:{e}", "dense_rerank", e, None), (f"rrf+rr:{e}", "hybrid_rerank", e, None)]
            methods += [(f"wfuse{a}:{e}", "wfuse", e, a) for a in ALPHAS]
            methods += [(f"wfuse{a}+rr:{e}", "wfuse_rerank", e, a) for a in (0.5, 0.7, 0.9)]
        for name, mode, e, a in methods:
            ret = rets[e]
            if a is not None:
                ret.alpha = a
            row = evaluate(ret, items, mode, cover)
            row.update({"split": split, "method": name, "mode": mode, "embedder": e, "alpha": a})
            rows.append(row)
            print(f"{split} {name:28s} ev@1={row['ev@1']:.3f} ev@5={row['ev@5']:.3f} mrr={row['mrr10']:.3f} "
                  f"ms={row['ms_p50']:.1f}", flush=True)
        results[split] = pd.DataFrame(rows)
        results[split].to_csv(OUT / f"{split}.csv", index=False)

    dev = results["dev"]

    def best(d):
        return d.sort_values(["ev@5", "mrr10"], ascending=False).iloc[0]
    single = best(dev[dev["mode"] == "dense"])
    top = best(dev[dev["mode"] != "bm25"])
    choice = {"V1": {"embedder": single["embedder"], "mode": "dense"},
              "V2": {"embedder": top["embedder"], "mode": top["mode"],
                     "alpha": None if pd.isna(top["alpha"]) else float(top["alpha"])}}
    json.dump(choice, open(OUT / "choice.json", "w"), indent=1)
    print(json.dumps(choice))


if __name__ == "__main__":
    main()

