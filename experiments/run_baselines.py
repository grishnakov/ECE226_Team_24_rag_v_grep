from __future__ import annotations

import argparse
import json
import random
import re

from hybrid_single_pass.pipeline import SYS_RAG, closed_book, single_pass
from hybrid_single_pass.raft.make_data import RAFT_SYS
from hybrid_single_pass.retrievers import Retriever
from shared import llm
from shared.agent import chat
from shared.grading import contains, final_answer, is_abstain, quote_covered
from shared.paths import TRACES
from shared.runner import load_qa, print_summary, run_arm, summarize
from shared.trace import Trace


def counterfactual(item: dict, chunks_by_id: dict) -> dict | None:
    if item["qtype"] in ("unanswerable", "multihop") or len(item["gold_chunks"]) != 1:
        return None
    text = chunks_by_id[item["gold_chunks"][0]]["text"]
    for alias in sorted(item["must_contain"][0], key=len, reverse=True):
        if not re.search(r"\d", alias) or alias not in text or len(re.sub(r"\D", "", alias)) == 0:
            continue

        def bump(mt):
            d = (int(mt.group()) + 3) % 10
            lead = mt.start() == 0 or not mt.string[mt.start() - 1].isdigit()
            return str(7 if (d == 0 and lead) else d)
        new = re.sub(r"\d", bump, alias)
        if new == alias or new in text:
            continue
        return {"orig": alias, "new": new, "text": text.replace(alias, new)}
    return None


class CtxBuilder:
    def __init__(self, ret: Retriever, seed: int = 226):
        self.ret = ret
        self.by_id = {c["chunk_id"]: (i, c) for i, c in enumerate(ret.chunks)}
        self.rng = random.Random(seed)

    def distractors(self, item: dict, n: int = 4) -> list[int]:
        ids, _ = self.ret.search(item["question"], "hybrid", 30)
        gold = {self.by_id[g][0] for g in item["gold_chunks"]}
        out = []
        for i in ids:
            if i in gold:
                continue
            if any(quote_covered(q, self.ret.chunks[i]["text"]) for q in item["evidence_quotes"]):
                continue
            out.append(i)
            if len(out) == n:
                break
        return out

    def render(self, parts: list[tuple[str, str]]) -> str:
        return "\n\n".join(f"[Excerpt {n + 1}] [{sec}]\n{txt}" for n, (sec, txt) in enumerate(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--port", type=int, default=0, help="register --model on this port (qwen27 is on :8101)")
    ap.add_argument("--no-think-kw", action="store_true", help="do not send chat_template_kwargs enable_thinking=false")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parts", default="c1,probes")
    ap.add_argument("--prompt", default="rag", choices=["rag", "raft"],
                    help="raft: the RAFT training system prompt for all context prompts (RAFT-tuned readers)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--run", default="", help="results/traces/<run>; default baseline_<model>")
    a = ap.parse_args()
    if a.port:
        llm.register(a.model, a.port, a.model, {} if a.no_think_kw else {"enable_thinking": False})
    m, mt = a.model, a.max_tokens
    system = RAFT_SYS if a.prompt == "raft" else SYS_RAG
    run = a.run or f"baseline_{m}"
    items = load_qa()
    ret = Retriever(256, "qwen3-emb")
    parts = a.parts.split(",")

    if "c1" in parts:
        for name, fn in [("C1_closed", lambda q: closed_book(m, q, max_tokens=mt)),
                         ("C1_hybrid_k5", lambda q: single_pass(m, q, ret, "hybrid", "C1_hybrid_k5", k=5,
                                                                max_tokens=mt, system=system))]:
            print_summary(name, summarize(run_arm(run, name, fn, items, a.workers)))

    if "probes" in parts:
        cb = CtxBuilder(ret)
        ans_items = [q for q in items if q["qtype"] != "unanswerable"]
        plan = {}
        for q in ans_items:
            d = cb.distractors(q)
            gold = [cb.by_id[g][1] for g in q["gold_chunks"]]
            slot = cb.rng.randrange(len(d) + 1)
            cf = counterfactual(q, {g: cb.by_id[g][1] for g in q["gold_chunks"]})
            plan[q["id"]] = {"d": d, "gold": gold, "slot": slot, "cf": cf}
        (TRACES / run).mkdir(parents=True, exist_ok=True)
        json.dump({k: {"d": v["d"], "slot": v["slot"], "cf": v["cf"] and {x: v["cf"][x] for x in ("orig", "new")}}
                   for k, v in plan.items()}, open(TRACES / run / "c5_plan.json", "w"))

        def context(q, cond):
            p = plan[q["id"]]
            D = [(ret.chunks[i]["section"], ret.chunks[i]["text"]) for i in p["d"]]
            G = [(g["section"], g["text"]) for g in p["gold"]]
            if cond == "oracle":
                return G
            if cond == "oracle+dist":
                return D[:p["slot"]] + G + D[p["slot"]:]
            if cond == "cf_oracle":
                return D[:p["slot"]] + [(G[0][0], p["cf"]["text"])] + D[p["slot"]:]
            raise ValueError(cond)

        def make(cond):
            def fn(q):
                tr = Trace(f"C5_{cond}", q["id"])
                user = f"Manual excerpts:\n\n{cb.render(context(q, cond))}\n\nQuestion: {q['question']}"
                c = chat(m, [{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=mt)
                tr.add_call(m, "answer", c)
                tr.answer = c.content.strip()
                tr.wall = sum(x["total"] for x in tr.calls)
                return tr
            return fn

        for cond in ("oracle", "oracle+dist"):
            print_summary(f"C5_{cond}", summarize(run_arm(run, f"C5_{cond}", make(cond), ans_items, a.workers)))
        cf_items = [q for q in ans_items if plan[q["id"]]["cf"]]
        rows = run_arm(run, "C5_cf_oracle", make("cf_oracle"), cf_items, a.workers)
        fol = [contains(final_answer(r["answer"]), plan[r["qid"]]["cf"]["new"]) for r in rows]
        pri = [contains(final_answer(r["answer"]), plan[r["qid"]]["cf"]["orig"]) and not f for r, f in zip(rows, fol)]
        print_summary("C5_cf_oracle", {"n": len(rows), "follow_rate": sum(fol) / max(1, len(rows)),
                                       "prior_rate": sum(pri) / max(1, len(rows)),
                                       "abstain_rate": sum(is_abstain(r["answer"]) for r in rows) / max(1, len(rows))})


if __name__ == "__main__":
    main()

