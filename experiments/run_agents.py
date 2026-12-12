from __future__ import annotations

import argparse
import json

from agentic_vector_search.agent import search_agent
from grep_search.agent import grep_agent
from grep_search.variants import gen_then_grep, lean_grep_agent, toc_agent
from hybrid_single_pass.pipeline import single_pass
from hybrid_single_pass.retrievers import Retriever
from shared import llm
from shared.agent import MAX_TOKENS
from shared.corpus import load_scope
from shared.paths import RESULTS
from shared.runner import load_qa, print_summary, run_arm, strided, summarize

ARM_NAMES = {"V2": "V2_best", "V3": "V3_agent_vec", "D4": "D4_agent_bm25", "D1": "D1_grep", "D2": "D2_lean_grep",
             "D3": "D3_gen_grep", "D5": "D5_toc"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="qwen27", help="served model name")
    ap.add_argument("--port", type=int, default=0, help="register --reader on this port (qwen27 is on :8101)")
    ap.add_argument("--no-think-kw", action="store_true", help="do not send chat_template_kwargs enable_thinking=false")
    ap.add_argument("--arms", default="V2,V3,D1,D4")
    ap.add_argument("--scope", default="main", choices=["main", "s20"])
    ap.add_argument("--run", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="strided subset of this many questions (latency runs)")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="per model turn (Inkling-2-Mini: 1024)")
    a = ap.parse_args()
    if a.port:
        llm.register(a.reader, a.port, a.reader, {} if a.no_think_kw else {"enable_thinking": False})
    m, mt = a.reader, a.max_tokens
    run = a.run or (f"agents_{a.reader}" if a.scope == "main" else f"agents_{a.scope}_{a.reader}")
    items = strided(load_qa(), a.limit)
    scope = load_scope(a.scope)
    arms = a.arms.split(",")

    v2 = json.load(open(RESULTS / "retrieval" / "choice.json"))["V2"]
    if any(x in arms for x in ("V2", "V3")):
        ret = Retriever(256, v2["embedder"], rerank=v2["mode"].endswith("rerank"), chunks=scope.chunks, tag=scope.tag)
        if v2.get("alpha") is not None:
            ret.alpha = v2["alpha"]
    else:
        ret = Retriever(256, None, chunks=scope.chunks, tag=scope.tag)
    lab = scope.doc_label
    table = {
        "V2": lambda q: single_pass(m, q, ret, v2["mode"], "V2_best", k=5, max_tokens=mt, doc_label=lab),
        "V3": lambda q: search_agent(m, q, ret, v2["mode"], "V3_agent_vec", lab, max_tokens=mt),
        "D4": lambda q: search_agent(m, q, ret, "bm25", "D4_agent_bm25", lab, max_tokens=mt),
        "D1": lambda q: grep_agent(m, q, scope, max_tokens=mt),
        "D2": lambda q: lean_grep_agent(m, q, scope, max_tokens=mt),
        "D3": lambda q: gen_then_grep(m, q, scope, max_tokens=mt),
        "D5": lambda q: toc_agent(m, q, scope, max_tokens=mt),
    }
    for key in arms:
        name = ARM_NAMES[key]
        print(f"== {run}/{name} ({len(items)} items, {a.workers} workers)", flush=True)
        print_summary(name, summarize(run_arm(run, name, table[key], items, workers=a.workers)))


if __name__ == "__main__":
    main()

