from __future__ import annotations

import time

from hybrid_single_pass.retrievers import Retriever
from shared.agent import MAX_TOKENS, agent_loop, sys_prompt
from shared.corpus import MAIN_LABEL
from shared.trace import ToolResult, Trace, fmt_chunks

B_VEC = ("search_manual is a semantic + keyword search that returns the 5 most relevant passages for a "
         "natural-language query. Reformulate and search again if the results do not answer the question.")
B_BM25 = ("search_manual is a keyword (BM25) search over the documentation that returns the 5 best-matching passages. "
          "Use the exact words likely to appear in the documentation; reformulate with other keywords if the results "
          "do not answer the question.")

T_SEARCH = {"type": "function", "function": {
    "name": "search_manual",
    "description": "Semantic + keyword search over the manual; returns the 5 most relevant passages.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
T_SEARCH_KW = {"type": "function", "function": {
    "name": "search_manual",
    "description": "Keyword (BM25) search; returns the 5 best-matching passages.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}


def search_agent(model: str, q: dict, ret: Retriever, mode: str, arm: str, doc_label: str = MAIN_LABEL,
                 max_tokens: int = MAX_TOKENS) -> Trace:
    tr = Trace(arm, q["id"])
    tool = T_SEARCH_KW if mode == "bm25" else T_SEARCH

    def execute(name, args):
        if name != "search_manual":
            return ToolResult(f"error: unknown tool {name}", "", 0, False)
        ids, tm = ret.search(str(args.get("query", "")), mode, 5)
        tr.retrieved.extend(ret.chunks[i]["chunk_id"] for i in ids)
        return ToolResult(fmt_chunks(ret.chunks, ids) or "no results",
                          "\n".join(ret.chunks[i]["text"] for i in ids), len(ids), False)

    t0 = time.perf_counter()
    tr.answer = agent_loop(model, sys_prompt(doc_label, B_BM25 if mode == "bm25" else B_VEC), q["question"], [tool],
                           execute, tr, max_tokens=max_tokens)
    tr.wall = time.perf_counter() - t0
    return tr

