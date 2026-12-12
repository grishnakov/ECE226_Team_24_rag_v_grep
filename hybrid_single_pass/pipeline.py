from __future__ import annotations

import time

from hybrid_single_pass.retrievers import Retriever
from shared.agent import chat
from shared.corpus import MAIN_LABEL
from shared.trace import NOT_STATED, Trace, fmt_chunks

SYS_RAG = (
    "You answer questions about the Victron Energy Cerbo GX / GX device manual. Use ONLY the manual excerpts "
    "provided. Answer in 1-3 sentences and include exact values, names and menu paths as written in the manual. "
    f"If the excerpts do not contain the answer, reply exactly: \"{NOT_STATED}\""
)
SYS_CLOSED = (
    "You answer questions about the Victron Energy Cerbo GX / GX device. Answer in 1-3 sentences with exact "
    f"values. If you do not know, reply exactly: \"{NOT_STATED}\""
)


def closed_book(model: str, q: dict, arm: str = "C1_closed", max_tokens: int = 200) -> Trace:
    tr = Trace(arm, q["id"])
    t0 = time.perf_counter()
    c = chat(model, [{"role": "system", "content": SYS_CLOSED}, {"role": "user", "content": q["question"]}],
             max_tokens=max_tokens)
    tr.add_call(model, "answer", c)
    tr.answer = c.content.strip()
    tr.wall = time.perf_counter() - t0
    return tr


def single_pass(model: str, q: dict, ret: Retriever, mode: str, arm: str, k: int = 5, max_tokens: int = 200,
                system: str = SYS_RAG, doc_label: str = MAIN_LABEL) -> Trace:
    tr = Trace(arm, q["id"])
    t0 = time.perf_counter()
    ids, tm = ret.search(q["question"], mode, k)
    tr.retrieval_ms = tm["total_ms"]
    t1 = time.perf_counter()
    ctx = fmt_chunks(ret.chunks, ids)
    user = f"Manual excerpts:\n\n{ctx}\n\nQuestion: {q['question']}"
    tm["build_ms"] = (time.perf_counter() - t1) * 1e3
    tr.tools.append({"name": "retrieve", "timings": tm})
    tr.retrieved = [ret.chunks[i]["chunk_id"] for i in ids]
    tr.seen_large = "\n".join(ret.chunks[i]["text"] for i in ids)
    sysm = system.replace(MAIN_LABEL, doc_label)
    c = chat(model, [{"role": "system", "content": sysm}, {"role": "user", "content": user}], max_tokens=max_tokens)
    tr.add_call(model, "answer", c)
    tr.answer = c.content.strip()
    tr.wall = time.perf_counter() - t0
    return tr

