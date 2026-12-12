from __future__ import annotations

import json
import time

from shared.llm import assistant_message
from shared.llm import chat as _llm_chat
from shared.trace import NOT_STATED, ToolResult, Trace

ROUNDS = 6
MAX_TOKENS = 300


def chat(model: str, msgs: list[dict], **kw):
    return _llm_chat(model, [{k: v for k, v in m.items() if not k.startswith("_")} for m in msgs], **kw)


def as_int(x, default: int) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def sys_prompt(doc_label: str, body: str) -> str:
    return (f"You answer questions about {doc_label}. You cannot see the documentation directly; use the "
            f"tools. {body} When you have the answer, reply in 1-3 sentences with exact values, names and menu paths "
            f"as written. If the documentation does not contain the answer after searching, reply exactly: "
            f"\"{NOT_STATED}\"")


def agent_loop(model: str, system: str, user: str, tools: list[dict], execute, tr: Trace,
               max_rounds: int = ROUNDS, max_tokens: int = MAX_TOKENS, compact: bool = False, role: str = "answer",
               keep: dict | None = None) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for rnd in range(max_rounds + 1):
        force = rnd == max_rounds
        c = chat(model, msgs, tools=None if force else tools, max_tokens=max_tokens)
        tr.add_call(model, role, c)
        if c.error:
            return ""
        if not c.tool_calls or force:
            if keep is not None:
                keep["msgs"] = [{k: v for k, v in m.items() if not k.startswith("_")} for m in msgs]
                keep["msgs"].append({"role": "assistant", "content": c.content.strip()})
                keep["tools"] = tools
            return c.content.strip()
        if compact:
            for m in msgs:
                if m["role"] == "tool" and not m.get("_stub") and len(m["content"]) > 160:
                    n = m["content"].count("\n") + 1
                    m["content"] = f"[earlier result omitted to save context: {n} lines; repeat the call if needed]"
                    m["_stub"] = True
        msgs.append(assistant_message(c))
        for i, t in enumerate(c.tool_calls):
            try:
                args = json.loads(t["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise json.JSONDecodeError("not an object", "", 0)
            except json.JSONDecodeError:
                res = ToolResult("error: arguments were not valid JSON", "", 0, False)
                tr.tools.append({"by": role, "name": t["name"], "args": t["arguments"], "ms": 0.0, "valid_json": False,
                                 "n_matches": 0, "truncated": False, "out_chars": len(res.text)})
            else:
                t0 = time.perf_counter()
                try:
                    res = execute(t["name"], args)
                except Exception as e:
                    res = ToolResult(f"error: {type(e).__name__}: {e}"[:300], "", 0, False)
                ms = (time.perf_counter() - t0) * 1e3
                tr.tools.append({"by": role, "name": t["name"], "args": args, "ms": ms, "valid_json": True,
                                 "n_matches": res.n_matches, "truncated": res.truncated, "out_chars": len(res.text)})
                attr = "seen_large" if role == "answer" else "seen_small"
                setattr(tr, attr, getattr(tr, attr) + "\n" + res.seen)
            msgs.append({"role": "tool", "tool_call_id": t["id"] or f"call_{i}", "content": res.text})
        if rnd == max_rounds - 1:
            msgs.append({"role": "user", "content": "Search budget exhausted. Answer now from what you found."})
    return ""

