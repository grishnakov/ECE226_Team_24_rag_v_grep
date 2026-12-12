from __future__ import annotations

import json
import re
import time

from grep_search.agent import B_GREP, T_GREP, T_READ, grep_exec
from grep_search.tools import batched_grep
from shared.agent import MAX_TOKENS, ROUNDS, agent_loop, as_int, chat, sys_prompt
from shared.corpus import Scope
from shared.trace import ToolResult, Trace

B_LEAN = ("The documentation is a set of markdown files. Work cheaply: count_matches(pattern) shows how many lines "
          "match per file without any text; grep_manual(pattern) shows up to 25 matching lines with 1 line of context; "
          "read_manual reads at most 40 lines. Start with count_matches on short distinctive keywords, narrow the "
          "pattern until few lines match, then grep or read only what you need. Older tool outputs are replaced by "
          "a short note; repeat a call if you need its text again.")
T_COUNT = {"type": "function", "function": {
    "name": "count_matches",
    "description": "Count matching lines per file for a case-insensitive ripgrep regex. Returns counts only, no text.",
    "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}}
T_GREP_LEAN = {"type": "function", "function": {
    "name": "grep_manual",
    "description": "Case-insensitive ripgrep regex search. Returns up to 25 output lines (matches with 1 line of "
                   "context) as 'file-line: text'.",
    "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}}
T_READ_LEAN = {"type": "function", "function": {
    "name": "read_manual",
    "description": "Read lines start_line..end_line (inclusive, max 40 lines) of one file.",
    "parameters": {"type": "object", "properties": {
        "file": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
        "required": ["file", "start_line", "end_line"]}}}


def lean_grep_agent(model: str, q: dict, scope: Scope, arm: str = "D2_lean_grep",
                    max_tokens: int = MAX_TOKENS) -> Trace:
    tr = Trace(arm, q["id"])
    t0 = time.perf_counter()
    tr.answer = agent_loop(model, sys_prompt(scope.doc_label, B_LEAN), q["question"],
                           [T_COUNT, T_GREP_LEAN, T_READ_LEAN], grep_exec(scope, lean=True), tr, compact=True,
                           max_tokens=max_tokens)
    tr.wall = time.perf_counter() - t0
    return tr


GEN_TERMS = (
    "You prepare a text search over technical documentation. List 4-10 short terms that are likely to appear "
    "VERBATIM in the passage that answers the question: product and part names, setting names, menu items, "
    "parameter names, units, error codes, and single distinctive words. Prefer 1-3 word terms. Reply with JSON only: "
    '{"terms": ["...", "..."]}')


def gen_then_grep(model: str, q: dict, scope: Scope, arm: str = "D3_gen_grep", max_tokens: int = MAX_TOKENS) -> Trace:
    tr = Trace(arm, q["id"])
    t0 = time.perf_counter()
    c = chat(model, [{"role": "system", "content": GEN_TERMS}, {"role": "user", "content": q["question"]}],
             max_tokens=120 if max_tokens <= 300 else max_tokens, response_format={"type": "json_object"})
    tr.add_call(model, "answer", c)
    try:
        terms = json.loads(c.content)["terms"]
        terms = [str(t) for t in terms if isinstance(t, (str, int, float))]
    except Exception:
        terms = re.findall(r'"([^"]{2,60})"', c.content) or [w for w in re.findall(r"\w{4,}", q["question"])]
    t1 = time.perf_counter()
    res = batched_grep(terms, scope.corpus)
    tr.tools.append({"by": "answer", "name": "batched_grep", "args": {"terms": terms},
                     "ms": (time.perf_counter() - t1) * 1e3, "valid_json": True, "n_matches": res.n_matches,
                     "truncated": res.truncated, "out_chars": len(res.text)})
    tr.seen_large += "\n" + res.seen
    user = f"{q['question']}\n\nInitial search results:\n{res.text}"
    tr.answer = agent_loop(model, sys_prompt(scope.doc_label, B_GREP + " Initial search results for likely terms are "
                                                                       "given with the question; answer directly if "
                                                                       "they suffice."),
                           user, [T_GREP, T_READ], grep_exec(scope), tr, max_rounds=ROUNDS - 1, max_tokens=max_tokens)
    tr.wall = time.perf_counter() - t0
    return tr


B_TOC = ("Navigate it like a book: list_chapters shows the chapters, list_sections(chapter) shows the numbered "
         "sections of one chapter, and read_section(number, page) reads a section (long sections have several "
         "pages). Open the sections most likely to contain the answer; read related sections if needed.")
T_CHAPTERS = {"type": "function", "function": {
    "name": "list_chapters", "description": "List the chapters (number and title).",
    "parameters": {"type": "object", "properties": {}}}}
T_SECTIONS = {"type": "function", "function": {
    "name": "list_sections", "description": "List the numbered sections of one chapter.",
    "parameters": {"type": "object", "properties": {"chapter": {"type": "string", "description": "Chapter number, e.g. '9'"}},
                   "required": ["chapter"]}}}
T_READSEC = {"type": "function", "function": {
    "name": "read_section", "description": "Read one section by its number, e.g. '9.3.2'. Long sections are paged.",
    "parameters": {"type": "object", "properties": {"number": {"type": "string"},
                                                    "page": {"type": "integer", "description": "1-based, default 1"}},
                   "required": ["number"]}}}


def toc_exec(scope: Scope, page_lines: int = 50):
    secs = scope.sections
    by_num = {s["number"].rstrip("."): s for s in secs}
    chapters = [s for s in secs if s["level"] == 1]

    def title(s):
        return re.sub(r"^\s*[\d.]+\s*", "", s["title"].replace("\xa0", " ")).strip()

    def npages(s):
        n = len(s["text"].splitlines())
        return max(1, n // page_lines + (n % page_lines > 0))

    def execute(name, args):
        if name == "list_chapters":
            text = "\n".join(f"{s['number'].rstrip('.')}. {title(s)}" for s in chapters)
            return ToolResult(text, "", len(chapters), False)
        if name == "list_sections":
            ch = str(args.get("chapter", "")).strip().rstrip(".")
            sub = [s for s in secs if s["number"].rstrip(".") == ch or s["number"].startswith(ch + ".")]
            if not sub:
                return ToolResult(f"error: no chapter {ch}. Use list_chapters.", "", 0, False)
            text = "\n".join(f"{'  ' * (s['level'] - 1)}{s['number'].rstrip('.')} {title(s)} ({npages(s)} p.)"
                             for s in sub[:120])
            return ToolResult(text, "", len(sub), len(sub) > 120)
        if name == "read_section":
            num = str(args.get("number", "")).strip().rstrip(".")
            s = by_num.get(num)
            if not s:
                return ToolResult(f"error: no section {num}. Use list_sections.", "", 0, False)
            lines = s["text"].splitlines()
            n = max(1, -(-len(lines) // page_lines))
            pg = min(max(1, as_int(args.get("page", 1), 1)), n)
            sel = lines[(pg - 1) * page_lines: pg * page_lines]
            subs = [x["number"].rstrip(".") for x in secs
                    if x["number"].startswith(num + ".") and x["level"] == s["level"] + 1]
            tail = f"\n[page {pg}/{n}]" + (f" Subsections: {', '.join(subs)}" if subs else "")
            return ToolResult(f"{num} {title(s)}\n" + "\n".join(sel) + tail, "\n".join(sel), len(sel), pg < n)
        return ToolResult(f"error: unknown tool {name}", "", 0, False)
    return execute


def toc_agent(model: str, q: dict, scope: Scope, arm: str = "D5_toc", max_tokens: int = MAX_TOKENS) -> Trace:
    tr = Trace(arm, q["id"])
    t0 = time.perf_counter()
    tr.answer = agent_loop(model, sys_prompt(scope.doc_label, B_TOC), q["question"],
                           [T_CHAPTERS, T_SECTIONS, T_READSEC], toc_exec(scope), tr, max_tokens=max_tokens)
    tr.wall = time.perf_counter() - t0
    return tr

