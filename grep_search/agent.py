from __future__ import annotations

import time

from grep_search.tools import grep_count, grep_manual, read_manual
from shared.agent import MAX_TOKENS, agent_loop, as_int, sys_prompt
from shared.corpus import Scope
from shared.trace import ToolResult, Trace

B_GREP = ("The documentation is a set of markdown files. grep_manual runs a case-insensitive ripgrep regex over all "
          "files and returns matching lines with context (file-line: text). read_manual reads a line range of one "
          "file. Search with short, distinctive keywords, try synonyms or related terms if a search finds nothing, and "
          "read around promising matches before answering.")

T_GREP = {"type": "function", "function": {
    "name": "grep_manual",
    "description": "Case-insensitive ripgrep regex search over the manual. Returns up to 60 output lines "
                   "(matches plus context) as 'file-line: text'.",
    "parameters": {"type": "object", "properties": {
        "pattern": {"type": "string", "description": "Regex, e.g. 'mopeka' or 'relay.*(current|amps)'"},
        "context_lines": {"type": "integer", "description": "Lines of context around each match (0-5, default 2)"}},
        "required": ["pattern"]}}}
T_READ = {"type": "function", "function": {
    "name": "read_manual",
    "description": "Read lines start_line..end_line (inclusive, max 80 lines) of one manual file.",
    "parameters": {"type": "object", "properties": {
        "file": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
        "required": ["file", "start_line", "end_line"]}}}


def grep_exec(scope: Scope, lean: bool = False):
    def execute(name, args):
        if name == "grep_manual":
            if lean:
                return grep_manual(str(args.get("pattern", "")), context=1, max_lines=25, corpus=scope.corpus)
            return grep_manual(str(args.get("pattern", "")), context=as_int(args.get("context_lines", 2), 2) or 2,
                               corpus=scope.corpus)
        if name == "read_manual":
            return read_manual(str(args.get("file", "")), as_int(args.get("start_line", 1), 1),
                               as_int(args.get("end_line", 40), 40), max_lines=40 if lean else 80, corpus=scope.corpus)
        if name == "count_matches" and lean:
            return grep_count(str(args.get("pattern", "")), corpus=scope.corpus)
        return ToolResult(f"error: unknown tool {name}", "", 0, False)
    return execute


def grep_agent(model: str, q: dict, scope: Scope, arm: str = "D1_grep", max_tokens: int = MAX_TOKENS,
               keep: dict | None = None) -> Trace:
    tr = Trace(arm, q["id"])
    t0 = time.perf_counter()
    tr.answer = agent_loop(model, sys_prompt(scope.doc_label, B_GREP), q["question"], [T_GREP, T_READ],
                           grep_exec(scope), tr, max_tokens=max_tokens, keep=keep)
    tr.wall = time.perf_counter() - t0
    return tr

