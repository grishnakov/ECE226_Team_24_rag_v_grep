from __future__ import annotations

from dataclasses import asdict, dataclass, field

from shared.corpus import chunk_doc_text
from shared.llm import Call

NOT_STATED = "Not stated in the manual."


@dataclass
class ToolResult:
    text: str
    seen: str
    n_matches: int
    truncated: bool


@dataclass
class Trace:
    arm: str
    qid: str
    answer: str = ""
    calls: list[dict] = field(default_factory=list)
    tools: list[dict] = field(default_factory=list)
    retrieval_ms: float = 0.0
    retrieved: list[str] = field(default_factory=list)
    seen_large: str = ""
    seen_small: str = ""
    wall: float = 0.0
    error: str = ""

    def add_call(self, model: str, role: str, c: Call) -> None:
        self.calls.append({"model": model, "role": role, "prompt": c.prompt_tokens, "cached": c.cached_tokens,
                           "completion": c.completion_tokens, "ttft": c.ttft, "total": c.total,
                           "finish": c.finish_reason, "n_tool_calls": len(c.tool_calls), "error": c.error})
        if c.error and not self.error:
            self.error = c.error

    def to_dict(self) -> dict:
        return asdict(self)


def fmt_chunks(chunks: list[dict], ids: list[int]) -> str:
    return "\n\n".join(f"[Excerpt {n + 1}] {chunk_doc_text(chunks[i])}" for n, i in enumerate(ids))

