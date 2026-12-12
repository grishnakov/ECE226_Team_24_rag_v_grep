from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx

SERVERS = {
    "qwen27": ("http://127.0.0.1:8101/v1", "qwen27", {"enable_thinking": False}),
    "lfm3": ("http://127.0.0.1:8102/v1", "lfm3", {"enable_thinking": False}),
}


def register(name: str, port: int, model_id: str | None = None, template_kwargs: dict | None = None) -> None:
    SERVERS[name] = (f"http://127.0.0.1:{port}/v1", model_id or name, template_kwargs or {})


@dataclass
class Call:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    ttft: float = 0.0
    total: float = 0.0
    finish_reason: str = ""
    error: str = ""

    @property
    def decode_time(self) -> float:
        return max(0.0, self.total - self.ttft)


_client = httpx.Client(timeout=httpx.Timeout(900.0, connect=10.0))


def chat(server: str, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 512,
         temperature: float = 0.0, tool_choice: str | None = None, **extra) -> Call:
    base, model, tkw = SERVERS[server]
    body = {
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
        "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": False},
        "seed": 0,
    }
    if tkw:
        body["chat_template_kwargs"] = tkw
    if tools:
        body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
    body.update(extra)
    c = Call()
    tc: dict[int, dict] = {}
    t0 = time.perf_counter()
    try:
        with _client.stream("POST", f"{base}/chat/completions", json=body) as r:
            if r.status_code != 200:
                c.error = f"HTTP {r.status_code}: {r.read().decode()[:500]}"
                c.total = time.perf_counter() - t0
                return c
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    u = ev["usage"]
                    c.prompt_tokens = u.get("prompt_tokens", 0)
                    c.completion_tokens = u.get("completion_tokens", 0)
                    c.cached_tokens = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    got = False
                    if d.get("content"):
                        c.content += d["content"]
                        got = True
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    if rc:
                        c.reasoning += rc
                        got = True
                    for t in d.get("tool_calls") or []:
                        got = True
                        slot = tc.setdefault(t.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        if t.get("id"):
                            slot["id"] = t["id"]
                        f = t.get("function") or {}
                        if f.get("name"):
                            slot["name"] += f["name"]
                        if f.get("arguments"):
                            slot["arguments"] += f["arguments"]
                    if got and c.ttft == 0.0:
                        c.ttft = time.perf_counter() - t0
                    if ch.get("finish_reason"):
                        c.finish_reason = ch["finish_reason"]
    except Exception as e:
        c.error = f"{type(e).__name__}: {e}"
    c.total = time.perf_counter() - t0
    if c.ttft == 0.0:
        c.ttft = c.total
    c.tool_calls = [tc[k] for k in sorted(tc)]
    return c


def assistant_message(c: Call) -> dict:
    m: dict = {"role": "assistant", "content": c.content or None}
    if c.tool_calls:
        m["tool_calls"] = [{"id": t["id"] or f"call_{i}", "type": "function",
                            "function": {"name": t["name"], "arguments": t["arguments"] or "{}"}}
                           for i, t in enumerate(c.tool_calls)]
    return m

