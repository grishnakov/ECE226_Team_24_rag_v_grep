from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from shared import llm
from shared.corpus import load_chunks
from shared.paths import PROC, TEACHER_QA

GEN_SYS = (
    "You write training questions for a reading-comprehension model over a product manual. Given one manual "
    "excerpt, write up to 3 diverse questions a user might ask that this excerpt answers unambiguously. Mix styles: "
    "some quote exact identifiers, some paraphrase in everyday words. For each, give a short answer (<= 25 words) "
    "and a verbatim quote (<= 30 words) copied exactly from the excerpt that supports it. Skip the excerpt (return "
    "an empty list) if it has no answerable facts. Reply with JSON only: "
    '{"items": [{"question": "...", "answer": "...", "quote": "..."}]}'
)


def gen_for_chunk(c: dict) -> list[dict]:
    r = llm.chat("qwen27", [{"role": "system", "content": GEN_SYS},
                            {"role": "user", "content": f"[{c['section']}]\n{c['text']}"}],
                 max_tokens=700, temperature=0.7, response_format={"type": "json_object"})
    try:
        items = json.loads(r.content)["items"]
    except Exception:
        return []
    out = []

    def norm(s):
        return re.sub(r"\s+", " ", s).strip().lower()
    for it in items[:3]:
        q, a, quote = it.get("question", ""), it.get("answer", ""), it.get("quote", "")
        if not q or not a or not quote or len(a.split()) > 40:
            continue
        if norm(quote) not in norm(c["text"]):
            continue
        out.append({"question": q.strip(), "answer": a.strip(), "quote": quote.strip(), "chunk_id": c["chunk_id"]})
    return out


def train_sections() -> set[str]:
    return set(json.load(open(PROC / "split.json"))["train"])


def main():
    if TEACHER_QA.exists():
        print(f"{TEACHER_QA} exists; delete it to regenerate")
        return
    train = train_sections()
    chunks = [c for c in load_chunks(256) if c["section_id"] in train and c["tokens"] >= 40]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(gen_for_chunk, chunks))
    with open(TEACHER_QA, "w") as f:
        for r in res:
            for it in r:
                f.write(json.dumps(it) + "\n")
    print(f"teacher QA pairs: {sum(len(r) for r in res)} from {len(chunks)} train chunks")


if __name__ == "__main__":
    main()

