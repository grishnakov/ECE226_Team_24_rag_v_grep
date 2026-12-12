from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from grep_search.agent import grep_agent
from shared import llm
from shared.corpus import Scope, load_chunks
from shared.grading import is_abstain, judge
from shared.paths import DATA, PROC, TEACHER_QA

OUT = DATA / "raftt"
TRAIN_CORPUS = PROC / "corpus_train"

NEAR_MISS = (
    "You write test questions for a product-manual assistant. Given one manual excerpt, write 1 question that a user "
    "might plausibly ask about the same topic but that the excerpt (and very likely the rest of the manual) does NOT "
    "answer: ask for a specific value, limit, procedure or compatibility detail that is not stated. Do not ask about "
    "other brands. Reply with JSON only: {\"question\": \"...\"}")


def build_train_corpus() -> Scope:
    secs = [json.loads(l) for l in open(PROC / "sections.jsonl")]
    train = set(json.load(open(PROC / "split.json"))["train"])
    if TRAIN_CORPUS.exists():
        for p in TRAIN_CORPUS.glob("*.md"):
            p.unlink()
    TRAIN_CORPUS.mkdir(parents=True, exist_ok=True)
    chapters: dict[str, list[str]] = {}
    keep = []
    for s in secs:
        ch = s["number"].split(".")[0]
        if s["id"] not in train:
            continue
        keep.append(s)
        head = "#" * min(s["level"], 6) + " " + s["title"]
        chapters.setdefault(ch, []).extend([head, f"<!-- page {s['page_start']} -->", s["text"], ""])
    for ch, lines in chapters.items():
        title = next(s["title"] for s in secs if s["number"].rstrip(".") == ch)
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]
        (TRAIN_CORPUS / f"{int(ch):02d}-{slug}.md").write_text("\n".join(lines) + "\n")
    print(f"train corpus: {len(keep)} sections in {len(chapters)} files")
    return Scope("train", TRAIN_CORPUS, keep)


def near_miss_questions(n: int, rng: random.Random) -> list[dict]:
    path = OUT / "near_miss.jsonl"
    if path.exists():
        return [json.loads(l) for l in open(path)]
    train = set(json.load(open(PROC / "split.json"))["train"])
    chunks = [c for c in load_chunks(256) if c["section_id"] in train and c["tokens"] >= 60]
    pick = rng.sample(chunks, min(n, len(chunks)))

    def one(c):
        r = llm.chat("qwen27", [{"role": "system", "content": NEAR_MISS},
                                {"role": "user", "content": f"[{c['section']}]\n{c['text']}"}],
                     max_tokens=150, temperature=0.7, response_format={"type": "json_object"})
        try:
            return {"question": json.loads(r.content)["question"].strip(), "chunk_id": c["chunk_id"]}
        except Exception:
            return None
    with ThreadPoolExecutor(8) as ex:
        out = [x for x in ex.map(one, pick) if x and x["question"]]
    with open(path, "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-unans", type=int, default=110)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(226)
    scope = build_train_corpus()
    qa = [json.loads(l) for l in open(TEACHER_QA)]
    items = [{"id": f"tq_{i:04d}", "kind": "answerable", "question": x["question"], "answer": x["answer"]}
             for i, x in enumerate(qa)]
    items += [{"id": f"nm_{i:04d}", "kind": "unanswerable", "question": x["question"], "answer": ""}
              for i, x in enumerate(near_miss_questions(a.n_unans, rng))]
    traces_path = OUT / "traces.jsonl"
    done = {}
    if traces_path.exists():
        done = {json.loads(l)["id"]: json.loads(l) for l in open(traces_path)}

    def run(it):
        keep = {}
        tr = grep_agent("qwen27", it, scope, keep=keep)
        verdict = ("abstain" if is_abstain(tr.answer) else "answered") if it["kind"] == "unanswerable" else \
            judge({"question": it["question"], "answer": it["answer"]}, tr.answer)
        return {**it, "pred": tr.answer, "verdict": verdict, "error": tr.error, "msgs": keep.get("msgs"),
                "tools": keep.get("tools"), "n_tool_calls": len(tr.tools),
                "prompt_tokens": sum(c["prompt"] for c in tr.calls)}

    todo = [it for it in items if it["id"] not in done]
    with open(traces_path, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(run, todo)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[r["id"]] = r
            if (n + 1) % 50 == 0:
                print(f"traces {n + 1}/{len(todo)}", flush=True)
    rows = list(done.values())
    good = [r for r in rows if r["msgs"] and not r["error"] and
            ((r["kind"] == "answerable" and r["verdict"] == "correct") or
             (r["kind"] == "unanswerable" and r["verdict"] == "abstain"))]
    for kind in ("answerable", "unanswerable"):
        tot = sum(r["kind"] == kind for r in rows)
        print(f"{kind}: kept {sum(r['kind'] == kind for r in good)}/{tot}")
    rng.shuffle(good)
    n_val = max(20, len(good) // 12)
    for name, part in (("val", good[:n_val]), ("train", good[n_val:])):
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps({"id": r["id"], "kind": r["kind"], "messages": r["msgs"], "tools": r["tools"]}) + "\n")
    print(f"train={len(good) - n_val} val={n_val}")


if __name__ == "__main__":
    main()

