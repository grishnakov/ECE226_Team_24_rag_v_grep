from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from shared.grading import auto_grade, evidence_recall
from shared.paths import QA_TEST, TRACES


def load_qa(path: str | Path | None = None) -> list[dict]:
    return [json.loads(l) for l in open(Path(path) if path else QA_TEST) if l.strip()]


def strided(items: list[dict], limit: int) -> list[dict]:
    if not limit:
        return items
    step = max(1, len(items) // limit)
    return items[::step][:limit]


def run_arm(run: str, arm: str, fn, items: list[dict], workers: int = 1, log_every: int = 25) -> list[dict]:
    out = TRACES / run / f"{arm}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for l in open(out):
            r = json.loads(l)
            if not r.get("error"):
                done[r["qid"]] = r
    todo = [it for it in items if it["id"] not in done]
    lock = threading.Lock()
    t0 = time.time()
    n = 0

    def one(it):
        tr = fn(it)
        d = tr.to_dict()
        d["arm"] = arm
        d["qtype"] = it["qtype"]
        d["auto_correct"] = auto_grade(it, d["answer"])
        d["evidence_recall_large"] = evidence_recall(it, d["seen_large"])
        d["evidence_recall_small"] = evidence_recall(it, d["seen_small"]) if d["seen_small"] else None
        d["seen_large_chars"] = len(d["seen_large"])
        d["seen_small_chars"] = len(d["seen_small"])
        d.pop("seen_large")
        d.pop("seen_small")
        return d

    if todo:
        with open(out, "w") as f:
            for r in done.values():
                f.write(json.dumps(r) + "\n")
        with open(out, "a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(one, it): it for it in todo}
            for fu in as_completed(futs):
                try:
                    d = fu.result()
                except Exception as e:
                    it = futs[fu]
                    d = {"arm": arm, "qid": it["id"], "qtype": it["qtype"], "error": f"{type(e).__name__}: {e}",
                         "answer": "", "auto_correct": False}
                with lock:
                    f.write(json.dumps(d) + "\n")
                    f.flush()
                    done[d["qid"]] = d
                    n += 1
                    if n % log_every == 0 or n == len(todo):
                        acc = sum(r.get("auto_correct", False) for r in done.values()) / max(1, len(done))
                        print(f"  [{run}/{arm}] {n}/{len(todo)} new, auto-acc so far {acc:.3f}, "
                              f"{time.time() - t0:.0f}s", flush=True)
    return [done[it["id"]] for it in items if it["id"] in done]


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]

    def answer_calls(r):
        return [c for c in r.get("calls", []) if c["role"] == "answer"]
    s = {
        "n": len(rows), "errors": len(rows) - len(ok),
        "auto_acc": float(np.mean([r["auto_correct"] for r in rows])) if rows else 0.0,
        "wall_p50": float(np.median([r["wall"] for r in ok])) if ok else 0.0,
        "prompt_tok": float(np.mean([sum(c["prompt"] for c in answer_calls(r)) for r in ok])) if ok else 0,
        "completion_tok": float(np.mean([sum(c["completion"] for c in answer_calls(r)) for r in ok])) if ok else 0,
        "llm_calls": float(np.mean([len(answer_calls(r)) for r in ok])) if ok else 0,
        "tool_calls": float(np.mean([len([t for t in r.get("tools", []) if t.get("name") != "retrieve"])
                                     for r in ok])) if ok else 0,
    }
    ev = [r["evidence_recall_large"] for r in ok if r.get("evidence_recall_large") is not None]
    s["evidence_recall"] = float(np.mean(ev)) if ev else None
    return s


def print_summary(name: str, s: dict) -> None:
    print(f"   {name}:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}),
          flush=True)

