from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shared.grading import judge
from shared.paths import TRACES
from shared.runner import load_qa


def write(f: Path, rows: list[dict]) -> None:
    with open(f, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def judge_file(f: Path, qa: dict) -> None:
    rows = [json.loads(l) for l in open(f)]
    todo = [i for i, r in enumerate(rows) if "judge" not in r and r["qid"] in qa]
    if not todo:
        return
    with ThreadPoolExecutor(8) as ex:
        verdicts = list(ex.map(lambda i: judge(qa[rows[i]["qid"]], rows[i].get("answer", "")), todo))
    for i, v in zip(todo, verdicts):
        rows[i]["judge"] = v
    write(f, rows)
    acc = sum(r.get("judge") == "correct" for r in rows) / len(rows)
    agree = sum((r.get("judge") == "correct") == bool(r.get("auto_correct")) for r in rows) / len(rows)
    print(f"{f.parent.name}/{f.stem}: judged {len(todo)}, judge-acc {acc:.3f}, auto-vs-judge agreement {agree:.3f}",
          flush=True)


def judge_counterfactual(f: Path, qa: dict) -> None:
    plan = json.load(open(f.parent / "c5_plan.json"))
    rows = [json.loads(l) for l in open(f)]

    def one(r):
        item = qa[r["qid"]]
        cf = plan[r["qid"]]["cf"]
        cf_item = dict(item, answer=item["answer"].replace(cf["orig"], cf["new"]))
        if cf["orig"] not in item["answer"]:
            cf_item["answer"] = f"{item['answer']} (the relevant value is {cf['new']}, not {cf['orig']})"
        return judge(cf_item, r["answer"]), judge(item, r["answer"])

    todo = [r for r in rows if "judge_cf" not in r]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, todo))
    for r, (a, b) in zip(todo, res):
        r["judge_cf"], r["judge_orig"] = a, b
    write(f, rows)
    n = len(rows)
    fol = sum(r["judge_cf"] == "correct" for r in rows) / n
    pri = sum(r["judge_orig"] == "correct" and r["judge_cf"] != "correct" for r in rows) / n
    print(f"{f.parent.name}/{f.stem}: n={n} follow={fol:.3f} prior={pri:.3f}", flush=True)


def main(runs: list[str]):
    qa = {q["id"]: q for q in load_qa()}
    for run in runs:
        for f in sorted((TRACES / run).glob("*.jsonl")):
            (judge_counterfactual if f.stem == "C5_cf_oracle" else judge_file)(f, qa)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m experiments.judge <run> [<run> ...]   (run names under results/traces/)")
    main(sys.argv[1:])

