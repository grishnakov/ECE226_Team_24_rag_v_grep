from __future__ import annotations

import json
from collections import Counter

from shared.paths import DATA, RESULTS

CAL = DATA / "judge_cal"
OUT = RESULTS / "judge_calibration"


def kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n ** 2
    return (po - pe) / (1 - pe)


def agree(a: list, b: list) -> dict:
    return {"agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 3), "kappa": round(kappa(a, b), 3)}


def main():
    key = {r["sid"]: r for r in map(json.loads, open(CAL / "key.jsonl"))}
    blind = [json.loads(l) for l in open(CAL / "blind_verdicts.jsonl")]
    sids = [r["sid"] for r in blind]
    blind3 = [r["verdict"] for r in blind]
    judge3 = [key[s]["judge"] for s in sids]
    blind_ok = [v == "correct" for v in blind3]
    judge = [v == "correct" for v in judge3]
    auto = [bool(key[s]["auto"]) for s in sids]
    n_arms = len({key[s]["arm"] for s in sids})
    res = {"judge_vs_blind_binary": agree(judge, blind_ok), "auto_vs_blind_binary": agree(auto, blind_ok),
           "judge_vs_auto_binary": agree(judge, auto), "judge_vs_blind_3way": agree(judge3, blind3), "n": len(sids),
           "note": f"stratified: {len(sids) // n_arms} per arm ({n_arms} arms), up to 4 judge/auto disagreements "
                   f"oversampled per arm",
           "blind_correct_rate": round(sum(blind_ok) / len(sids), 3),
           "judge_correct_rate": round(sum(judge) / len(sids), 3),
           "auto_correct_rate": round(sum(auto) / len(sids), 3)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "agreement.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

