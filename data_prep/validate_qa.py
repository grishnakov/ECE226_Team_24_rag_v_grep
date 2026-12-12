import json
import re
import sys
from shared.paths import PROC, QA_TEST

CHUNKS = {json.loads(l)["chunk_id"]: json.loads(l) for l in open(PROC / "chunks_256.jsonl")}
QTYPES = {"exact", "paraphrase", "procedural", "table", "multihop", "unanswerable"}


def n(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def check(item: dict) -> list[str]:
    errs = []
    for k in ("id", "qtype", "question", "answer", "must_contain", "gold_chunks", "evidence_quotes"):
        if k not in item:
            errs.append(f"missing field {k}")
    if errs:
        return errs
    if item["qtype"] not in QTYPES:
        errs.append(f"bad qtype {item['qtype']}")
    if item["qtype"] == "unanswerable":
        if item["gold_chunks"] or item["evidence_quotes"]:
            errs.append("unanswerable items must have empty gold_chunks and evidence_quotes")
        return errs
    if not item["gold_chunks"]:
        errs.append("no gold_chunks")
    if item["qtype"] == "multihop" and len(item["gold_chunks"]) < 2:
        errs.append("multihop needs >=2 gold_chunks")
    for cid in item["gold_chunks"]:
        if cid not in CHUNKS:
            errs.append(f"unknown chunk {cid}")
    gold_text = " ".join(n(CHUNKS[c]["text"]) for c in item["gold_chunks"] if c in CHUNKS)
    if not item["evidence_quotes"]:
        errs.append("no evidence_quotes")
    for q in item["evidence_quotes"]:
        if n(q) not in gold_text:
            errs.append(f"quote not verbatim in gold chunks: {q[:80]!r}")
    if not item["must_contain"] or not all(isinstance(g, list) and g for g in item["must_contain"]):
        errs.append("must_contain must be a non-empty list of non-empty alias lists")
    else:
        for group in item["must_contain"]:
            if not any(n(a) in n(item["answer"]) for a in group):
                errs.append(f"answer does not contain any of {group}")
    return errs


def main(paths: list[str]) -> int:
    bad = 0
    total = 0
    counts: dict[str, int] = {}
    for p in paths:
        for line in open(p):
            if not line.strip():
                continue
            total += 1
            item = json.loads(line)
            counts[item.get("qtype", "?")] = counts.get(item.get("qtype", "?"), 0) + 1
            errs = check(item)
            if errs:
                bad += 1
                print(f"[{item.get('id')}] " + "; ".join(errs))
    print(f"{total} items, {bad} failing; by type: {counts}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or [str(QA_TEST)]))

