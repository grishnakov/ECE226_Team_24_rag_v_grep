import collections
import json
import random

from shared.paths import DATA, PROC as P


def main():
    random.seed(226)
    sections = [json.loads(l) for l in open(P / "sections.jsonl")]
    chunks = [json.loads(l) for l in open(P / "chunks_256.jsonl")]

    groups = collections.OrderedDict()
    for s in sections:
        key = " > ".join(s["path"].split(" > ")[:2])
        groups.setdefault(key, []).append(s["id"])

    by_chapter = collections.defaultdict(list)
    for key in groups:
        by_chapter[key.split(" > ")[0]].append(key)

    test, train = [], []
    for chapter, keys in by_chapter.items():
        keys = keys[:]
        random.shuffle(keys)
        n_test = max(1, round(0.6 * len(keys))) if len(keys) > 1 else 1
        for i, k in enumerate(keys):
            (test if i < n_test else train).extend(groups[k])

    json.dump({"test": test, "train": train}, open(P / "split.json", "w"), indent=0)
    test_set = set(test)
    tc = [c for c in chunks if c["section_id"] in test_set]
    print(f"sections test={len(test)} train={len(train)}; chunks_256 test={len(tc)} train={len(chunks) - len(tc)}")
    print(f"tokens test={sum(c['tokens'] for c in tc)} "
          f"train={sum(c['tokens'] for c in chunks if c['section_id'] not in test_set)}")

    work = DATA / "qa" / "work"
    work.mkdir(parents=True, exist_ok=True)
    total = sum(c["tokens"] for c in tc)
    batches, cur, acc = [], [], 0
    for c in tc:
        cur.append(c)
        acc += c["tokens"]
        if acc >= total / 4 and len(batches) < 3:
            batches.append(cur)
            cur, acc = [], 0
    batches.append(cur)
    for i, b in enumerate(batches):
        with open(work / f"batch_{i}.md", "w") as f:
            for c in b:
                f.write(f"=== {c['chunk_id']} | pages {c['pages']} | {c['section']}\n{c['text']}\n\n")
        print(f"batch_{i}: {len(b)} chunks, {sum(c['tokens'] for c in b)} tokens, "
              f"chapters {sorted({c['section'].split(' > ')[0].split('.')[0] for c in b}, key=int)}")


if __name__ == "__main__":
    main()
