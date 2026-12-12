from __future__ import annotations

import argparse
import json
import random

from hybrid_single_pass.pipeline import SYS_RAG
from hybrid_single_pass.retrievers import Retriever
from shared.grading import quote_covered
from shared.paths import DATA, PROC, TEACHER_QA
from shared.trace import NOT_STATED, fmt_chunks

OUT = DATA / "raft"
RAFT_SYS = SYS_RAG + (" First quote the supporting sentence verbatim as Evidence: \"...\", then give Answer: ...")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=1.0, help="fraction of examples that contain the gold chunk")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train_secs = set(json.load(open(PROC / "split.json"))["train"])
    ret = Retriever(256, "qwen3-emb")
    chunks = ret.chunks
    train_set = set(i for i, c in enumerate(chunks) if c["section_id"] in train_secs)
    qas = [json.loads(l) for l in open(TEACHER_QA)]
    by_id = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    rng = random.Random(226)
    examples = []
    for qa in qas:
        oi = by_id[qa["chunk_id"]]
        cand, _ = ret.search(qa["question"], "hybrid", 40)
        dist = [i for i in cand if i != oi and i in train_set and not quote_covered(qa["quote"], chunks[i]["text"])][:5]
        if len(dist) < 5:
            continue
        if rng.random() < a.p:
            docs = dist[:4]
            docs.insert(rng.randrange(5), oi)
            target = f'Evidence: "{qa["quote"]}"\nAnswer: {qa["answer"]}'
        else:
            docs = dist[:5]
            target = f"Answer: {NOT_STATED}"
        user = f"Manual excerpts:\n\n{fmt_chunks(chunks, docs)}\n\nQuestion: {qa['question']}"
        examples.append({"messages": [{"role": "system", "content": RAFT_SYS}, {"role": "user", "content": user},
                                      {"role": "assistant", "content": target}],
                         "oracle": target.startswith("Evidence")})
    rng.shuffle(examples)
    n_val = max(20, len(examples) // 20)
    with open(OUT / "val.jsonl", "w") as f:
        for e in examples[:n_val]:
            f.write(json.dumps(e) + "\n")
    with open(OUT / "train.jsonl", "w") as f:
        for e in examples[n_val:]:
            f.write(json.dumps(e) + "\n")
    print(f"examples: train={len(examples) - n_val} val={n_val} "
          f"oracle_frac={sum(e['oracle'] for e in examples) / len(examples):.2f}")


if __name__ == "__main__":
    main()

