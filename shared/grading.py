from __future__ import annotations

import re
from difflib import SequenceMatcher

from shared.llm import chat

ABSTAIN = ["not stated", "not mentioned", "does not specify", "doesn't specify", "does not state", "no information",
           "not specified", "not provided", "not in the manual", "not found", "does not contain", "doesn't contain",
           "does not mention", "doesn't mention", "do not know", "don't know", "not covered", "not documented",
           "does not provide", "doesn't provide", "not available in the manual"]


def norm(s: str) -> str:
    s = s.lower().replace("→", "->").replace("–", "-").replace("—", "-").replace("\xa0", " ")
    s = re.sub(r"\*\*|__|`", "", s)
    return re.sub(r"\s+", " ", s).strip()


def contains(ans: str, alias: str) -> bool:
    a, x = norm(ans), norm(alias)
    if not x:
        return False
    if len(x) <= 3:
        return re.search(r"(?<![a-z0-9])" + re.escape(x) + r"(?![a-z0-9])", a) is not None
    return x in a


def is_abstain(ans: str) -> bool:
    a = norm(ans)
    return any(p in a for p in ABSTAIN)


def final_answer(text: str) -> str:
    m = re.search(r"answer:\s*(.*)$", text, flags=re.I | re.S)
    if "evidence:" in text.lower() and m:
        return m.group(1).strip()
    return text


def auto_grade(item: dict, answer: str) -> bool:
    answer = final_answer(answer)
    if not answer.strip():
        return False
    if item["qtype"] == "unanswerable":
        return is_abstain(answer)
    if is_abstain(answer) and len(norm(answer)) < 80:
        return False
    return all(any(contains(answer, a) for a in group) for group in item["must_contain"])


JUDGE_SYS = (
    "You grade answers to questions about a product manual against a reference answer written by an expert who "
    "read the manual. Grade only factual agreement with the reference, not style or length.\n"
    "correct: states the reference's key facts (values, names, menu paths, yes/no) without contradicting them; "
    "extra harmless detail is fine.\n"
    "partial: some key facts right but something important missing or vague.\n"
    "incorrect: wrong, contradicts the reference, or abstains when the reference has an answer.\n"
    "If the reference says the manual does not state the answer, the answer is correct only if it declines or says "
    "the information is not in the manual; giving a specific answer is incorrect.\n"
    'Reply with JSON only: {"verdict": "correct|partial|incorrect"}'
)


def judge(item: dict, answer: str, judge_model: str = "qwen27") -> str:
    answer = final_answer(answer)
    if not answer.strip():
        return "incorrect"
    user = (f"Question: {item['question']}\nReference answer: {item['answer']}\n"
            f"Answer to grade: {answer}\n\nVerdict JSON:")
    c = chat(judge_model, [{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": user}],
             max_tokens=20, response_format={"type": "json_object"})
    m = re.search(r"(correct|partial|incorrect)", c.content.lower())
    if not m:
        return "error"
    v = m.group(1)
    if "incorrect" in c.content.lower():
        return "incorrect"
    if "partial" in c.content.lower():
        return "partial"
    return v


def _n(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<!-- page \d+ -->", " ", s)).strip().lower()


def quote_covered(quote: str, seen: str, frac: float = 0.6) -> bool:
    q, s = _n(quote), _n(seen)
    if not q:
        return False
    if q in s:
        return True
    if len(s) == 0:
        return False
    qw = set(q.split())
    if len(qw & set(s.split())) < frac * len(qw):
        return False
    m = SequenceMatcher(None, s, q, autojunk=False).find_longest_match(0, len(s), 0, len(q))
    return m.size >= frac * len(q)


def evidence_recall(item: dict, seen: str) -> float | None:
    if item["qtype"] == "unanswerable" or not item["evidence_quotes"]:
        return None
    return sum(quote_covered(q, seen) for q in item["evidence_quotes"]) / len(item["evidence_quotes"])

