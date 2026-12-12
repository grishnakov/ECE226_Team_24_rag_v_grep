from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from shared.corpus import CORPUS
from shared.trace import ToolResult

RG = shutil.which("rg") or "/usr/bin/rg"


def grep_manual(pattern: str, context: int = 2, ignore_case: bool = True, max_lines: int = 60,
                corpus: Path | None = None) -> ToolResult:
    corpus = corpus or CORPUS
    args = [RG, "--line-number", "--no-heading", "--color=never", "-C", str(max(0, min(context, 10)))]
    if ignore_case:
        args.append("-i")
    args += ["-e", pattern, "--", str(corpus)]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return ToolResult("error: search timed out", "", 0, False)
    if p.returncode == 2:
        return ToolResult(f"error: invalid pattern: {p.stderr.strip()[:200]}", "", 0, False)
    lines = [l.replace(str(corpus) + "/", "") for l in p.stdout.splitlines()]
    n_matches = sum(1 for l in lines if re.match(r"^[^:]+:\d+:", l))
    if not lines:
        return ToolResult("no matches", "", 0, False)
    truncated = len(lines) > max_lines
    shown = lines[:max_lines]
    seen = "\n".join(re.sub(r"^[^:]+?[:-]\d+[:-]", "", l) for l in shown if l != "--")
    out = "\n".join(shown)
    if truncated:
        out += (f"\n... [output truncated: {len(lines) - max_lines} more lines, {n_matches} matching lines total; "
                f"refine the pattern]")
    return ToolResult(out, seen, n_matches, truncated)


def grep_count(pattern: str, corpus: Path | None = None, ignore_case: bool = True) -> ToolResult:
    corpus = corpus or CORPUS
    args = [RG, "--count", "--color=never"] + (["-i"] if ignore_case else []) + ["-e", pattern, "--", str(corpus)]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return ToolResult("error: search timed out", "", 0, False)
    if p.returncode == 2:
        return ToolResult(f"error: invalid pattern: {p.stderr.strip()[:200]}", "", 0, False)
    rows = []
    for l in p.stdout.splitlines():
        f, _, n = l.rpartition(":")
        rows.append((int(n), f.replace(str(corpus) + "/", "")))
    if not rows:
        return ToolResult("no matches", "", 0, False)
    rows.sort(key=lambda x: -x[0])
    tot = sum(n for n, _ in rows)
    shown = rows[:15]
    out = "\n".join(f"{f}: {n}" for n, f in shown)
    if len(rows) > len(shown):
        out += f"\n... {len(rows) - len(shown)} more files"
    return ToolResult(f"{tot} matching lines in {len(rows)} files\n" + out, "", tot, False)


def read_manual(file: str, start: int, end: int, max_lines: int = 80, corpus: Path | None = None) -> ToolResult:
    corpus = corpus or CORPUS
    f = corpus / Path(file).name
    if not f.exists():
        names = ", ".join(sorted(p.name for p in corpus.glob("*.md")))
        return ToolResult(f"error: no such file. Files: {names}", "", 0, False)
    lines = f.read_text().splitlines()
    start = max(1, int(start))
    end = min(len(lines), int(end), start + max_lines - 1)
    sel = lines[start - 1:end]
    text = "\n".join(f"{start + i}: {l}" for i, l in enumerate(sel))
    return ToolResult(text or "(empty range)", "\n".join(sel), len(sel), False)


def batched_grep(terms: list[str], corpus: Path, windows: int = 6, ctx: int = 3, max_lines: int = 70) -> ToolResult:
    terms = [t for t in dict.fromkeys(t.strip() for t in terms) if 2 <= len(t) <= 60][:12]
    if not terms:
        return ToolResult("no search terms", "", 0, False)
    args = [RG, "--line-number", "--no-heading", "--color=never", "-i", "-o", "-F"]
    for t in terms:
        args += ["-e", t]
    args += ["--", str(corpus)]
    p = subprocess.run(args, capture_output=True, text=True, timeout=10)
    hits: dict[tuple[str, int], set] = {}
    low = [t.lower() for t in terms]
    for l in p.stdout.splitlines():
        m = re.match(r"^(.*?):(\d+):(.*)$", l)
        if not m:
            continue
        f, n, tok = m.group(1), int(m.group(2)), m.group(3).lower()
        k = next((i for i, t in enumerate(low) if t == tok), None)
        if k is not None:
            hits.setdefault((f, n), set()).add(k)
    if not hits:
        return ToolResult(f"no matches for any of: {', '.join(terms)}", "", 0, False)
    score = {}
    for (f, n) in hits:
        s = set()
        for d in range(-2, 3):
            s |= hits.get((f, n + d), set())
        score[(f, n)] = len(s)
    chosen, used = [], set()
    for (f, n), s in sorted(score.items(), key=lambda x: (-x[1], x[0])):
        if any(f == g and abs(n - m) <= 2 * ctx for g, m in used):
            continue
        chosen.append((f, n, s))
        used.add((f, n))
        if len(chosen) == windows:
            break
    out, seen, nlines = [], [], 0
    for f, n, s in chosen:
        lines = Path(f).read_text().splitlines()
        a, b = max(1, n - ctx), min(len(lines), n + ctx)
        block = [f"{i}: {lines[i - 1]}" for i in range(a, b + 1)]
        out.append(f"== {Path(f).name} lines {a}-{b} ({s} of {len(terms)} terms nearby)\n" + "\n".join(block))
        seen.append("\n".join(lines[a - 1:b]))
        nlines += len(block)
        if nlines >= max_lines:
            break
    head = f"Terms searched: {', '.join(terms)}. {len(hits)} matching lines; best windows:\n"
    return ToolResult(head + "\n".join(out), "\n".join(seen), len(hits), len(score) > len(chosen))

