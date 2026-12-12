import json
import re
import sys
from pathlib import Path

import pymupdf
import tiktoken

from shared.paths import PROC, RAW

OUT = PROC
ENC = tiktoken.get_encoding("cl100k_base")
FIRST_BODY_PAGE = 9
CHUNK_SIZES = (128, 256, 512)


def ntok(s: str) -> int:
    return len(ENC.encode(s, disallowed_special=()))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def page_lines(page) -> list[str]:
    lines = [l.rstrip() for l in page.get_text().splitlines()]
    for i in range(len(lines) - 1):
        if lines[i].strip() == "Cerbo GX Manual" and re.fullmatch(r"Page \d+", lines[i + 1].strip()):
            lines = lines[:i]
            break
    out: list[str] = []
    for l in lines:
        if out and re.fullmatch(r"(\d+\.|•|–|-)", out[-1].strip()):
            out[-1] = out[-1].strip() + " " + l.strip()
        else:
            out.append(l)
    return [l for l in out if l.strip()]


def main(pdf_path: str) -> None:
    doc = pymupdf.open(pdf_path)
    toc = [(lvl, title.strip(), page) for lvl, title, page in doc.get_toc() if page >= FIRST_BODY_PAGE]

    stream: list[tuple[int, str]] = []
    for pno in range(FIRST_BODY_PAGE - 1, len(doc)):
        for l in page_lines(doc[pno]):
            stream.append((pno + 1, l))

    starts: list[int] = []
    pos = 0
    for lvl, title, page in toc:
        target = norm(title)
        found = None
        for i in range(pos, len(stream)):
            if stream[i][0] < page:
                continue
            if stream[i][0] > page + 1:
                break
            for span in (1, 2, 3):
                joined = norm(" ".join(l for _, l in stream[i:i + span]))
                if joined == target:
                    found = (i, span)
                    break
            if found:
                break
        if found is None:
            starts.append(-1)
        else:
            starts.append(found[0])
            pos = found[0] + found[1]
    missing = sum(1 for s in starts if s < 0)
    print(f"TOC entries (body): {len(toc)}, headings located: {len(toc) - missing}, missing: {missing}")

    located = [(s, t) for s, t in zip(starts, toc) if s >= 0]
    sections = []
    path_stack: dict[int, str] = {}
    for k, (s, (lvl, title, page)) in enumerate(located):
        e = located[k + 1][0] if k + 1 < len(located) else len(stream)
        path_stack[lvl] = title
        for deeper in [d for d in path_stack if d > lvl]:
            del path_stack[deeper]
        path = " > ".join(path_stack[d] for d in sorted(path_stack))
        body = stream[s:e]
        hl = 1
        for span in (1, 2, 3):
            if norm(" ".join(l for _, l in body[:span])) == norm(title):
                hl = span
                break
        body = body[hl:]
        m = re.match(r"^((?:\d+|[A-Z])(?:\.\d+)*)\.?\s", title)
        sections.append({
            "id": f"S{k:03d}",
            "number": m.group(1) if m else "",
            "level": lvl,
            "title": title,
            "path": path,
            "page_start": stream[s][0],
            "page_end": stream[e - 1][0] if e > s else stream[s][0],
            "lines": body,
        })

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sections.jsonl", "w") as f:
        for sec in sections:
            rec = {k: v for k, v in sec.items() if k != "lines"}
            rec["text"] = "\n".join(l for _, l in sec["lines"])
            rec["tokens"] = ntok(rec["text"])
            f.write(json.dumps(rec) + "\n")

    for L in CHUNK_SIZES:
        chunks = []
        for sec in sections:
            buf: list[tuple[int, str]] = []
            btok = 0
            def flush():
                nonlocal buf, btok
                if not buf:
                    return
                text = "\n".join(l for _, l in buf)
                pages = sorted({p for p, _ in buf})
                chunks.append({
                    "chunk_id": f"C{L}_{len(chunks):05d}",
                    "section_id": sec["id"],
                    "section": sec["path"],
                    "pages": pages,
                    "text": text,
                    "tokens": ntok(text),
                })
                buf, btok = [], 0
            for p, l in sec["lines"]:
                t = ntok(l) + 1
                if btok + t > L and buf:
                    flush()
                buf.append((p, l))
                btok += t
            flush()
        with open(OUT / f"chunks_{L}.jsonl", "w") as f:
            for c in chunks:
                f.write(json.dumps(c) + "\n")
        toks = [c["tokens"] for c in chunks]
        print(f"chunks_{L}: n={len(chunks)} mean_tok={sum(toks)/len(toks):.0f} max_tok={max(toks)}")

    corpus = OUT / "corpus"
    if corpus.exists():
        for p in corpus.glob("*.md"):
            p.unlink()
    corpus.mkdir(exist_ok=True)
    chapter_idx = -1
    chapter_buf: list[str] = []
    chapter_name = ""

    def write_chapter():
        if chapter_buf:
            slug = re.sub(r"[^a-z0-9]+", "-", chapter_name.lower()).strip("-")[:60]
            (corpus / f"{chapter_idx:02d}-{slug}.md").write_text("\n".join(chapter_buf) + "\n")

    for sec in sections:
        if sec["level"] == 1:
            write_chapter()
            chapter_idx += 1
            chapter_buf = []
            chapter_name = sec["title"]
        head = "#" * min(sec["level"], 6) + " " + sec["title"]
        block = [head, f"<!-- page {sec['page_start']} -->"]
        last_page = sec["page_start"]
        for p, l in sec["lines"]:
            if p != last_page:
                block.append(f"<!-- page {p} -->")
                last_page = p
            block.append(l)
        block.append("")
        chapter_buf.extend(block)
    write_chapter()
    print(f"sections={len(sections)} corpus_files={len(list(corpus.glob('*.md')))}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(RAW / "manual.pdf"))

