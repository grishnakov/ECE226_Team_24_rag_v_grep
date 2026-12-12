from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from data_prep.ingest import ntok
from shared.corpus import CORPUS, SCALE_SCOPES as SIZES, load_chunks
from shared.paths import PROC, RAW

EXTRA = RAW / "extra"
OUT = PROC / "scale"


def parse_manual(pdf: Path, mi: int) -> tuple[list[dict], list[dict], str]:
    import pymupdf
    doc = pymupdf.open(pdf)
    meta_title = (doc.metadata or {}).get("title") or pdf.stem
    label = pdf.stem
    pages = []
    for pno in range(len(doc)):
        lines = [l.rstrip() for l in doc[pno].get_text().splitlines()]
        lines = [l for l in lines if l.strip() and not re.fullmatch(r"\s*(Page\s*)?\d+\s*", l)]
        pages.append(lines)
    toc = [(lvl, t.strip(), p) for lvl, t, p in doc.get_toc() if lvl <= 2 and 1 <= p <= len(doc)]
    toc = sorted({(p, lvl, t) for lvl, t, p in toc})
    if len(toc) < 3:
        toc = [(p + 1, 1, f"Page {p + 1}") for p in range(len(doc))]
    sections = []
    for j, (p, lvl, t) in enumerate(toc):
        p_end = toc[j + 1][0] - 1 if j + 1 < len(toc) else len(doc)
        p_end = max(p, p_end)
        body = [(q, l) for q in range(p, p_end + 1) for l in pages[q - 1]]
        if not body:
            continue
        num = f"M{mi:02d}.{len(sections) + 1}"
        sections.append({"id": f"X{mi:02d}S{len(sections):03d}", "number": num, "level": 2,
                         "title": f"{num} {t}", "path": f"{label} > {t}", "page_start": p, "page_end": p_end,
                         "lines": body})
    chunks = []
    for sec in sections:
        buf, btok = [], 0

        def flush():
            nonlocal buf, btok
            if buf:
                text = "\n".join(l for _, l in buf)
                chunks.append({"chunk_id": f"X{mi:02d}_{len(chunks):05d}", "section_id": sec["id"],
                               "section": sec["path"], "pages": sorted({q for q, _ in buf}), "text": text,
                               "tokens": ntok(text)})
            buf, btok = [], 0
        for q, l in sec["lines"]:
            t = ntok(l) + 1
            if btok + t > 256 and buf:
                flush()
            buf.append((q, l))
            btok += t
        flush()
    md = [f"# {label}: {meta_title}"]
    for sec in sections:
        md += [f"## {sec['title']}", f"<!-- page {sec['page_start']} -->"]
        last = sec["page_start"]
        for q, l in sec["lines"]:
            if q != last:
                md.append(f"<!-- page {q} -->")
                last = q
            md.append(l)
        md.append("")
    toc_secs = [{"number": f"M{mi:02d}", "level": 1, "title": f"M{mi:02d} {label}", "text": ""}]
    toc_secs += [{"number": s["number"], "level": 2, "title": s["title"],
                  "text": "\n".join(l for _, l in s["lines"])} for s in sections]
    return chunks, toc_secs, "\n".join(md) + "\n"


def build():
    pdfs = sorted(EXTRA.glob("*.pdf"))
    assert len(pdfs) >= max(SIZES.values()), f"need {max(SIZES.values())} extra manuals, found {len(pdfs)}"
    parsed = [parse_manual(p, i + 1) for i, p in enumerate(pdfs[:max(SIZES.values())])]
    main_chunks = load_chunks(256)
    main_secs = [json.loads(l) for l in open(PROC / "sections.jsonl")]
    for name, n in SIZES.items():
        d = OUT / name
        if d.exists():
            shutil.rmtree(d)
        (d / "corpus").mkdir(parents=True)
        for f in CORPUS.glob("*.md"):
            shutil.copy(f, d / "corpus" / f.name)
        chunks = list(main_chunks)
        secs = list(main_secs)
        for i, (ch, ts, md) in enumerate(parsed[:n]):
            chunks += ch
            secs += ts
            (d / "corpus" / f"x{i + 1:02d}-{pdfs[i].stem}.md").write_text(md)
        with open(d / "chunks_256.jsonl", "w") as f:
            for c in chunks:
                f.write(json.dumps(c) + "\n")
        with open(d / "sections.jsonl", "w") as f:
            for s in secs:
                f.write(json.dumps({k: s[k] for k in ("number", "level", "title", "text")}) + "\n")
        toks = sum(c["tokens"] for c in chunks)
        print(f"{name}: manuals={n + 1} chunks={len(chunks)} tokens={toks} files={len(list((d / 'corpus').glob('*.md')))}")


if __name__ == "__main__":
    build()

