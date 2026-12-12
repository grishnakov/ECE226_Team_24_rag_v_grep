from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from shared.paths import PROC

CORPUS = PROC / "corpus"
MAIN_LABEL = "the Victron Energy Cerbo GX / GX device manual"
SCALE_SCOPES = {"s20": 19}


def load_chunks(L: int = 256) -> list[dict]:
    return [json.loads(l) for l in open(PROC / f"chunks_{L}.jsonl")]


def chunk_doc_text(c: dict) -> str:
    return f"[{c['section']} | p.{c['pages'][0]}]\n{c['text']}"


@dataclass
class Scope:
    name: str
    corpus: Path
    sections: list[dict]
    chunks: list[dict] | None = None
    tag: str = ""
    doc_label: str = MAIN_LABEL


def main_scope() -> Scope:
    secs = [json.loads(l) for l in open(PROC / "sections.jsonl")]
    return Scope("main", CORPUS, secs)


def load_scope(name: str) -> Scope:
    if name == "main":
        return main_scope()
    d = PROC / "scale" / name
    chunks = [json.loads(l) for l in open(d / "chunks_256.jsonl")]
    secs = [json.loads(l) for l in open(d / "sections.jsonl")]
    n = SCALE_SCOPES[name]
    return Scope(name, d / "corpus", secs, chunks, f"_{name}",
                 f"a collection of {n + 1} Victron Energy product manuals (the Cerbo GX / GX device manual and "
                 f"{n} others)")

