from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"
INDEX = DATA / "index"
CHROMA = DATA / "chroma"
QA_TEST = DATA / "qa" / "test.jsonl"
TEACHER_QA = DATA / "teacher_qa.jsonl"

RESULTS = ROOT / "results"
TRACES = RESULTS / "traces"

MODELS = Path(os.environ.get("RAG_MODELS", str(ROOT / "models")))

