from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import httpx

from shared.paths import RAW

SOURCES = Path(__file__).with_name("sources.json")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-only", action="store_true", help="only the Cerbo GX manual")
    a = ap.parse_args()
    bad = 0
    for s in json.load(open(SOURCES)):
        if a.main_only and s["role"] != "main":
            continue
        dst = RAW / s["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (dst.exists() and sha256(dst) == s["sha256"]):
            print(f"downloading {s['file']} ({s['title']}, {s['revision']})", flush=True)
            with httpx.stream("GET", s["url"], follow_redirects=True, timeout=120) as r:
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
        ok = sha256(dst) == s["sha256"]
        bad += not ok
        print(f"{'ok      ' if ok else 'MISMATCH'} {s['file']}", flush=True)
    if bad:
        raise SystemExit(f"{bad} file(s) differ from the revision used in the paper (see DOCS.md, section 6)")


if __name__ == "__main__":
    main()

