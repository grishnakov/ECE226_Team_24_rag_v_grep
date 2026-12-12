from __future__ import annotations

import os

THREADS = int(os.environ.get("C3_THREADS", str(os.cpu_count() or 1)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from shared.paths import CHROMA, INDEX, PROC, RESULTS, ROOT

OUT = RESULTS / "vector_stores"
K = 10
SEED = 226
EMBS = {"embeddinggemma": 768, "qwen3-emb": 1024}
STORES = ["faiss-flat", "faiss-flat-1t", "faiss-hnsw32", "torch-gpu-flat", "chromadb", "sqlite-vec"]
REPEAT, WARM, COLD_REPS = 6, 50, 3
ns = time.perf_counter_ns


def rss_mb() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return float("nan")


def mem_available_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("nan")


def du_mb(p: Path) -> float:
    if not p.exists():
        return float("nan")
    if p.is_file():
        return p.stat().st_size / 1e6
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def gpu_util() -> float:
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout
        return float(o.strip().splitlines()[0])
    except Exception:
        return float("nan")


def emit(row: dict):
    print("RESULT " + json.dumps(row), flush=True)


def log(*a):
    print(f"[stores {time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def pct(lat_ms: np.ndarray) -> dict:
    return {"p50_ms": float(np.percentile(lat_ms, 50)), "p95_ms": float(np.percentile(lat_ms, 95)),
            "p99_ms": float(np.percentile(lat_ms, 99)), "mean_ms": float(lat_ms.mean()), "n_queries": int(len(lat_ms))}


def recall(res: dict[int, list[int]], gt: np.ndarray) -> float:
    return float(np.mean([len(set(map(int, r[:K])) & set(map(int, gt[i]))) / K for i, r in res.items()]))


QUESTIONS_HAND = [
    "How do I power the Cerbo GX?", "What is in the box with the Cerbo GX?",
    "How do I connect a GX Touch 50 display?", "How can I disable the touch input on the display?",
    "What can the programmable relay be used for?", "How do I connect a VE.Bus Multi or Quattro to the GX device?",
    "Which battery monitors can be connected via VE.Direct?", "How do I connect a PV inverter to the GX device?",
    "Can I use a USB GPS with the Cerbo GX?", "How do I connect resistive tank level sensors?",
    "How can I extend the Bluetooth range?", "How do I set up remote monitoring on the VRM portal?",
    "How do I update the firmware of the GX device?", "What is the procedure for a factory reset?",
    "How do I access the Remote Console over the local network?", "How do I configure WiFi on the Cerbo GX?",
    "What does the network security profile setting do?", "How do I enable Modbus TCP?",
    "How do I set up an Energy Storage System (ESS)?", "How does generator auto start/stop work?",
    "What alarms can the GX device raise and how do I configure them?",
    "How do I connect the GX device to a marine MFD over NMEA 2000?", "What is DVCC and when should it be enabled?",
    "How do I connect a lithium battery with a CAN-bus BMS?", "What does the Boat page show?",
    "How do I enable demo mode?", "Which temperature sensors are supported?",
    "How do I monitor AC loads with an energy meter?", "How do I change the units shown in the interface?",
    "How many VE.Direct devices can I connect?", "How do I use Node-RED on Venus OS Large?",
    "How do I back up and restore the device settings?", "What does VE.Bus error 8 mean?",
    "How do I connect an EV charging station?", "What should I do if the GX device does not show up on VRM?",
]
TEMPLATES = ["What does the manual say about {}?", "How do I set up {}?", "Explain {}."]


def questions() -> list[str]:
    secs = [json.loads(l) for l in open(PROC / "sections.jsonl")]
    titles = [s["title"].split("\xa0", 1)[-1].strip() for s in secs]
    pick = np.linspace(0, len(titles) - 1, 100 - len(QUESTIONS_HAND)).round().astype(int)
    return QUESTIONS_HAND + [TEMPLATES[j % 3].format(titles[i]) for j, i in enumerate(pick)]


def qpath(emb: str) -> Path:
    return INDEX / f"c3_queries_{emb}.npy"


def persist_path(store: str, emb: str) -> Path:
    if store.startswith("faiss"):
        return INDEX / f"c3_{store}_{emb}.faiss"
    if store == "torch-gpu-flat":
        return INDEX / f"c3_torch_{emb}.npy"
    if store == "chromadb":
        return CHROMA / f"c3_{emb}"
    return INDEX / f"vec_c3_{emb}.db"


def import_store_lib(store: str) -> dict:
    mods = {}
    if store.startswith("faiss"):
        import faiss
        faiss.omp_set_num_threads(1 if store.endswith("-1t") else THREADS)
        mods["faiss"] = faiss
    elif store == "torch-gpu-flat":
        import torch
        torch.set_num_threads(THREADS)
        mods["torch"] = torch
    elif store == "chromadb":
        import chromadb
        mods["chromadb"] = chromadb
    else:
        import sqlite3

        import sqlite_vec
        mods["sqlite_vec"], mods["sqlite3"] = sqlite_vec, sqlite3
    return mods


def worker_encode(emb: str):
    from hybrid_single_pass.retrievers import Embedder, doc_embeddings
    from shared.corpus import load_chunks
    e = Embedder(emb)
    doc_embeddings(e, load_chunks(256), 256)
    Q = np.concatenate([e.encode_query(q) for q in questions()]).astype(np.float32)
    np.save(qpath(emb), Q)
    emit({"emb": emb, "nq": int(Q.shape[0])})


def worker_build(emb: str, store: str):
    from hybrid_single_pass import vector_stores as V
    E = np.load(INDEX / f"emb_{emb}_256.npy")
    Q = np.load(qpath(emb))
    gt = np.load(INDEX / f"c3_gt_{emb}.npy")
    r0 = rss_mb()
    mods = import_store_lib(store)
    extra = {}
    if store == "torch-gpu-flat":
        t = ns()
        mods["torch"].zeros(1, device="cuda")
        mods["torch"].cuda.synchronize()
        extra["cuda_init_s"] = (ns() - t) / 1e9
        g0 = mods["torch"].cuda.memory_allocated()
    r1 = rss_mb()
    p = persist_path(store, emb)
    t = ns()
    if store in ("faiss-flat", "faiss-flat-1t"):
        s = V.FaissFlat(E)
    elif store == "faiss-hnsw32":
        s = V.FaissHNSW(E, ef_search=64)
    elif store == "torch-gpu-flat":
        s = V.TorchFlat(E)
        mods["torch"].cuda.synchronize()
    elif store == "chromadb":
        s = V.Chroma(E, tag=f"c3_{emb}")
    else:
        s = V.SqliteVec(E, tag=f"c3_{emb}")
    build_s = (ns() - t) / 1e9
    s.search(Q[:1], K)
    r2 = rss_mb()
    t = ns()
    if store.startswith("faiss"):
        mods["faiss"].write_index(s.index, str(p))
    elif store == "torch-gpu-flat":
        np.save(p, E.astype(np.float16))
    persist_s = (ns() - t) / 1e9
    if store == "torch-gpu-flat":
        extra["gpu_mem_mb"] = (mods["torch"].cuda.memory_allocated() - g0) / 1e6
    rng = np.random.default_rng(SEED)
    for i in rng.integers(0, len(Q), WARM):
        s.search(Q[i:i + 1], K)
    order = rng.permutation(np.repeat(np.arange(len(Q)), REPEAT))
    extra["gpu_util_pct"] = gpu_util()
    lat, res = [], {}
    for i in order:
        q = Q[i:i + 1]
        t0 = ns()
        r = s.search(q, K)
        lat.append(ns() - t0)
        res.setdefault(int(i), [a for a, _ in r])
    lat = np.asarray(lat) / 1e6
    emit({"emb": emb, "d": int(E.shape[1]), "N": int(E.shape[0]), "store": store,
          "threads": 1 if store.endswith("-1t") else THREADS, "build_s": build_s, "persist_s": persist_s,
          **pct(lat), "recall10": recall(res, gt), "rss_import_mb": r1 - r0, "rss_index_mb": r2 - r1,
          "disk_mb": du_mb(p), **extra})


def worker_cold(emb: str, store: str):
    t_start = ns()
    Q = np.load(qpath(emb))[:2]
    p = persist_path(store, emb)
    r0 = rss_mb()
    t0 = ns()
    mods = import_store_lib(store)
    t1 = ns()
    r1 = rss_mb()
    if store.startswith("faiss"):
        idx = mods["faiss"].read_index(str(p))
        if store == "faiss-hnsw32":
            idx.hnsw.efSearch = 64

        def fn(q):
            return idx.search(q, K)[1][0]
    elif store == "torch-gpu-flat":
        torch = mods["torch"]
        Et = torch.from_numpy(np.load(p)).to("cuda")

        def fn(q):
            qv = torch.from_numpy(q).to("cuda", dtype=torch.float16)
            return torch.topk((qv @ Et.T)[0], K)[1].cpu().numpy()
    elif store == "chromadb":
        col = mods["chromadb"].PersistentClient(path=str(p)).get_collection("chunks")

        def fn(q):
            return col.query(query_embeddings=q, n_results=K)["ids"][0]
    else:
        db = mods["sqlite3"].connect(str(p))
        db.enable_load_extension(True)
        mods["sqlite_vec"].load(db)
        db.enable_load_extension(False)

        def fn(q):
            return db.execute("select rowid, distance from v where embedding match ? and k = ? order by distance",
                              (q[0].tobytes(), K)).fetchall()
    t2 = ns()
    fn(Q[:1])
    t3 = ns()
    r2 = rss_mb()
    fn(Q[1:2])
    t4 = ns()
    emit({"emb": emb, "store": store, "cold_import_s": (t1 - t0) / 1e9, "cold_open_s": (t2 - t1) / 1e9,
          "cold_first_query_ms": (t3 - t2) / 1e6, "cold_second_query_ms": (t4 - t3) / 1e6,
          "cold_open_first_q_s": (t3 - t1) / 1e9, "cold_in_proc_s": (t3 - t_start) / 1e9,
          "cold_rss_import_mb": r1 - r0, "cold_rss_open_mb": r2 - r1})


def run_worker(*args) -> tuple[list[dict], float, int]:
    cmd = [sys.executable, "-m", "experiments.vector_stores", "--worker", *map(str, args)]
    t = ns()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT))
    wall = (ns() - t) / 1e9
    rows = [json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if p.returncode != 0:
        log(f"worker {args} failed rc={p.returncode}")
        log(p.stderr[-3000:])
    return rows, wall, p.returncode


def env_info() -> dict:
    import chromadb
    import faiss
    import sqlite_vec
    import torch
    return {"threads": THREADS, "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "faiss": faiss.__version__, "torch": torch.__version__, "chromadb": chromadb.__version__,
            "sqlite_vec": getattr(sqlite_vec, "__version__", "?"), "gpu": torch.cuda.get_device_name(0),
            "mem_available_gb_at_start": round(mem_available_gb(), 1), "date": time.strftime("%Y-%m-%d %H:%M")}


def run_all():
    import faiss
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    INDEX.mkdir(parents=True, exist_ok=True)
    (OUT / "env.json").write_text(json.dumps(env_info(), indent=2))
    rows = []
    for emb in EMBS:
        if not qpath(emb).exists():
            log(f"encoding queries with {emb}")
            run_worker("encode", "--emb", emb)
        E, Q = np.load(INDEX / f"emb_{emb}_256.npy"), np.load(qpath(emb))
        fi = faiss.IndexFlatIP(E.shape[1])
        fi.add(E)
        np.save(INDEX / f"c3_gt_{emb}.npy", fi.search(Q, K)[1])
        for store in STORES:
            r, _, rc = run_worker("build", "--emb", emb, "--store", store)
            if rc or not r:
                rows.append({"emb": emb, "store": store, "status": "failed"})
                continue
            row = r[0]
            colds = []
            for _ in range(COLD_REPS):
                c, wall, rc = run_worker("cold", "--emb", emb, "--store", store)
                if c:
                    colds.append({**c[0], "cold_proc_wall_s": wall})
            if colds:
                cdf = pd.DataFrame(colds).drop(columns=["emb", "store"]).median()
                row.update({k: float(v) for k, v in cdf.items()})
            row["status"] = "ok"
            log(f"{emb:<15} {store:<15} build {row['build_s'] * 1e3:8.1f} ms p50 {row['p50_ms'] * 1e3:8.1f} us "
                f"p99 {row['p99_ms'] * 1e3:8.1f} us rec {row['recall10']:.3f}")
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "partA.csv", index=False)
    for emb in EMBS:
        for store in STORES:
            p = persist_path(store, emb)
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        (INDEX / f"c3_gt_{emb}.npy").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["encode", "build", "cold"])
    ap.add_argument("--emb")
    ap.add_argument("--store")
    a = ap.parse_args()
    if a.worker:
        {"encode": lambda: worker_encode(a.emb), "build": lambda: worker_build(a.emb, a.store),
         "cold": lambda: worker_cold(a.emb, a.store)}[a.worker]()
        return
    run_all()


if __name__ == "__main__":
    main()

