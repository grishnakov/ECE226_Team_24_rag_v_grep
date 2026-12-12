from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from shared.paths import RESULTS, TRACES

TABLES = RESULTS / "tables"
READERS = {"qwen35-0p8b": "Qwen3.5-0.8B", "lfm25-1p2b": "LFM2.5-1.2B", "lfm3": "LFM3-1.7B",
           "qwen35-2b": "Qwen3.5-2B", "gemma4-e2b": "Gemma 4 E2B", "granite41-3b": "Granite 4.1 3B",
           "qwen35-4b": "Qwen3.5-4B", "inkling2-mini": "Inkling-2-Mini", "qwen27": "Qwen3.8-27B",
           "qwen35-4b-raftt": "Qwen3.5-4B + RAFT-T", "lfm25-raft-p100": "LFM2.5-1.2B + RAFT"}
SHORT = {"C1_closed": "CB", "C1_hybrid_k5": "H0", "V2_best": "V2", "V3_agent_vec": "V3", "D1_grep": "D1",
         "D2_lean_grep": "D2", "D3_gen_grep": "D3", "D4_agent_bm25": "D4", "D5_toc": "D5"}
QTYPES = ["exact", "paraphrase", "procedural", "table", "multihop", "unanswerable"]
CONTROLLED = ["lfm3", "qwen35-4b", "inkling2-mini", "qwen27"]
FOUR = ["V2_best", "V3_agent_vec", "D4_agent_bm25", "D1_grep"]
STAGES = ["embed_ms", "search_ms", "rerank_ms", "build_ms", "sparse_ms"]


def load(run: str, arm: str) -> pd.DataFrame | None:
    f = TRACES / run / f"{arm}.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(l) for l in open(f)]
    for r in rows:
        calls = [c for c in r["calls"] if c["role"] == "answer"]
        r["prompt_tok"] = sum(c["prompt"] for c in calls)
        r["uncached_tok"] = sum(c["prompt"] - c["cached"] for c in calls)
        r["completion_tok"] = sum(c["completion"] for c in calls)
        r["llm_calls"] = len(calls)
        r["prefill_s"] = sum(c["ttft"] for c in calls)
        r["decode_s"] = sum(c["total"] - c["ttft"] for c in calls)
        tools = [t for t in r["tools"] if t.get("name") != "retrieve"]
        r["n_tools"] = len(tools)
        r["tool_ms"] = sum(t.get("ms", 0.0) for t in tools)
        greps = [t for t in tools if t.get("name") == "grep_manual"]
        r["grep_calls"] = len(greps)
        r["grep_zero"] = sum(t.get("n_matches") == 0 for t in greps)
        ret = next((t["timings"] for t in r["tools"] if t.get("name") == "retrieve"), {})
        for k in STAGES:
            r[k] = ret.get(k, 0.0)
        r["correct"] = r.get("judge") == "correct"
    return pd.DataFrame(rows)


def ci(p: float, n: int) -> float:
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / max(n, 1))


def runs(prefix: str) -> list[str]:
    return sorted(p.name for p in TRACES.glob(f"{prefix}_*") if p.is_dir())


def describe(run: str) -> tuple[str, str]:
    kind, rest = run.split("_", 1)
    if kind == "agents" and rest.startswith("s20_"):
        return rest[4:], "s20"
    return rest, "main"


def accuracy() -> pd.DataFrame:
    out = []
    for run in runs("baseline") + runs("agents"):
        reader, scope = describe(run)
        for arm in SHORT:
            d = load(run, arm)
            if d is None:
                continue
            n, p = len(d), d["correct"].mean()
            ans, una = d[d.qtype != "unanswerable"], d[d.qtype == "unanswerable"]
            row = {"run": run, "reader": reader, "scope": scope, "arm": arm, "n": n, "correct": int(d["correct"].sum()),
                   "acc": p, "ci": ci(p, n), "acc_answerable": ans["correct"].mean(),
                   "abstain_ok": una["correct"].mean() if len(una) else np.nan,
                   "prompt_tok": d["prompt_tok"].mean(), "uncached_tok": d["uncached_tok"].mean(),
                   "completion_tok": d["completion_tok"].mean(), "llm_calls": d["llm_calls"].mean(),
                   "tool_calls": d["n_tools"].mean(), "no_tool_questions": int((d["n_tools"] == 0).sum()),
                   "grep_calls": int(d["grep_calls"].sum()), "grep_zero_match": int(d["grep_zero"].sum()),
                   "ev_recall": d["evidence_recall_large"].dropna().mean(),
                   "errors": int((d["error"].fillna("") != "").sum())}
            for qt in QTYPES:
                s = d[d.qtype == qt]
                row[qt] = s["correct"].mean() if len(s) else np.nan
            out.append(row)
    return pd.DataFrame(out)


def latency() -> pd.DataFrame:
    out = []
    for run in runs("latency"):
        _, machine, reader = run.split("_", 2)
        for arm in SHORT:
            d = load(run, arm)
            if d is None:
                continue
            d = d[d["error"].fillna("") == ""]
            out.append({"machine": machine, "reader": reader, "arm": arm, "n": len(d), "wall_p50": d["wall"].median(),
                        "wall_p90": d["wall"].quantile(0.9), "embed_ms": d["embed_ms"].median(),
                        "search_ms": d["search_ms"].median() + d["sparse_ms"].median(),
                        "rerank_ms": d["rerank_ms"].median(), "build_ms": d["build_ms"].median(),
                        "tool_ms": d["tool_ms"].median(), "prefill_s": d["prefill_s"].median(),
                        "decode_s": d["decode_s"].median(), "llm_calls": d["llm_calls"].mean(),
                        "prompt_tok": d["prompt_tok"].mean()})
    order = {"spark": 0, "rtx6000": 1}
    return pd.DataFrame(out).sort_values("machine", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)


def hardware(lat: pd.DataFrame) -> pd.DataFrame:
    w = lat.pivot_table(index="arm", columns="machine", values="wall_p50").reindex(FOUR).reset_index()
    w["speedup"] = w["spark"] / w["rtx6000"]
    return w[["arm", "spark", "rtx6000", "speedup"]]


def baselines() -> pd.DataFrame:
    out = []
    for run in runs("baseline"):
        m = run.split("_", 1)[1]
        row = {"reader": m}
        for arm in ("C1_closed", "C1_hybrid_k5", "C5_oracle", "C5_oracle+dist"):
            d = load(run, arm)
            if d is not None:
                row[arm] = d["correct"].mean()
                row[f"{arm}_n"] = len(d)
        d = load(run, "C5_cf_oracle")
        if d is not None:
            row["cf_n"] = len(d)
            row["cf_follow"] = (d.judge_cf == "correct").mean()
            row["cf_prior"] = ((d.judge_orig == "correct") & (d.judge_cf != "correct")).mean()
        out.append(row)
    order = {k: i for i, k in enumerate(READERS)}
    return pd.DataFrame(out).sort_values("reader", key=lambda s: s.map(order)).reset_index(drop=True)


def context_injection() -> pd.DataFrame:
    out = []
    for f in sorted((RESULTS / "context_injection").glob("*_sweep.csv")):
        df = pd.read_csv(f)
        df = df[df.error.isna() | (df.error == "")]
        short = df[df.max_tokens == 32]
        b, a = np.polyfit(short.prompt_tokens, short.ttft_ms, 1)
        long = df[df.max_tokens == 128]
        tpot = (long.decode_ms / (long.completion_tokens - 1).clip(lower=1)).median()
        k5 = df[(df.k == 5) & (df.L == 256) & (df.max_tokens == 128)]
        k0 = df[(df.k == 0) & (df.L == 256) & (df.max_tokens == 128)]
        out.append({"model": f.stem.replace("_sweep", ""), "ttft_intercept_ms": a,
                    "prefill_tok_per_s": 1000 / b if b > 0 else np.nan, "tpot_ms": tpot, "decode_tok_per_s": 1000 / tpot,
                    "k5_embed_ms": k5.embed_ms.median(), "k5_search_ms": k5.search_ms.median(),
                    "k5_build_ms": k5.build_ms.median(), "k0_ttft_ms": k0.ttft_ms.median(),
                    "k5_ttft_ms": k5.ttft_ms.median(), "k5_prompt_tok": k5.prompt_tokens.mean(),
                    "k0_prompt_tok": k0.prompt_tokens.mean(), "k5_decode128_ms": k5.decode_ms.median(),
                    "injection_overhead_ms": k5.embed_ms.median() + k5.search_ms.median() + k5.build_ms.median()
                    + (k5.ttft_ms.median() - k0.ttft_ms.median())})
    return pd.DataFrame(out)


def pct(x: float) -> str:
    return "" if pd.isna(x) else f"{100 * x:.1f}"


def tok(x: float) -> str:
    return "" if pd.isna(x) else f"{x:,.0f}"


def get(acc: pd.DataFrame, run: str, arm: str) -> pd.Series | None:
    s = acc[(acc.run == run) & (acc.arm == arm)]
    return s.iloc[0] if len(s) else None


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def cell(acc, run, arm, col, fmt=pct) -> str:
    r = get(acc, run, arm)
    return "" if r is None else fmt(r[col])


def markdown(acc, lat, hw, base, c4) -> str:
    small = [m for m in READERS if m not in ("qwen35-4b-raftt", "lfm25-raft-p100")]
    md = ["# Paper tables", "", "Generated by `python -m analysis.paper_tables` from `results/`. Accuracy is the "
          "Qwen3.8-27B judge's `correct` rate in percent.", ""]
    md += ["## Table 1: closed book, single-pass hybrid H0, vector agent V3, grep agent D1 (197 questions)", "",
           table(["Model", "CB", "H0", "V3", "D1"],
                 [[READERS[m], cell(acc, f"baseline_{m}", "C1_closed", "acc"),
                   cell(acc, f"baseline_{m}", "C1_hybrid_k5", "acc"), cell(acc, f"agents_{m}", "V3_agent_vec", "acc"),
                   cell(acc, f"agents_{m}", "D1_grep", "acc")] for m in small]), ""]
    md += ["## Tool use of the agents", "",
           table(["Model", "Arm", "Questions without a tool call", "grep_manual calls", "Zero-match grep calls"],
                 [[READERS[m], SHORT[a], cell(acc, f"agents_{m}", a, "no_tool_questions", str),
                   cell(acc, f"agents_{m}", a, "grep_calls", str), cell(acc, f"agents_{m}", a, "grep_zero_match", str)]
                  for m in small for a in ("V3_agent_vec", "D1_grep")]), ""]
    md += ["## Table 2: controlled comparison with the frozen V2 retriever", "",
           table(["Model"] + [f"{SHORT[a]} acc" for a in ("V2_best", "V3_agent_vec", "D1_grep", "D4_agent_bm25")]
                 + [f"{SHORT[a]} prompt tok" for a in ("V2_best", "V3_agent_vec", "D1_grep", "D4_agent_bm25")],
                 [[READERS[m]] + [cell(acc, f"agents_{m}", a, "acc") for a in ("V2_best", "V3_agent_vec", "D1_grep",
                                                                              "D4_agent_bm25")]
                  + [cell(acc, f"agents_{m}", a, "prompt_tok", tok) for a in ("V2_best", "V3_agent_vec", "D1_grep",
                                                                              "D4_agent_bm25")]
                  for m in CONTROLLED]), ""]
    md += ["Per-question cost detail (means; uncached = prompt tokens minus prefix-cache hits):", "",
           table(["Model", "Arm", "Correct", "Acc", "Multi-hop acc", "Prompt tok", "Uncached tok", "Completion tok",
                  "LLM calls", "Tool calls"],
                 [[READERS[m], SHORT[a], cell(acc, f"agents_{m}", a, "correct", str), cell(acc, f"agents_{m}", a, "acc"),
                   cell(acc, f"agents_{m}", a, "multihop"), cell(acc, f"agents_{m}", a, "prompt_tok", tok),
                   cell(acc, f"agents_{m}", a, "uncached_tok", tok), cell(acc, f"agents_{m}", a, "completion_tok", tok),
                   cell(acc, f"agents_{m}", a, "llm_calls", lambda x: f"{x:.2f}"),
                   cell(acc, f"agents_{m}", a, "tool_calls", lambda x: f"{x:.2f}")]
                  for m in CONTROLLED for a in ("V2_best", "V3_agent_vec", "D1_grep", "D4_agent_bm25")]), ""]
    md += ["## Grep harness variants (Qwen3.8-27B)", "",
           table(["Arm", "Acc", "Prompt tok", "Uncached tok"],
                 [[SHORT[a], cell(acc, "agents_qwen27", a, "acc"), cell(acc, "agents_qwen27", a, "prompt_tok", tok),
                   cell(acc, "agents_qwen27", a, "uncached_tok", tok)]
                  for a in ("D1_grep", "D2_lean_grep", "D3_gen_grep", "D5_toc")]), ""]
    md += ["## Table 3: median end-to-end latency, Qwen3.8-27B, 30-question strided subset (s)", "",
           table(["Arm", "Spark", "RTX PRO 6000", "Speedup"],
                 [[SHORT[r.arm], f"{r.spark:.2f}", f"{r.rtx6000:.2f}", f"{r.speedup:.2f}x"] for r in hw.itertuples()]),
           "", "Stage medians (ms for retrieval stages and tools, s for model time):", "",
           table(["Machine", "Arm", "Wall s", "Embed ms", "Search+fusion ms", "Rerank ms", "Build ms", "Tools ms",
                  "TTFT s", "Decode s", "LLM calls"],
                 [[r.machine, SHORT[r.arm], f"{r.wall_p50:.2f}", f"{r.embed_ms:.1f}", f"{r.search_ms:.2f}",
                   f"{r.rerank_ms:.1f}", f"{r.build_ms:.3f}", f"{r.tool_ms:.0f}", f"{r.prefill_s:.2f}",
                   f"{r.decode_s:.2f}", f"{r.llm_calls:.2f}"]
                  for r in lat[lat.arm.isin(FOUR)].itertuples()]), ""]
    md += ["## Context-injection sweep (L = 256 tokens per chunk, 128-token answers, medians)", "",
           table(["Model", "TTFT k=0 ms", "TTFT k=5 ms", "Embed+search+build+extra TTFT at k=5 ms",
                  "Decode 128 tok ms"],
                 [[r.model, f"{r.k0_ttft_ms:.0f}", f"{r.k5_ttft_ms:.0f}", f"{r.injection_overhead_ms:.0f}",
                   f"{r.k5_decode128_ms:.0f}"] for r in c4.itertuples()]), ""]
    probe = base[base["reader"].isin(["lfm25-1p2b", "qwen35-4b", "lfm25-raft-p100"])]
    md += ["## Context-use probes and reading-oriented RAFT", "",
           table(["Model", "Oracle", "Oracle + 4 distractors", "CF follows edit", "CF keeps original", "H0",
                  "H0 abstention (26 unanswerable)"],
                 [[READERS[r["reader"]], pct(r.get("C5_oracle")), pct(r.get("C5_oracle+dist")), pct(r.get("cf_follow")),
                   pct(r.get("cf_prior")), pct(r.get("C1_hybrid_k5")),
                   cell(acc, f"baseline_{r['reader']}", "C1_hybrid_k5", "abstain_ok")] for _, r in probe.iterrows()]),
           ""]
    md += ["## Tool-trajectory RAFT-T (Qwen3.5-4B)", "",
           table(["Reader", "Arm", "Acc", "Gold-evidence recall", "Abstention", "Prompt tok"],
                 [[READERS[m], SHORT[a], cell(acc, f"agents_{m}", a, "acc"), cell(acc, f"agents_{m}", a, "ev_recall"),
                   cell(acc, f"agents_{m}", a, "abstain_ok"), cell(acc, f"agents_{m}", a, "prompt_tok", tok)]
                  for a in ("D1_grep", "V2_best") for m in ("qwen35-4b", "qwen35-4b-raftt")]), ""]
    train = []
    for f in sorted((RESULTS / "training").glob("*.json")):
        t = json.load(open(f))
        train.append([f.stem, t["base"], str(t.get("n_train", "")), str(t.get("n_val", "")), str(t["steps"]),
                      f"{t['val_loss_before']:.3f}", f"{t['val_loss_after']:.3f}", f"{t['train_seconds'] / 60:.0f}"])
    md += ["Fine-tuning runs (LoRA):", "",
           table(["Adapter", "Base", "Train", "Val", "Steps", "Val loss before", "Val loss after", "Minutes"], train), ""]
    md += ["## Corpus scale (Qwen3.8-27B; 1 manual vs 20 manuals)", "",
           table(["Arm", "1 manual acc", "20 manuals acc", "1 manual prompt tok", "20 manuals prompt tok"],
                 [[SHORT[a], cell(acc, "agents_qwen27", a, "acc"), cell(acc, "agents_s20_qwen27", a, "acc"),
                   cell(acc, "agents_qwen27", a, "prompt_tok", tok), cell(acc, "agents_s20_qwen27", a, "prompt_tok", tok)]
                  for a in ("V3_agent_vec", "D3_gen_grep")]), ""]
    vs = pd.read_csv(RESULTS / "vector_stores" / "partA.csv")
    vs = vs[vs.status == "ok"]
    md += ["## Vector stores (warm batch-1 query, k = 10, 609 chunks)", "",
           table(["Embedder", "d", "Store", "p50 us", "p99 us", "Recall@10 vs exact"],
                 [[r.emb, str(r.d), r.store, f"{1000 * r.p50_ms:.0f}", f"{1000 * r.p99_ms:.0f}", f"{r.recall10:.3f}"]
                  for r in vs.itertuples()]), ""]
    fc = pd.read_csv(RESULTS / "fixed_costs.csv")
    md += ["## Fixed costs (main manual)", "",
           table(["Component", "Load s", "Build s", "Update one section s", "GPU GB", "Disk MB", "Query p50 ms"],
                 [[r.component, f"{r.load_s:.2f}", f"{r.build_s:.2f}", f"{r.update_one_section_s:.3f}",
                   f"{r.gpu_mem_gb:.2f}", f"{r.disk_mb:.2f}", f"{r.query_ms_p50:.3f}"] for r in fc.itertuples()]), ""]
    cal = RESULTS / "judge_calibration" / "agreement.json"
    if cal.exists():
        c = json.load(open(cal))
        md += ["## Judge calibration", "",
               table(["Pair", "Agreement", "Cohen's kappa"],
                     [[k.replace("_", " "), f"{v['agreement']:.3f}", f"{v['kappa']:.3f}"] for k, v in c.items()
                      if isinstance(v, dict)]), "", f"n = {c['n']}", ""]
    return "\n".join(md)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    acc = accuracy()
    lat = latency()
    hw = hardware(lat)
    base = baselines()
    c4 = context_injection()
    acc.to_csv(TABLES / "accuracy.csv", index=False)
    lat.to_csv(TABLES / "latency.csv", index=False)
    hw.to_csv(TABLES / "hardware.csv", index=False)
    base.to_csv(TABLES / "baselines.csv", index=False)
    c4.to_csv(TABLES / "context_injection.csv", index=False)
    text = markdown(acc, lat, hw, base, c4)
    (TABLES / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

