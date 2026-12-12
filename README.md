# Vector Retrieval vs. Grep-Based Search for Small Models

ECE 226, Fall 2026, Team 24 (UC San Diego): Wooil Jung, Alexey Grishakov, Soobum Huh.

Small language models cannot hold the details of a technical manual in their weights, so local question answering
needs external retrieval. One alternative to a vector RAG stack (embedding model, vector index, reranker) is to
give the model a fast text-search tool such as `ripgrep` and let it search the files itself. This repository
compares the two on 197 questions about the 261-page Victron Energy Cerbo GX manual, using nine readers from 0.8B
to 27B parameters served locally with vLLM on an NVIDIA DGX Spark, with latency also measured on an RTX PRO 6000.

## Approaches

| Approach | Pipelines | Code | Author |
|---|---|---|---|
| Hybrid single-pass retrieval | **H0**: Qwen3-Embedding-0.6B + BM25, RRF, top 5. **V2**: EmbeddingGemma 2 + BM25, RRF, top 20 reranked by bge-reranker-v2-m3, top 5. Reading-oriented **RAFT** fine-tuning | [`hybrid_single_pass/`](hybrid_single_pass) | Alexey Grishakov |
| Grep-based search | **D1**: agent with `grep_manual` and `read_manual` over the chapter markdown files. Variants **D2** (lean harness), **D3** (generate-then-grep) and **D5** (table-of-contents navigation). Tool-trajectory fine-tuning **RAFT-T** | [`grep_search/`](grep_search) | Soobum Huh |
| Agentic vector search | **V3**: agent with a `search_manual` tool backed by the V2 retriever. **D4**: the same agent backed by BM25 only | [`agentic_vector_search/`](agentic_vector_search) | Wooil Jung |

Closed book (**CB**) is the no-retrieval baseline. Answers are scored by a reference-guided Qwen3.8-27B judge.
Alexey Grishakov provided the DGX Spark and Wooil Jung the RTX PRO 6000.

## Results

Judge accuracy (%) on all 197 questions:

| Model | CB | H0 | V3 | D1 |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 4.1 | 56.3 | 3.0 | 2.5 |
| LFM2.5-1.2B | 3.6 | 40.6 | 25.9 | 14.7 |
| LFM3-1.7B | 12.7 | 66.0 | 83.8 | 52.3 |
| Qwen3.5-2B | 3.6 | 78.2 | 68.5 | 46.2 |
| Gemma 4 E2B | 14.7 | 76.1 | 78.7 | 20.8 |
| Granite 4.1 3B | 13.7 | 65.0 | 77.2 | 38.6 |
| Qwen3.5-4B | 9.1 | 85.3 | 88.3 | 74.6 |
| Inkling-2-Mini | 17.8 | 88.3 | 97.5 | 93.4 |
| Qwen3.8-27B | 13.2 | 87.3 | 97.5 | 95.9 |

Controlled comparison with the same retriever (accuracy % / mean cumulative prompt tokens per question):

| Model | V2 single pass | V3 vector agent | D1 grep agent | D4 BM25 agent |
|---|---:|---:|---:|---:|
| LFM3-1.7B | 68.0 / 1,393 | 83.8 / 2,991 | 52.3 / 6,592 | 75.6 / 3,480 |
| Qwen3.5-4B | 88.3 / 1,425 | 88.3 / 2,750 | 74.6 / 8,730 | 84.8 / 2,146 |
| Inkling-2-Mini | 92.4 / 1,446 | 97.5 / 4,154 | 93.4 / 12,012 | 96.4 / 4,417 |
| Qwen3.8-27B | 88.3 / 1,425 | 97.5 / 5,199 | 95.9 / 14,193 | 95.9 / 5,523 |

![Accuracy vs. cumulative prompt tokens](results/figures/accuracy_context.png)

- **Reading supplied evidence is easier than searching for it.** Every model gains substantially from single-pass
  retrieval, but agentic search collapses on the smallest models. Qwen3.5-0.8B makes no tool call on 189 of 197
  V3 questions and on all 197 D1 questions. For Gemma 4 E2B, 285 of its 316 grep calls return no matches.
- **Grep can match vector search only on capable models, and it costs more.** On Qwen3.8-27B, D1 is within 3
  questions of V3 but uses 2.7× as many prompt tokens. Its median latency is 9.31 s vs 5.18 s on the DGX Spark,
  and 2.15 s vs 1.05 s on the RTX PRO 6000. The extra model turns, not search speed, dominate: D1's tools take a
  median 17 ms per question in total.
- **BM25 is the efficient embedding-free option.** D4 nearly matches V3 on the two largest readers with a similar
  token budget.
- **Tool-trace fine-tuning helps a 4B grep agent.** RAFT-T raises Qwen3.5-4B D1 accuracy from 74.6% to 86.3% and
  correct abstention from 84.6% to 96.2%, but raises mean prompt tokens from 8,730 to 12,150.

All numbers are regenerated from the stored traces by `analysis/` into [`results/tables/tables.md`](results/tables/tables.md).

## Repository layout

```
hybrid_single_pass/     retrievers, CB/H0/V2 answering, V2 retriever selection, vector stores, raft/
grep_search/            ripgrep tools, D1 agent, D2/D3/D5 variants, raftt/
agentic_vector_search/  V3 and D4 search agent
shared/                 vLLM client, corpus, agent loop, grading and judge, runner, traces, LoRA training loop
experiments/            entry points that produce results/ (baselines, agents, latency sweeps, benchmarks, judge)
analysis/               tables, figure and judge calibration from results/
data_prep/              manual download and parsing, train/test split, 20-manual corpus, teacher QA, QA validation
docker/                 vLLM compose files (DGX Spark, RTX PRO 6000) and the LFM3 image
scripts/                end-to-end run order on each machine
data/qa/test.jsonl      the 197-question benchmark
data/judge_cal/         judge-calibration sample
results/                traces of every reported run, derived tables, benchmark outputs, figure
```

## Quick start

```bash
uv sync
uv run python -m analysis.paper_tables
uv run python -m analysis.figure
```

This needs no models or GPU. [DOCS.md](DOCS.md) covers what was used: the model sources and revisions, vLLM images
and flags, generation and retrieval settings, data construction, fine-tuning, grading, hardware, and how each
result file maps to the paper. It also covers how to run the full pipeline.
