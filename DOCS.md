# Documentation

Reference for what the experiments used and how the code is organised: models and their sources, serving setup,
settings, data, and where each reported number comes from. The README gives the overview.

- [1. Pipelines](#1-pipelines)
- [2. Code layout and entry points](#2-code-layout-and-entry-points)
- [3. Models](#3-models)
- [4. Serving (vLLM)](#4-serving-vllm)
- [5. Generation, retrieval and agent settings](#5-generation-retrieval-and-agent-settings)
- [6. Data](#6-data)
- [7. Fine-tuning](#7-fine-tuning)
- [8. Grading](#8-grading)
- [9. Hardware and software](#9-hardware-and-software)
- [10. Results files and paper mapping](#10-results-files-and-paper-mapping)
- [11. Reproducing](#11-reproducing)
- [12. Notes](#12-notes)

## 1. Pipelines

| Label | Arm name in traces | Pipeline | Code |
|---|---|---|---|
| CB | `C1_closed` | Closed book, no context | `hybrid_single_pass/pipeline.py` |
| H0 | `C1_hybrid_k5` | Single pass: Qwen3-Embedding-0.6B + BM25 fused with RRF, top 5, no reranker | `hybrid_single_pass/pipeline.py` |
| V2 | `V2_best` | Single pass with the tuned retriever: EmbeddingGemma 2 (exact Faiss) + BM25, RRF, top 20 reranked by bge-reranker-v2-m3, top 5 | `hybrid_single_pass/pipeline.py` |
| V3 | `V3_agent_vec` | Agent with one tool, `search_manual(query)`, backed by the V2 retriever | `agentic_vector_search/agent.py` |
| D4 | `D4_agent_bm25` | Same agent as V3, backed by BM25 only (no embedding model) | `agentic_vector_search/agent.py` |
| D1 | `D1_grep` | Agent with `grep_manual` (ripgrep, up to 60 lines) and `read_manual` (up to 80 lines) over the chapter markdown files | `grep_search/agent.py`, `grep_search/tools.py` |
| D2 | `D2_lean_grep` | Lean grep: `count_matches` tool, smaller outputs, older tool outputs replaced by stubs | `grep_search/variants.py` |
| D3 | `D3_gen_grep` | Generate-then-grep: the model writes likely verbatim terms, one batched ripgrep ranks windows by distinct terms nearby, then the D1 loop continues | `grep_search/variants.py` |
| D5 | `D5_toc` | Table-of-contents navigation: `list_chapters`, `list_sections`, `read_section` (no search) | `grep_search/variants.py` |
| RAFT | `C1_hybrid_k5`, `C5_*` in `baseline_lfm25-raft-p100` | LFM2.5-1.2B fine-tuned for reading gold + distractor contexts (P = 1.0), evaluated with its RAFT prompt | `hybrid_single_pass/raft/` |
| RAFT-T | `D1_grep`, `V2_best` in `agents_qwen35-4b-raftt` | Qwen3.5-4B fine-tuned on Qwen3.8-27B D1 grep-agent conversations | `grep_search/raftt/` |

Probes (`experiments/run_baselines.py`), run on the 171 answerable questions:

| Arm | Context |
|---|---|
| `C5_oracle` | The gold chunk(s) only |
| `C5_oracle+dist` | Gold + 4 hard distractors (top hybrid hits that do not contain the evidence), gold at a random slot |
| `C5_cf_oracle` | As `oracle+dist` on the 59 questions with a numeric answer value in the gold chunk, with that value altered (each digit shifted by +3 mod 10, no leading zero) |

The distractor choice, gold slots and counterfactual edits are saved with each run as `c5_plan.json`.

All agents share one loop (`shared/agent.py`). Each round, the model either answers or calls tools, and the tool
outputs are appended to the conversation. After six rounds of tool use it is told the search budget is exhausted
and must answer without tools.

## 2. Code layout and entry points

Packages are organised by approach, following the authors' contributions:

| Directory | Contents | Author |
|---|---|---|
| `hybrid_single_pass/` | Retrieval components (`retrievers.py`), single-pass answering (`pipeline.py`), V2 retriever selection (`tune_retriever.py`), vector-store wrappers (`vector_stores.py`), reading-oriented RAFT (`raft/`) | Alexey Grishakov |
| `grep_search/` | ripgrep tools (`tools.py`), grep agent D1 (`agent.py`), harness variants D2/D3/D5 (`variants.py`), tool-trajectory RAFT-T (`raftt/`) | Soobum Huh |
| `agentic_vector_search/` | Search agent over a ranked index: V3 (V2 retriever) and D4 (BM25) | Wooil Jung |
| `shared/` | Model client, corpus access, agent loop, grading and judge, resumable runner, trace records, LoRA training loop | |
| `experiments/` | Command-line entry points that produce `results/` | |
| `analysis/` | Tables, figure and judge calibration from `results/` (no inference) | |
| `data_prep/` | Download, parse and split the manuals, build the 20-manual corpus, teacher QA, QA validation | |
| `docker/` | vLLM compose files for both machines and the LFM3 image | |
| `scripts/` | End-to-end run order on the DGX Spark, and the RTX PRO 6000 latency run | |

Run every module from the repository root with `uv run python -m <package>.<module>`.

| Module | What it does | Output |
|---|---|---|
| `data_prep.fetch_sources [--main-only]` | Downloads the manuals in `data_prep/sources.json` and checks their SHA-256 | `data/raw/` |
| `data_prep.ingest [pdf]` | Parses the manual into sections, chunks (128/256/512 tokens) and chapter markdown | `data/processed/` |
| `data_prep.split` | Test/train split by level-2 section group (60% of each chapter's groups go to test); dumps the test chunks in 4 batches for question writers | `data/processed/split.json`, `data/qa/work/` |
| `data_prep.validate_qa [files]` | Checks QA schema, gold chunk ids, verbatim evidence quotes and answer aliases | exit code |
| `data_prep.scale_corpus` | 20-manual corpus (main manual + 19 distractor manuals) | `data/processed/scale/s20/` |
| `data_prep.teacher_qa` | Qwen3.8-27B writes up to 3 QA pairs per train chunk with a verbatim quote | `data/teacher_qa.jsonl` |
| `hybrid_single_pass.tune_retriever` | Selects V2 on the teacher dev set, reports it on the test set (no LLM) | `results/retrieval/` |
| `hybrid_single_pass.raft.make_data [--p 1.0]` | RAFT examples from teacher QA, train sections only | `data/raft/` |
| `hybrid_single_pass.raft.train --base --out` | LoRA SFT, merge, save under `$RAG_MODELS/<out>` | `results/training/<out>.json` |
| `grep_search.raftt.make_data` | Train-only grep corpus, near-miss questions, 27B D1 teacher traces, filtering | `data/raftt/` |
| `grep_search.raftt.train --base --out` | Multi-turn LoRA SFT on assistant turns, merge, save | `results/training/<out>.json` |
| `experiments.run_baselines --model [--port] [--parts c1,probes] [--prompt rag\|raft] [--no-think-kw] [--max-tokens]` | CB, H0 and the C5 probes | `results/traces/baseline_<model>/` |
| `experiments.run_agents --reader [--port] [--arms] [--scope main\|s20] [--limit] [--workers] [--run]` | V2, V3, D1–D5 | `results/traces/agents_[<scope>_]<reader>/` |
| `experiments.context_injection --model [--port]` | Context-injection latency sweep | `results/context_injection/` |
| `experiments.vector_stores` | Vector-store microbenchmark (runs its own subprocess workers) | `results/vector_stores/` |
| `experiments.fixed_costs` | Load, build, update and memory costs of grep, BM25 and vector search | `results/fixed_costs.csv` |
| `experiments.judge <run> ...` | Adds judge verdicts to trace files in place | `results/traces/` |
| `analysis.judge_calibration` | Judge vs blind grader vs alias matcher agreement | `results/judge_calibration/` |
| `analysis.paper_tables` | All reported tables | `results/tables/` |
| `analysis.figure` | Figure 1 (accuracy vs cumulative prompt tokens) | `results/figures/` |

The client registers `qwen27` on port 8101 and `lfm3` on port 8102. Any other served model is addressed with
`--model/--reader <served name> --port <port>`. Readers get `chat_template_kwargs: {"enable_thinking": false}`
unless `--no-think-kw` is given (Inkling-2-Mini, whose thinking is set by the server default instead).

## 3. Models

Weights are not in the repository. Download each model into a folder under `$RAG_MODELS` with the directory name
below (default `$RAG_MODELS` is `./models`, which is gitignored). For example:

```bash
uvx --from huggingface_hub hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir "$RAG_MODELS/Qwen3.5-4B"
```

Readers:

| Paper name | Served name | Hugging Face repository | Revision | Weights | Directory |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | `qwen35-0p8b` | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` | BF16 | `Qwen3.5-0.8B` |
| LFM2.5-1.2B | `lfm25-1p2b` | `LiquidAI/LFM2.5-1.2B-Instruct` | `b9d816ab510f9a28dca37cb182e9da8b0226e13c` | BF16 | `LFM2.5-1.2B-Instruct` |
| LFM3-1.7B | `lfm3` | `LiquidAI/LFM3-1.7B-NVFP4` | `cfe4b5eabe33e828256f760f72c0af600ceff0ad` | NVFP4 | `LFM3-1.7B-NVFP4` |
| Qwen3.5-2B | `qwen35-2b` | `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` | BF16 | `Qwen3.5-2B` |
| Gemma 4 E2B | `gemma4-e2b` | `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` | BF16 | `gemma-4-E2B-it` |
| Granite 4.1 3B | `granite41-3b` | `ibm-granite/granite-4.1-3b` | `c0650403e44e78ec0262dab1c90914c65b196c4e` | BF16 | `granite-4.1-3b` |
| Qwen3.5-4B | `qwen35-4b` | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | BF16 | `Qwen3.5-4B` |
| Inkling-2-Mini | `inkling2-mini` | `thinkingmachines/Inkling-2-Mini` | downloaded 2026-11-22, revision not recorded | NVFP4 + MXFP8 | `Inkling-2-Mini` |
| Qwen3.8-27B | `qwen27` | `nvidia/Qwen3.8-27B-NVFP4` | `482ca0f3832238542f8f5295dde86b5f22711d80` | NVFP4 (ModelOpt) | `Qwen3.8-27B-NVFP4` |

Fine-tuned readers (created by the training modules, not downloaded):

| Paper name | Served name | Base | Directory |
|---|---|---|---|
| LFM2.5-1.2B + RAFT | `lfm25-raft-p100` | LFM2.5-1.2B-Instruct | `LFM2.5-1.2B-RAFT-P100` |
| Qwen3.5-4B + RAFT-T | `qwen35-4b-raftt` | Qwen3.5-4B | `Qwen3.5-4B-RAFTT` (adapter in `Qwen3.5-4B-RAFTT-adapter`) |

Retrieval models (loaded in-process with sentence-transformers):

| Role | Hugging Face repository | Revision | Directory | Query / document prefix |
|---|---|---|---|---|
| H0 embedder, context-injection sweep, RAFT distractors | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | `Qwen3-Embedding-0.6B` | instruction prompt / none |
| V2 / V3 embedder | `google/embeddinggemma-2` | `f9972ac22e696a105c482202646979e33e4b5a1e` | `embeddinggemma-2` | `task: search result \| query: ` / `title: none \| text: ` |
| Retriever selection candidate, vector-store benchmark | `google/embeddinggemma-300m` | `bfa3c846ac738e62aa61806ef9112d34acb1dc5a` | `embeddinggemma-300m` | as above |
| Retriever selection candidate | `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | `bge-small-en-v1.5` | `Represent this sentence for searching relevant passages: ` / none |
| Reranker (V2, V3) | `BAAI/bge-reranker-v2-m3` | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | `bge-reranker-v2-m3` | |

EmbeddingGemma runs in bf16 because it does not support fp16 activations. Embeddings are L2-normalised, so the
exact Faiss inner-product index computes cosine similarity.

## 4. Serving (vLLM)

All readers and the judge are served by vLLM behind its OpenAI-compatible API. The compose files take the model
folder from `RAG_MODELS` and a writable cache folder (compiled kernels, Hugging Face cache) from `RAG_CACHE`.
Each service is in its own profile, so `docker compose up -d <service>` starts only that server, bound to
127.0.0.1.

| Image | Digest | Used for |
|---|---|---|
| `vllm/vllm-openai:v0.34.0` | `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` | Qwen3.8-27B, Qwen3.5, Gemma 4, Granite 4.1, LFM2.5 and the fine-tuned readers |
| `vllm/vllm-openai:nightly-647a76866b4559a74e27d1c6b55fbffe85c07ce4` | `sha256:7a46a81f0539b4a1b407fe2c29abbe0b130eeee4e4597f4ed357863af9e36086` | Inkling-2-Mini (needs vLLM PR #69028, merged 2026-11-21, not in v0.34.0) |
| `rag226-vllm-lfm3:v0.33.0`, built from `docker/lfm3/` | base `vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e` | LFM3-1.7B |

**LFM3 image.** LFM3 support (`Lfm3ForCausalLM`) arrived in vLLM after v0.33.0. `docker/lfm3/lfm3-text.patch` is
the unmodified `vllm/` part of upstream PR #65826, "[Model] Add LFM3-Text" (merge commit
`c96e5f60bbdd7b523d56f6e7cb9b39e0a7013287`). It adds `models/lfm3.py` and the LFM3 config, registers both, and
extends the Triton causal-conv1d kernels to width 7, the conv cache length LFM3 needs. vLLM's own `Lfm3Config` is
used, without `--trust-remote-code`. The Dockerfile applies the patch, checks that the architecture is registered,
and sets `TORCH_CUDA_ARCH_LIST=12.1a` for the GB10. On the Spark the image was built on top of a local base that
also carried a safetensors fast-loading plugin. That plugin only changes weight-loading speed, so the Dockerfile
here starts from the stock v0.33.0 image.

**Flags common to all servers:** `--enable-prefix-caching`, `--enable-prompt-tokens-details` (cached-token
counts), `--enable-auto-tool-choice`, `--seed=0`.

| Server | Model-specific flags |
|---|---|
| `qwen27` | `--max-model-len=131072 --max-num-seqs=16 --max-num-batched-tokens=8192 --kv-cache-dtype=fp8_e4m3 --language-model-only --reasoning-parser=qwen3 --tool-call-parser=qwen3_coder --default-chat-template-kwargs={"enable_thinking":false} --speculative-config={"method":"mtp","num_speculative_tokens":3}` |
| `lfm3` | `--max-model-len=65536 --max-num-seqs=16 --max-num-batched-tokens=8192 --reasoning-parser=qwen3 --tool-call-parser=qwen3_coder` |
| Qwen3.5 (incl. RAFT-T) | `--max-model-len=32768 --kv-cache-memory=4000000000 --language-model-only --tool-call-parser=qwen3_coder --reasoning-parser=qwen3` |
| `gemma4-e2b` | `--max-model-len=32768 --kv-cache-memory=4000000000 --language-model-only --tool-call-parser=gemma4 --reasoning-parser=gemma4` |
| `granite41-3b` | `--max-model-len=32768 --kv-cache-memory=4000000000 --tool-call-parser=granite4` |
| LFM2.5 (incl. RAFT) | `--max-model-len=32768 --kv-cache-memory=4000000000 --tool-call-parser=lfm2` |
| `inkling2-mini` | `--max-model-len=32768 --max-num-batched-tokens=2048 --kv-cache-memory=6500000000 --language-model-only --tool-call-parser=inkling --reasoning-parser=inkling --default-chat-template-kwargs={"reasoning_effort":"none"} --speculative-config={"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}` |

**Memory.** The DGX Spark shares 128 GB between CPU and GPU, and the 27B judge stays resident while another
reader runs. `docker/compose.spark.yaml` therefore caps each container's host memory: 50 GB for the 27B, 16 GB
for small models, 32 GB for Inkling-2-Mini. It also sizes each vLLM GPU pool as a fraction of the ~121.7 GiB
visible to CUDA: 0.38 for the 27B, 0.10–0.11 for small models, 0.22 for Inkling. Inkling keeps
`--max-num-batched-tokens` at 2048 because its sliding-window layers reserve window plus chunk per request.
`docker/compose.rtx6000.yaml` holds the 27B server for the RTX PRO 6000 latency run, with the same flags. Its GPU
fraction (0.48 of 96 GB) gives the same ~46 GiB pool as on the Spark.

## 5. Generation, retrieval and agent settings

| Setting | Value |
|---|---|
| Sampling | temperature 0, seed 0, streaming (TTFT measured client-side) |
| Output tokens | CB, H0 and probes: 200. Agents and V2: 300 per model turn. Inkling-2-Mini: 1024 everywhere (it emits reasoning tokens even at effort "none") |
| Agent budget | 6 tool rounds, then a forced answer without tools |
| Grep tool limits | D1: `grep_manual` up to 60 output lines (context up to 10 lines), `read_manual` up to 80 lines. D2: 25-line greps with 1 context line, 40-line reads, stubbed history. D3: one batched grep (up to 12 terms, 6 windows, 70 lines), then the D1 loop with 5 remaining rounds |
| ripgrep | 14.1.0, `--line-number --no-heading --color=never`, case-insensitive regex, 10 s timeout |
| Chunks | Section-aware, ≤ 256 cl100k tokens, whole lines, no overlap, prefixed with the section path. 609 chunks for the manual, 3,504 for the 20-manual corpus |
| BM25 | bm25s with English stopwords and the PyStemmer English stemmer |
| Hybrid fusion | Reciprocal-rank fusion (k = 60) of the top 50 dense and top 50 BM25 hits |
| Reranking | bge-reranker-v2-m3 over the top 20 fused candidates |
| Passages injected | k = 5, as numbered excerpts with section path and page |
| Retriever selection | On 506 teacher questions from train sections: highest evidence recall@5, then MRR@10. V2 reaches 95.1% gold-evidence recall@5 on the 171 answerable test questions, vs 91.1% for the best dense-only configuration (V1) |
| Latency runs | 30-question strided subset (every n-th test question, keeping the type mix), one worker, nothing else running on the GPU |
| Context-injection sweep | 16 answerable questions, L ∈ {128, 256, 512}, k ∈ {0, 1, 3, 5, 10, 20}, fixed 32- or 128-token outputs (`ignore_eos`), a random nonce at the start of each prompt so every request is a full prefill |

## 6. Data

**Corpus.** Victron Energy Cerbo GX / GX device manual, Revision 42 (10/2026), 261 pages. The 20-manual scaling
corpus adds 19 other Victron manuals that share its vocabulary. Every manual is listed in
`data_prep/sources.json` with its URL, revision, page count, size and SHA-256. Victron serves manuals at
unversioned URLs, so `fetch_sources` exits with an error when a downloaded file's hash does not match. A newer
revision would change chunk ids and break the gold-chunk references in the QA set.

**Processing.** `ingest` extracts text with PyMuPDF from page 9 on (pages 1–8 are the cover and table of
contents). It drops running footers, re-joins list markers, and locates all 396 table-of-contents headings in the
text. It then writes `sections.jsonl` (396 sections), `chunks_<L>.jsonl` and 23 chapter markdown files with
`<!-- page N -->` markers. All three views hold the same extracted text.

**Split.** Level-2 section groups are split 60/40 into test and train within each chapter (seed 226). The QA set
was written from test sections only. Teacher QA, retriever selection, RAFT and RAFT-T use train sections only.
Inference-time retrieval always searches the whole manual.

**Benchmark (`data/qa/test.jsonl`, committed).** 197 questions: exact values/identifiers 48, paraphrase 47,
procedural 32, table 24, multi-hop 20, unanswerable near-misses 26. Four writer agents, from a model family not
among the evaluated models, drafted 200 items from the four test-split batches. Two independent verifier agents
then checked every item against the manual: 141 were kept as written, 56 revised and 3 dropped. Each item has:

| Field | Meaning |
|---|---|
| `id`, `qtype`, `question`, `answer` | Identifier, category, question, reference answer |
| `must_contain` | Alias groups; the deterministic grader requires one alias from every group |
| `gold_chunks` | `chunks_256` ids holding the evidence (empty for unanswerable) |
| `evidence_quotes` | Verbatim quotes from the gold chunks, used for evidence recall |

One multi-hop question (`b0_043`) also cites a chunk from a train section.

**Teacher QA (`data/teacher_qa.jsonl`, generated).** 506 pairs, each with a verbatim supporting quote, written by
Qwen3.8-27B from train chunks of at least 40 tokens.

**Judge-calibration sample (`data/judge_cal/`, committed).** 153 answers: 17 from each of 9 configurations, with
up to 4 per configuration where the judge and the alias matcher disagree. The configurations come from an early
27B sweep, so `key.jsonl` uses that sweep's arm names. `blind_inputs.jsonl` is what the blind grader saw
(question, reference, answer). `blind_verdicts.jsonl` holds its verdicts. `key.jsonl` holds the judge verdict and
alias-matcher result for the same sample ids.

Everything else under `data/` is gitignored and rebuilt by `data_prep/` and the `make_data` modules.

## 7. Fine-tuning

Both use LoRA (rank 16, alpha 32, dropout 0.05), batch size 1 with 8-step gradient accumulation, AdamW, a cosine
schedule with 5% warm-up, gradient clipping at 1.0, 2 epochs and seed 226. The adapter is merged and saved as a
servable checkpoint.

| | RAFT | RAFT-T |
|---|---|---|
| Base | LFM2.5-1.2B-Instruct | Qwen3.5-4B |
| Data | 473 train / 24 val. Question + 5 excerpts (gold at a random slot + 4 hard distractors from train sections); target `Evidence: "<quote>"` then `Answer: <answer>` | 444 train / 45 val. Qwen3.8-27B D1 conversations on a train-only grep corpus: teacher questions kept when the judge rates the answer correct, near-miss unanswerable questions kept when the answer abstains |
| Loss | Assistant answer only | All assistant turns (tool calls and final answer). Spans are found by rendering the chat template incrementally; examples that do not render prefix-stable are dropped |
| Adapters | All linear layers | Language-model linear layers only (attention, MLP and linear-attention projections) |
| Learning rate | 2e-4 | 1e-4 |
| Max length | 3,072 tokens | 12,288 tokens |
| Steps / time on the Spark | 119 / 27 min | 111 / 60 min |

RAFT-T saves the adapter before merging. On unified memory, saving the full merged model while a 50 GB LLM server
was resident once triggered the host OOM killer.

## 8. Grading

**Judge.** Qwen3.8-27B (thinking off, JSON output, 20 tokens) sees the question, the reference answer and the
answer to grade, and returns `correct`, `partial` or `incorrect`. Reported accuracy is the share of `correct`.
RAFT-style outputs are graded on their `Answer:` part. Counterfactual-probe rows are judged twice, against the
edited reference (`judge_cf`) and the original (`judge_orig`). "Follows the edit" is `judge_cf == correct`; "keeps
the original" is `judge_orig == correct and judge_cf != correct`.

**Deterministic grade** (`auto_correct` in traces): the answer must contain one alias from every `must_contain`
group, and unanswerable items must abstain. It serves as a progress signal during runs.

**Evidence recall** (`evidence_recall_large`): the share of an item's evidence quotes that appeared in the text the
reader saw. A quote counts if it appears verbatim, or as one contiguous span covering ≥ 60% of it.

**Calibration.** On the 153-answer sample, the judge agrees with the blind grading pass on 91.5% of answers (Cohen's
κ = 0.736, binary correct vs not). The blind pass was done by an LLM agent from a family that is not evaluated,
not by human annotators.

## 9. Hardware and software

| | DGX Spark | RTX PRO 6000 workstation |
|---|---|---|
| GPU | NVIDIA GB10, 128 GB unified memory (~121.7 GiB visible to CUDA) | RTX PRO 6000 Blackwell Max-Q, 96 GB, 300 W |
| CPU | 20-core Arm (10 Cortex-X925 + 10 Cortex-A725) | AMD Ryzen 9 9950X, 16 cores |
| Used for | Everything | Single-stream latency of the 27B (Table 3) |

Software: Python 3.12, uv (dependencies pinned in `uv.lock`), PyTorch 2.14.1 + CUDA 13.0, faiss-cpu 1.16.0,
chromadb 1.5.9, sqlite-vec 0.1.9, sentence-transformers 6.3.0, ripgrep 14.1.0, Docker with the NVIDIA Container
Toolkit. The RTX machine's environment is in `results/env/rtx6000.txt`, and the Spark's vector-store environment
is in `results/vector_stores/env.json`.

## 10. Results files and paper mapping

`results/traces/<run>/<arm>.jsonl` hold one JSON line per question. The fields are `qid`, `qtype`, `answer`,
`auto_correct`, `judge` (plus `judge_cf`/`judge_orig` for counterfactual rows), `evidence_recall_large`, `calls`,
`tools`, `retrieved` and `wall`. Each entry in `calls` has `model`, `role`, `prompt`, `cached` and `completion`
tokens, `ttft`, `total` and `finish`. Each entry in `tools` has `name`, `args`, `ms`, `n_matches`, `truncated` and
`valid_json`, or for single-pass rows the `retrieve` stage timings. The text the model saw is used for evidence
recall and not stored.

| Run | Contents |
|---|---|
| `baseline_<model>` | CB and H0 for the nine readers; probes for LFM2.5-1.2B and Qwen3.5-4B |
| `baseline_lfm25-raft-p100` | RAFT reader: H0 and probes with the RAFT prompt |
| `agents_<model>` | V3 and D1 for all nine readers; V2 and D4 for LFM3, Qwen3.5-4B, Inkling-2-Mini and Qwen3.8-27B; D2, D3 and D5 for Qwen3.8-27B |
| `agents_qwen35-4b-raftt` | RAFT-T reader: D1 and V2 |
| `agents_s20_qwen27` | 20-manual corpus: V3 and D3 |
| `latency_spark_qwen27`, `latency_rtx6000_qwen27` | Single-stream latency, 30 questions, V2/V3/D4/D1 |

| Paper item | Source | Generated table |
|---|---|---|
| Table 1 (CB, H0, V3, D1) | `baseline_*`, `agents_*` | `tables.md` Table 1, `accuracy.csv` |
| Tool-use failures (no tool call, zero-match greps) | `agents_*` | `tables.md`, `accuracy.csv` (`no_tool_questions`, `grep_calls`, `grep_zero_match`) |
| Table 2 and the token / multi-hop numbers | `agents_{lfm3,qwen35-4b,inkling2-mini,qwen27}` | `tables.md` Table 2, `accuracy.csv` |
| Figure 1 | `agents_qwen35-4b`, `agents_qwen27`, `agents_qwen35-4b-raftt` | `results/figures/accuracy_context.{pdf,png}` |
| Grep harness variants | `agents_qwen27` (D1, D2, D3, D5) | `tables.md` |
| Stage medians and Table 3 | `latency_*_qwen27` | `latency.csv`, `hardware.csv` |
| Context-injection sweep | `results/context_injection/*_sweep.csv` | `context_injection.csv` |
| Context-use probes and RAFT | `baseline_{lfm25-1p2b,qwen35-4b,lfm25-raft-p100}` | `baselines.csv` |
| RAFT-T | `agents_qwen35-4b`, `agents_qwen35-4b-raftt`, `results/training/` | `tables.md` |
| Vector stores | `results/vector_stores/partA.csv` | `tables.md` |
| Fixed costs | `results/fixed_costs.csv` | `tables.md` |
| Corpus scale | `agents_qwen27`, `agents_s20_qwen27` | `tables.md` |
| Retriever selection (V2, 95.1% vs 91.1%) | `results/retrieval/{dev,test}.csv`, `choice.json` | |
| Judge calibration | `data/judge_cal/` | `results/judge_calibration/agreement.json` |

## 11. Reproducing

The stored traces are enough to regenerate every table and the figure:

```bash
uv sync
uv run python -m analysis.judge_calibration
uv run python -m analysis.paper_tables
uv run python -m analysis.figure
```

`scripts/reproduce_spark.sh` lists the full run order on the DGX Spark. It covers data preparation, teacher QA and
retriever selection, the latency and context-injection runs, all readers, both fine-tunes, judging, the
vector-store and fixed-cost benchmarks, and the analysis. `scripts/latency_rtx6000.sh` is the RTX PRO 6000 run.
Both need `RAG_MODELS` set and Docker with GPU access. Runs resume: re-running skips questions that already have
an error-free trace row, and the judge skips rows that already have a verdict. The vector-store benchmark sets
its thread count to the machine's CPU count.

## 12. Notes

- The Qwen3.8-27B CB and H0 rows (`baseline_qwen27`) were produced by the same functions and settings as the other
  readers, as part of an earlier 27B sweep. Only the `arm` field was renamed to `C1_closed` / `C1_hybrid_k5`;
  every other field is unchanged.
- The probes and the RAFT reader evaluation use the `C5_` / `C1_` arm prefixes inside traces; the paper calls these
  the probes, CB and H0.
- ripgrep is called without `--sort`, so when matches span several files their output order can change between
  runs, which can change what falls inside the 60-line output window. This applied to the original runs as well.
- `data/raft/` rebuilt today differs from the training data used for the paper's RAFT model in 28 of 473 training
  examples and 1 of 24 validation examples. The difference is one hybrid-retrieval distractor choice; the
  questions and targets are identical. The original code rebuilt today gives the same result as this repository.
- For the same reason, a fresh probe plan can differ slightly from the stored `c5_plan.json` files. For
  `baseline_qwen35-4b`, 14 of 171 questions get the same distractors in a different order or one different
  distractor. Gold chunks, slots and counterfactual values are unchanged. The stored plans are the ones the reported
  probe traces were produced with.
