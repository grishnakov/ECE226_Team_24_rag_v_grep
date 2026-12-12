#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${RAG_MODELS:?set RAG_MODELS to the folder that holds the model directories (see DOCS.md)}"
export RAG_MODELS
export RAG_CACHE="${RAG_CACHE:-$HOME/.cache/rag226-vllm}"
mkdir -p "$RAG_CACHE"
C="docker compose -f docker/compose.spark.yaml"
PY="uv run python -m"
SMALL=8103

up() {
  $C up -d "$1"
  until curl -sf -m 3 "localhost:$2/v1/models" >/dev/null; do sleep 10; done
}

down() {
  $C rm -sf "$1"
}

small() {
  local m=$1 parts=$2 arms=$3
  shift 3
  up "$m" $SMALL
  $PY experiments.run_baselines --model "$m" --port $SMALL --parts "$parts" "$@"
  $PY experiments.run_agents --reader "$m" --port $SMALL --arms "$arms" "$@"
  down "$m"
}

$PY data_prep.fetch_sources
$PY data_prep.ingest
$PY data_prep.split
$PY data_prep.validate_qa
$PY data_prep.scale_corpus

up qwen27 8101
$PY data_prep.teacher_qa
$PY hybrid_single_pass.tune_retriever

$PY experiments.run_agents --reader qwen27 --run latency_spark_qwen27 --arms V2,V3,D1,D4 --workers 1 --limit 30
$PY experiments.context_injection --model qwen27

$PY experiments.run_baselines --model qwen27 --parts c1
$PY experiments.run_agents --reader qwen27 --arms V2,V3,D1,D2,D3,D4,D5
$PY experiments.run_agents --reader qwen27 --scope s20 --arms V3,D3

up lfm3 8102
$PY experiments.context_injection --model lfm3 --port 8102
$PY experiments.run_baselines --model lfm3 --port 8102 --parts c1
$PY experiments.run_agents --reader lfm3 --port 8102
down lfm3

small qwen35-0p8b c1 V3,D1
small lfm25-1p2b c1,probes V3,D1
small qwen35-2b c1 V3,D1
small gemma4-e2b c1 V3,D1
small granite41-3b c1 V3,D1
small qwen35-4b c1,probes V2,V3,D1,D4
small inkling2-mini c1 V2,V3,D1,D4 --no-think-kw --max-tokens 1024

$PY hybrid_single_pass.raft.make_data
$PY hybrid_single_pass.raft.train --base LFM2.5-1.2B-Instruct --out LFM2.5-1.2B-RAFT-P100
up lfm25-raft-p100 $SMALL
$PY experiments.run_baselines --model lfm25-raft-p100 --port $SMALL --prompt raft
down lfm25-raft-p100

$PY grep_search.raftt.make_data
$PY grep_search.raftt.train --base Qwen3.5-4B --out Qwen3.5-4B-RAFTT
up qwen35-4b-raftt $SMALL
$PY experiments.run_agents --reader qwen35-4b-raftt --port $SMALL --arms V2,D1
down qwen35-4b-raftt

$PY experiments.judge $(ls results/traces | grep -v '^latency_')
down qwen27

$PY experiments.vector_stores
$PY experiments.fixed_costs

$PY analysis.judge_calibration
$PY analysis.paper_tables
$PY analysis.figure
