#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${RAG_MODELS:?set RAG_MODELS to the folder that holds the model directories (see DOCS.md)}"
export RAG_MODELS
export RAG_CACHE="${RAG_CACHE:-$HOME/.cache/rag226-vllm}"
mkdir -p "$RAG_CACHE" results/env
C="docker compose -f docker/compose.rtx6000.yaml"

{
  date -Is
  uname -srvmo
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv
  lscpu | grep -E '^(Architecture|CPU\(s\)|Model name|Thread|Core|Socket|L[123])'
  free -g
  docker --version
  uv --version
  rg --version | head -1
  docker images --digests vllm/vllm-openai
} > results/env/rtx6000.txt 2>&1

$C up -d qwen27
until curl -sf -m 3 localhost:8101/v1/models >/dev/null; do sleep 10; done
uv run python -m experiments.run_agents --reader qwen27 --run latency_rtx6000_qwen27 --arms V2,V3,D1,D4 --workers 1 --limit 30
$C rm -sf qwen27
