#!/usr/bin/env bash
# Written by us (not part of the paper's code).
#
# WHAT THIS DOES: starts the model on the GPU server, so the paper's code can send it questions. It uses vLLM (a program
# that runs a model and answers questions over the network, the same way the OpenAI API does).
# It's set up like the paper's runs: "thinking" turned off, text only. It keeps running until it is stopped.
# Usually wait_and_run.sh starts and stops it for you.
#
#   bash scripts/serve.sh Qwen/Qwen3.5-9B          # answers as "spark/qwen3.5-9b" on http://127.0.0.1:8000/v1
#   MEM=0.20 bash scripts/serve.sh Qwen/Qwen3.5-4B   # MEM = share of the GPU memory it may use
#
# vLLM runs from the project's own Python (installed with `uv sync`), so no Docker is needed.
set -euo pipefail

# --- Settings: the model, the short name the other scripts use, and how much memory it may take ----------------
HF_MODEL="${1:?usage: bash scripts/serve.sh <HuggingFace model id>}"
NAME="spark/$(basename "$HF_MODEL" | tr 'A-Z' 'a-z')"
MEM="${MEM:-0.35}"   # share of the GPU memory vLLM may take (we ran on a shared 128 GB DGX Spark: leave room for others)

# --- Start the model server ---------------------------------------------------------------------------------------
# --host 127.0.0.1          only reachable from the server itself
# --max-model-len 8192      the longest question + reply it handles
# --language-model-only     text only (Qwen3.5 can also read images; not needed)
# enable_thinking false     Qwen3.5 "thinks out loud" first by default; the paper ran with that off, and their code
#                           only turns it off for Claude models, so we turn it off here
cd "$(dirname "$0")/.."
# Temporary files (PyTorch/vLLM caches, connection files, tests) go in the project's .tmp folder, inside your own
# folder, never in the server's shared /tmp. watchdog.sh deletes .tmp when everything is done.
export TMPDIR="$(pwd)/.tmp"
mkdir -p "$TMPDIR"

echo "Serving $HF_MODEL as $NAME on http://localhost:8000/v1"
uv run vllm serve "$HF_MODEL" \
  --served-model-name "$NAME" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization "$MEM" \
  --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking": false}'
