#!/usr/bin/env bash
# Written by us (not part of the paper's code).
#
# WHAT THIS DOES: the 3-run plan. Every run (run1, run2, run3) gets all three tasks, each library separately:
#   API-C L2 (t1), API-I (t2), SR (t3)  ×  torch, numpy, scipy  =  9 pieces per run, 27 pieces in all.
# A piece that's already done is skipped, so this can be stopped and started again at any time (server restarts,
# crashes, someone else's job): it picks up at the first piece that isn't done.
# The model server must already be running (wait_and_run.sh starts it; watchdog.sh starts wait_and_run.sh).
#
#   bash scripts/campaign.sh           # do every piece that isn't done
#   bash scripts/campaign.sh status    # only print which pieces are left (prints "left: 0" when everything is done)
#
# A piece is DONE when its eval_raw_<task>_*.parquet (the paper's file, written by run_eval.py at the very end of
# that piece) exists and opens. For each piece, in order:
#   1. the paper's run_eval.py asks the questions (through our record.py, which also saves every request + reply)
#   2. if the model server stops answering for 90 seconds, the piece is stopped and this script ends with an error
#      (the watchdog starts everything again later). A half-done piece is started over from its first question.
#   3. if any question failed (no reply after the paper's 11 tries), the piece's files are deleted and this script ends
#      with an error, so a piece is never kept with missing answers.
# After every run: the paper's score.py and analysis.py for each library, then the paper's seus.py for the run.
# The paper's settings: seed 42, temperature 0, thinking off; 32 questions at a time; API-C at level L2 only.
#
# Settings (written in front of the command; the defaults are the real plan):
#   ROOT     where the run folders are (default out/<model>, e.g. out/qwen3.5-9b)   RUNS  which runs (default "1 2 3")
#   LIBS     which libraries (default "torch numpy scipy")             TASKS which tasks (default "t1 t2 t3")
#   MODEL    the served model name (default spark/qwen3.5-9b; watchdog.sh sets it)   WORKERS questions at a time (default 32)
set -uo pipefail
cd "$(dirname "$0")/.."
# Temporary files (PyTorch/vLLM caches, connection files, tests) go in the project's .tmp folder, inside your own
# folder, never in the server's shared /tmp. watchdog.sh deletes .tmp when everything is done.
export TMPDIR="$(pwd)/.tmp"   # made below, after "status" (status must not leave a .tmp behind)
MODEL="${MODEL:-spark/qwen3.5-9b}"
ROOT="${ROOT:-out/${MODEL#spark/}}"   # spark/llama-3.1-8b-instruct -> out/llama-3.1-8b-instruct
RUNS="${RUNS:-1 2 3}"
LIBS="${LIBS:-torch numpy scipy}"
TASKS="${TASKS:-t1 t2 t3}"
WORKERS="${WORKERS:-32}"
TAG="${MODEL//\//_}"
PY=.venv/bin/python
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://localhost:8000/v1}" OPENAI_API_KEY="${OPENAI_API_KEY:-local}"
HEALTH_URL="${OPENAI_BASE_URL%/}/models"
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') · $*"; }

# --- Which pieces are left: one line "run task lib" each, in the order they'll be done --------------------------
left() {
    "$PY" - "$ROOT" "$TAG" "$RUNS" "$TASKS" "$LIBS" <<'EOF'
import os, sys
import pandas as pd
root, tag, runs, tasks, libs = sys.argv[1], sys.argv[2], *[a.split() for a in sys.argv[3:]]
for r in runs:
    for t in tasks:
        for lib in libs:
            f = f"{root}/run{r}/{lib}/eval_raw_{t}_{tag}_{lib}.parquet"
            try:
                pd.read_parquet(f, columns=["sample_id"])
            except Exception:
                print(r, t, lib)
EOF
}

if [ "${1:-}" = "status" ]; then
    todo="$(left)"
    echo "left: $(printf '%s' "$todo" | grep -c .)"
    printf '%s\n' "$todo" | grep . | sed 's/^/   run/'
    exit 0
fi

mkdir -p "$TMPDIR"

# Never two copies at once (they would write the same files).
if pgrep -f "scripts/campaign\.sh$" | grep -vx "$$" > /dev/null; then
    say "STOPPED: campaign.sh is already running (pid $(pgrep -f 'scripts/campaign\.sh$' | grep -vx "$$" | head -1))"; exit 1
fi

# --- One piece ------------------------------------------------------------------------------------------------
piece() {
    local r="$1" t="$2" lib="$3" out="$ROOT/run$1/$3" pid bad=0
    mkdir -p "$out"
    say "START run$r $t $lib"
    "$PY" scripts/record.py --lib "$lib" --model "$MODEL" --tasks "$t" --levels L2 \
        --num-workers "$WORKERS" --output-dir "$out" &
    pid=$!
    # Every 30 s: is the model server still answering? 3 misses in a row (90 s) = it's gone; stop the piece.
    while kill -0 "$pid" 2>/dev/null; do
        sleep 30
        if curl -sf -m 10 "$HEALTH_URL" > /dev/null; then bad=0; else bad=$((bad + 1)); fi
        if [ "$bad" -ge 3 ]; then
            say "the model server stopped answering: stopping run$r $t $lib (it starts over next time)"
            kill "$pid"; wait "$pid"; rm -f "$out/eval_raw_${t}_${TAG}_${lib}.parquet"; return 1
        fi
    done
    if ! wait "$pid"; then say "FAILED run$r $t $lib (record.py ended with an error)"; return 1; fi
    local rec="$out/eval_sent_received_${t}_${TAG}_${lib}.jsonl"
    local n errors
    n="$(grep -c . "$rec")"
    errors="$(grep -c '"error": "[^"]' "$rec")"
    if [ "$errors" -gt 0 ]; then
        say "FAILED run$r $t $lib: $errors of $n questions got no reply; deleting the piece so it's done again"
        rm -f "$out/eval_raw_${t}_${TAG}_${lib}.parquet" "$rec"; return 1
    fi
    say "DONE  run$r $t $lib · $n questions · 0 failed"
}

# --- Grade one run: the paper's score.py + analysis.py per library, then seus.py -------------------------------
# (score.py grades every task file in the folder; doing it again gives the same grades, so this is safe to repeat)
grade() {
    local r="$1" lib
    for lib in $LIBS; do
        "$PY" -m src.eval_benchmark.score --lib "$lib" --model "$MODEL" --eval-dir "$ROOT/run$r/$lib" || return 1
        "$PY" -m src.eval_benchmark.analysis --lib "$lib" --model "$MODEL" --eval-dir "$ROOT/run$r/$lib" > /dev/null || return 1
    done
    "$PY" -m src.eval_benchmark.seus --eval-dir "$ROOT/run$r" > /dev/null || return 1
    say "GRADED run$r (score.py, analysis.py, seus.py)"
}

say "PLAN · runs: $RUNS · tasks: $TASKS · libraries: $LIBS · $(left | grep -c .) pieces left"
"$PY" scripts/preflight.py "$MODEL" || { say "STOPPED: preflight failed"; exit 1; }
# A run needs grading when a grade file is missing or older than its answers, or seus.py's file is older than a grade.
needs_grading() {
    local r="$1" lib t raw scored seus="$ROOT/run$1/seus_model_scores.csv"
    for lib in $LIBS; do for t in $TASKS; do
        raw="$ROOT/run$r/$lib/eval_raw_${t}_${TAG}_${lib}.parquet"
        scored="$ROOT/run$r/$lib/eval_scored_${t}_${TAG}_${lib}.parquet"
        [ -f "$raw" ] || continue
        if [ "$raw" -nt "$scored" ] || [ "$scored" -nt "$seus" ]; then return 0; fi
    done; done
    return 1
}

for r in $RUNS; do
    todo="$(left | awk -v r="$r" '$1 == r')"
    if [ -n "$todo" ]; then
        while read -r rr t lib; do
            piece "$rr" "$t" "$lib" || exit 1
        done <<< "$todo"
    fi
    if needs_grading "$r"; then grade "$r" || { say "FAILED grading run$r"; exit 1; }; fi
done
if [ -n "$(left)" ]; then say "pieces still left (see: bash scripts/campaign.sh status)"; exit 1; fi
say "ALL RUNS DONE · runs: $RUNS"
