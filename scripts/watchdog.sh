#!/usr/bin/env bash
# Written by us (not part of the paper's code).
#
# WHAT THIS DOES: keeps the 3-run plan (campaign.sh) going on the server by itself, one model after the other, even if
# the job crashes overnight. It checks every 10 minutes:
#   - if a plan is running: does nothing
#   - if not, and a model still has pieces left: cleans up anything of ours left over (a model server without a
#     job), then starts the first such model (wait_and_run.sh: waits for free memory, starts the model, runs
#     campaign.sh for it, stops the model)
#   - if every model is done: deletes the .tmp folder and stops checking. Nothing of ours is left in the server's memory.
#     The results stay in out/<model>/ until they're copied to the Mac.
# It gives up after 40 starts (counted from the last `start`), so a real bug can't keep reloading the GPU forever.
# It's a loop started with setsid, so it keeps going after you log out. It does not survive a server restart: after
# one, start it again.
#
#   start (on the server, once):  bash scripts/watchdog.sh start
#   stop everything:         bash scripts/watchdog.sh stop
#   what it did:             tail out/watchdog.log
#
# The models, in order, with the share of the GPU memory each may take (MEM, see serve.sh). Gemma 4 12B is
# bigger (24 GB) than the Qwen3.5-9B (19 GB) and Llama 3.1 8B (16 GB), so it gets a little more.
MODELS="${MODELS:-google/gemma-4-12B-it:0.35 RedHatAI/Llama-3.1-8B-Instruct:0.30}"   # MODELS=... only for the Mac test
set -uo pipefail
cd "$(dirname "$0")/.."
source "$HOME/.local/bin/env" 2>/dev/null || true
export USER="${USER:-$(id -un)}"
LOG="out/watchdog.log"
MAX_LAUNCHES=40
mkdir -p out
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') · $*" >> "$LOG"; }
served() { echo "spark/$(basename "$1" | tr 'A-Z' 'a-z')"; }   # meta-llama/Llama-3.1-8B-Instruct -> spark/llama-3.1-8b-instruct

case "${1:-}" in
    start) if pgrep -u "$USER" -f "scripts/watchdog.sh loop" > /dev/null; then echo "already running"; exit 0; fi
           say "STARTED (checks every 10 minutes)"   # before the loop's first check, so the launch count starts at 0
           setsid nohup bash "$0" loop > /dev/null 2>&1 < /dev/null &
           sleep 2; tail -2 "$LOG"; exit 0 ;;
    stop)  pkill -u "$USER" -f "scripts/watchdog.sh loop"; pkill -u "$USER" -f 'wait_and_run|campaign|record.py|vllm serve'
           say "STOPPED by hand"; echo "stopped"; exit 0 ;;
    loop)  while bash "$0"; do sleep 600; done; exit 0 ;;   # one check every 10 minutes until a check says "done"
esac

# --- One check. Ends with 0 = keep checking, 1 = done (or gave up), stop checking. --------------------------
# 1. Running? Then nothing to do.
if pgrep -u "$USER" -f "scripts/wait_and_run.sh" > /dev/null; then exit 0; fi

# 2. The first model with pieces left.
for m in $MODELS; do
    HF="${m%%:*}" MEM="${m##*:}" MODEL="$(served "${m%%:*}")"
    status="$(MODEL="$MODEL" bash scripts/campaign.sh status | head -1)"
    [ "$status" = "left: 0" ] && continue

    n="$(awk '/STARTED/{n=0} /LAUNCH/{n++} END{print n+0}' "$LOG" 2>/dev/null)"   # launches since the last start
    if [ "${n:-0}" -ge "$MAX_LAUNCHES" ]; then say "GAVE UP after $n launches · look at the logs in out/*/logs"; exit 1; fi
    if pgrep -u "$USER" -f "vllm serve" > /dev/null; then
        say "a model server of ours is running without a job: stopping it"
        pkill -u "$USER" -f "vllm serve"; sleep 20
    fi
    L="out/${MODEL#spark/}/logs/$(date '+%Y-%m-%d_%H%M')"
    mkdir -p "$L"
    say "LAUNCH $((${n:-0} + 1)) · $HF · $status · logs in $L"
    # MODEL goes in through the environment (campaign.sh reads it), so the job's command stays exactly
    # "bash scripts/campaign.sh", which campaign.sh's "already running?" check looks for.
    MODEL="$MODEL" MEM="$MEM" LOGS="$L" SIM='bash scripts/campaign.sh' setsid nohup bash scripts/wait_and_run.sh "$HF" \
        > "$L/wait_and_run.log" 2>&1 < /dev/null &
    exit 0
done

# 3. Every model is done.
rm -rf .tmp
say "ALL DONE · every model has left: 0 · nothing of ours is running · copy out/<model>/ to the Mac"
exit 1
