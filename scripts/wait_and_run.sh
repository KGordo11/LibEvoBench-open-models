#!/usr/bin/env bash
# Written by us (not part of the paper's code).
#
# WHAT THIS DOES: the GPU server is shared with other people, so the model can only start when there's enough free memory.
# This script, in order:
#   1. waits until the server has enough free memory (checked once a minute; it must be free twice in a row)
#   2. starts the model server (serve.sh) and waits until it answers (about 5 minutes)
#   3. runs the job you give it (usually campaign.sh), writing its output to run.log
#   4. stops the model server at the end, whatever happened, so the memory is free again
# If the server crashes while starting (usually because someone else's job grew), it waits and tries again, up to 5 times.
#
#   L=out/qwen3.5-9b/logs/by_hand; mkdir -p $L
#   MODEL=spark/qwen3.5-9b LOGS=$L SIM='bash scripts/campaign.sh' \
#     setsid nohup bash scripts/wait_and_run.sh Qwen/Qwen3.5-9B > $L/wait_and_run.log 2>&1 < /dev/null &
# (watchdog.sh runs exactly this for every model, by itself.)
#
# ("setsid nohup ... &" keeps it running after you log out of the server.)
# Settings, written in front of the command:
#   SIM   the job to run once the model is up (required). Several jobs: join them with &&
#   LOGS  the folder for serve.log and run.log (required; put it inside the run's folder)
#   MEM   share of the GPU memory the model may take (default 0.30, what the 9B used)
#   NEED  GB that must be free before starting (default: MEM x 121 GB + 10 GB spare)
#   TRIES how many times to try starting the server (default 5)
set -uo pipefail

# --- Settings --------------------------------------------------------------------------------------------------
# From the model's name (Qwen/Qwen3.5-9B) make the name the scripts use (spark/qwen3.5-9b), and work out how much
# memory must be free (0.30 x 121 GB + 10 GB = 47 GB). say() prints a line with the time in front.
HF="${1:?usage: bash scripts/wait_and_run.sh <HuggingFace model id, e.g. Qwen/Qwen3.5-9B>}"
SHORT="$(basename "$HF" | tr 'A-Z' 'a-z')"
MODEL="spark/$SHORT"
MEM="${MEM:-0.30}"
NEED="${NEED:-$(awk -v m="$MEM" 'BEGIN{printf "%d", m*121+10+0.999}')}"
TRIES="${TRIES:-5}"
SIM="${SIM:?set SIM, e.g. SIM='bash scripts/campaign.sh'}"
LOGS="${LOGS:?set LOGS, e.g. LOGS=out/qwen3.5-9b/logs/by_hand}"
SERVE_CMD="${SERVE_CMD:-bash scripts/serve.sh $HF}"          # changed only for the Mac test (fake model)
READY_URL="${READY_URL:-http://127.0.0.1:8000/v1/models}"   # changed only for the Mac test (fake model)
cd "$(dirname "$0")/.."
mkdir -p "$LOGS"
SERVE_LOG="$LOGS/serve.log"
RUN_LOG="$LOGS/run.log"
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') · $*"; }
free_gb() { free -g | awk '/Mem:/{print $7}'; }

# --- Always stop the server at the end -------------------------------------------------------------------------
# "trap ... EXIT" runs stop_server whenever this script ends: finished, failed, or stopped by hand.
SERVER_PID=""
stop_server() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        say "stopping the model server (pid $SERVER_PID) so the GPU is free for others"
        pkill -P "$SERVER_PID" 2>/dev/null; kill "$SERVER_PID" 2>/dev/null
        pkill -u "$USER" -f "vllm serve" 2>/dev/null
    fi
}
trap stop_server EXIT

# If a model server is already running, stop here: it could be a different model.
say "START · model $HF (served as $MODEL) · MEM $MEM · waits for $NEED GB free · job: $SIM"
if curl -s "$READY_URL" > /dev/null; then
    say "STOPPED: a model server is already answering at $READY_URL: $(curl -s "$READY_URL" | head -c 150)"
    say "Stop it first (pkill -u \$USER -f \"vllm serve\"), then start this again. Not using it: it may be a different model."
    exit 1
fi
say "logs: this file (the waiting), $SERVE_LOG (the server), $RUN_LOG (the job)"

for try in $(seq 1 "$TRIES"); do
    # --- 1. Wait for room: NEED GB free on two checks in a row, a minute apart ---------------------------------
    ok=0
    while [ "$ok" -lt 2 ]; do
        a="$(free_gb)"
        if [ "$a" -ge "$NEED" ]; then ok=$((ok + 1)); else ok=0; fi
        say "attempt $try/$TRIES · waiting for room · available ${a} GB (need $NEED) · ok checks in a row: $ok/2"
        [ "$ok" -lt 2 ] && sleep 60
    done
    say "room now · starting the model server ($SERVE_CMD)"

    # --- 2. Start the server, then check every 10 seconds: is it answering yet, or did it crash? ----------------
    MEM="$MEM" $SERVE_CMD > "$SERVE_LOG" 2>&1 < /dev/null &
    SERVER_PID=$!
    t0=$(date +%s)
    until curl -s "$READY_URL" > /dev/null || ! kill -0 "$SERVER_PID" 2>/dev/null; do sleep 10; done
    if curl -s "$READY_URL" > /dev/null; then
        say "server ready after $(( $(date +%s) - t0 )) s: $(curl -s "$READY_URL" | head -c 200)"
        break
    fi
    # It crashed: print why (from serve.log), wait 2 minutes, then go back to waiting for room.
    say "server died during startup. Reason from $SERVE_LOG:"
    grep -E "KV cache memory|ValueError|Error:" "$SERVE_LOG" | tail -3 | sed 's/^/      /'
    SERVER_PID=""
    if [ "$try" -eq "$TRIES" ]; then say "gave up after $TRIES tries"; exit 1; fi
    say "waiting 2 minutes, then back to waiting for room"
    sleep 120
done

# --- 3. Run the job; everything it prints goes to run.log. The server is stopped afterwards (see trap above). --
say "running: $SIM (log: $RUN_LOG; watch it with tail -f $RUN_LOG)"
if bash -c "$SIM" > "$RUN_LOG" 2>&1; then
    say "SIM FINISHED · log: $RUN_LOG"
else
    say "SIM FAILED · see the end of $RUN_LOG:"; tail -15 "$RUN_LOG" | sed 's/^/      /'
    exit 1
fi
