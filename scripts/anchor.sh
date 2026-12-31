#!/bin/bash
# Written by us (not part of the paper's code).
#
# THE ONE COMMAND for the anchor experiment. On the Mac:
#
#     ~/research/LibEvoBench/scripts/anchor.sh
#
# It sends the scripts to the GPU server, starts everything that isn't finished there (scripts/anchor_all.py: all 3 models, tested, checked,
# retried), then looks every 15 minutes, copies the results back and rebuilds anchor_experiment.xlsx. When it's all done it checks the copy,
# opens the Excel and shows a notification. Safe to close, and safe to run again at any time: the server carries on without it, a second copy
# is never started, and finished work is never redone.
cd "$(dirname "$0")/.." || exit 1
HOST=${ANCHOR_HOST:-honda}
FAR=${ANCHOR_DIR:-LibEvoBench}
EVERY=${ANCHOR_EVERY:-900}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"      # while waiting: never stop to ask for a password

echo "Connecting to $HOST (type your password if it asks)..."
ssh -o ConnectTimeout=20 "$HOST" "mkdir -p $FAR/.tmp $FAR/out/anchor" || { echo "Can't reach $HOST. Is the UK VPN on? Then run this again."; exit 1; }
rsync -aR scripts/anchor.py scripts/anchor_all.py scripts/all_runs_right.py out/anchor/items.parquet "$HOST:$FAR/" || { echo "Couldn't copy the scripts. Run this again."; exit 1; }
ssh "$HOST" "cd $FAR && (TMPDIR=\$PWD/.tmp setsid nohup .venv/bin/python scripts/anchor_all.py run >> out/anchor/all.log 2>&1 < /dev/null &); sleep 15; tail -n 2 out/anchor/all.log"
echo
echo "It's running on $HOST by itself. You can leave this window open (it brings the results back when they're ready),"
echo "or close it and run the same command again later."

while true; do
    sleep "${FIRST:-20}"; FIRST=$EVERY
    if last=$($SSH "$HOST" "tail -n 1 $FAR/out/anchor/STATUS.txt; pgrep -u \$USER -f 'python[0-9.]* scripts/anchor_all\.py run' > /dev/null || echo STOPPED" 2>/dev/null); then
        rsync -a -e "$SSH" --exclude .lock --exclude '*.tmp' "$HOST:$FAR/out/anchor/" out/anchor/ 2>/dev/null || { echo "$(date '+%m-%d %H:%M')  copying didn't work, trying again later"; continue; }
        echo "$(date '+%m-%d %H:%M')  ${last%%$'\n'*}"
        .venv/bin/python scripts/anchor_all.py check | sed 's/^/             /'
        case "$last" in
            *"ALL DONE"*|*"FINISHED WITH PROBLEMS"*|*STOPPED*) break ;;
        esac
    else
        echo "$(date '+%m-%d %H:%M')  can't reach $HOST right now, trying again later (the run there carries on)"
    fi
done

mkdir -p .tmp
if uv run --with openpyxl python scripts/anchor_excel.py > .tmp/anchor_excel.log 2>&1; then tail -1 .tmp/anchor_excel.log
else echo "THE EXCEL WAS NOT MADE:"; tail -5 .tmp/anchor_excel.log; fi
if .venv/bin/python scripts/anchor_all.py check > /dev/null; then
    msg="Anchor experiment: all 3 models finished and checked"
else
    msg="Anchor experiment stopped before the end. What happened: out/anchor/STATUS.txt. Run anchor.sh again to carry on"
fi
echo; echo "$msg"
osascript -e "display notification \"$msg\" with title \"LibEvoBench\" sound name \"Glass\"" 2>/dev/null
[ -t 1 ] && open anchor_experiment.xlsx
