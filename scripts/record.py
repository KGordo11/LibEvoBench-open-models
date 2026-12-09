"""Written by us (not part of the paper's code).

WHAT THIS DOES: runs the paper's run_eval.py exactly as it is, and while it runs, writes down every question it sends
to the model and every reply that comes back. The paper's code doesn't keep a copy of what it sends, so this is the
only record of it.

    uv run python scripts/record.py --lib numpy --model spark/qwen3.5-9b --tasks t1 --levels L2 \\
        --output-dir out/qwen3.5-9b/run1/numpy --num-workers 32

It takes the same settings as run_eval.py. It writes the paper's normal file (eval_raw_<task>_<model>_<lib>.parquet)
and one more file per task: eval_sent_received_<task>_<model>_<lib>.jsonl, one line per question, like this:
    {"task": "t2", "sample_id": "...", "api": "...", "version": "...",
     "request": {"model": ..., "messages": [...the 4 messages...], "max_tokens": 60, "temperature": 0.0, ...},
     "attempts": 1, "seconds": 0.21, "error": "", "received_raw": "broadcast_shapes"}

How it works, in short: it doesn't change the paper's code. It wraps two things the paper's code already calls:
  1. the functions that build a question (so we know which question is being sent), and
  2. the function that sends a request to the model (so we can copy the request and the reply).
"""
import json
import logging
import os
import sys
import threading
import time

import tyro
from openai.resources.chat.completions import Completions

# Load the paper's run_eval.py (from src/eval_benchmark/).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.eval_benchmark import run_eval as R  # noqa: E402  the paper's code
# The paper's code would print one log line for every request it sends; turn that off so the log stays readable.
logging.getLogger("httpx").setLevel(logging.WARNING)

# Many questions are sent at the same time, each by its own "worker". Each worker remembers which question
# it is on (here), the lock stops two workers writing to the file at the same moment, and files holds
# the open output file for each task.
here = threading.local()
lock = threading.Lock()
files: dict = {}


# --- 1. Remember which question is being sent ---------------------------------------------------------------
# The paper's code first builds a question, then sends it. When it builds one, we note the question's ID,
# function and version, so the request that follows can be labelled with them.
def _remember(fn, task):
    def wrap(row, *a, **k):
        here.q = {"task": task, "sample_id": row.get("sample_id"), "api": row.get("api", row.get("api_norm")),
                  "version": row.get("version", row.get("lib_version"))}
        here.attempt = 0
        return fn(row, *a, **k)
    return wrap


R._compose_t1 = _remember(R._compose_t1, "t1")
R._compose_t2_messages = _remember(R._compose_t2_messages, "t2")
R._compose_t3 = _remember(R._compose_t3, "t3")


# --- 2. Copy every request and reply ------------------------------------------------------------------------
# _send is the real "send to the model" function. Our create() calls it, then writes one line to the file:
# the request exactly as sent and the reply exactly as received.
# If a request fails, the paper's code tries again (up to 11 tries in total). Only the try that worked is
# written down; if all 11 fail, the last error is written down with an empty reply.
_send = Completions.create


def _save(kw, t0, error, reply):
    rec = {**here.q, "request": {k: v for k, v in kw.items()}, "attempts": here.attempt,
           "seconds": round(time.time() - t0, 3), "error": error, "received_raw": reply}
    with lock:
        files[here.q["task"]].write(json.dumps(rec) + "\n")


def create(self, *a, **kw):
    here.attempt += 1
    t0 = time.time()
    try:
        resp = _send(self, *a, **kw)
    except Exception as e:
        if here.attempt == R.MAX_RETRIES + 1:
            _save(kw, t0, repr(e), "")
        raise
    _save(kw, t0, "", resp.choices[0].message.content or "")
    return resp


Completions.create = create

# --- 3. Run the paper's code ---------------------------------------------------------------------------------
# Read the settings the same way run_eval.py does, open one output file per task, then run the paper's main().
if __name__ == "__main__":
    args = tyro.cli(R.Args)
    out_dir = args.output_dir or f"out/eval_benchmark/{args.lib}"
    os.makedirs(out_dir, exist_ok=True)
    tag = args.model.replace("/", "_")
    for t in args.tasks:
        files[t] = open(os.path.join(out_dir, f"eval_sent_received_{t}_{tag}_{args.lib}.jsonl"), "w")
    try:
        R.main(args)
    finally:
        for f in files.values():
            f.close()
