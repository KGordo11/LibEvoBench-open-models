"""Written by us (not part of the paper's code).

WHAT THIS DOES: proves that several runs gave the model exactly the same input, so the ONLY difference between them
is what the model sent back. It only prints; it writes no files. The last line says ALL INPUTS IDENTICAL or FAIL.

    uv run python scripts/check_inputs.py out/qwen3.5-9b/run1 out/qwen3.5-9b/run2 out/qwen3.5-9b/run3

It checks three things, for every library and every task file it finds (t1, t2, t3):
  1. SENT TO THE MODEL (eval_sent_received_*.jsonl, made by our record.py): for every question, the whole `request`
     (model name, max_tokens, temperature, timeout, and all 4 messages word for word) is byte-for-byte the same in
     every run. Also the same questions (same sample_ids) and the same bookkeeping fields (function, version, right
     answer). Only reply fields (received_raw, cleaned_line, shape..., attempts, seconds, error) may differ.
  2. THE QUESTION ROWS (eval_raw_*.parquet, made by the paper's run_eval.py): every column that isn't a reply
     (function, version, code, docstring, doc quality, ...) is identical in every run, row by row.
  3. THE MODEL SERVER (each run's logs/serve.log, or the plan's logs/<start>/serve.log): the same vLLM version and
     the same server settings (model, thinking off, memory share, max length) every time the server was started.
"""
import glob
import json
import os
import re
import sys

import pandas as pd

LIBS = ["torch", "numpy", "scipy"]
# Fields in the jsonl that come back from the model (or describe how long it took). Everything else is input.
REPLY_FIELDS = {"received_raw", "cleaned_line", "shape_raw", "shape", "attempts", "seconds", "error"}
# eval_raw columns made from the model's reply (e.g. t1_L2_raw, t1_L2_completion, t1_L2_shape). Everything else is input.
REPLY_COL = re.compile(r"_(raw|completion|shape|shape_raw|pred.*|answer.*|response.*)$")

problems = []


def fail(msg):
    problems.append(msg)
    print("   FAIL:", msg)


# --- 1. What was sent to the model ------------------------------------------------------------------------------
def load_jsonl(path):
    rows = {}
    for line in open(path):
        d = json.loads(line)
        rows[d["sample_id"]] = d
    return rows


def check_sent(runs, lib):
    names = sorted({os.path.basename(p) for r in runs for p in glob.glob(f"{r}/{lib}/eval_sent_received_*.jsonl")})
    for name in names:
        paths = [f"{r}/{lib}/{name}" for r in runs]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            fail(f"{name}: missing in {missing}")
            continue
        data = [load_jsonl(p) for p in paths]
        ids = set(data[0])
        if any(set(d) != ids for d in data[1:]):
            fail(f"{name}: the runs asked different questions")
            continue
        diff = 0
        for sid in ids:
            first = {k: v for k, v in data[0][sid].items() if k not in REPLY_FIELDS}
            for d in data[1:]:
                other = {k: v for k, v in d[sid].items() if k not in REPLY_FIELDS}
                if json.dumps(first, sort_keys=True) != json.dumps(other, sort_keys=True):
                    if diff == 0:
                        keys = [k for k in first if first.get(k) != other.get(k)]
                        print(f"   first difference: {sid}, fields {keys}")
                    diff += 1
        replies_differ = sum(len({d[sid].get("received_raw") for d in data}) > 1 for sid in ids)
        status = "identical" if diff == 0 else f"{diff} DIFFER"
        print(f"   sent    {name}: {len(ids):,} questions, requests {status}; replies differ on {replies_differ:,}")
        if diff:
            fail(f"{name}: {diff} requests differ")


# --- 2. The question rows ---------------------------------------------------------------------------------------
def check_rows(runs, lib):
    names = sorted({os.path.basename(p) for r in runs for p in glob.glob(f"{r}/{lib}/eval_raw_*.parquet")})
    for name in names:
        paths = [f"{r}/{lib}/{name}" for r in runs]
        if not all(os.path.exists(p) for p in paths):
            fail(f"{name}: missing in some runs")
            continue
        dfs = [pd.read_parquet(p).set_index("sample_id").sort_index() for p in paths]
        if any(not d.index.equals(dfs[0].index) or list(d.columns) != list(dfs[0].columns) for d in dfs[1:]):
            fail(f"{name}: different questions or columns")
            continue
        inputs = [c for c in dfs[0].columns if not REPLY_COL.search(c)]
        bad = [c for c in inputs if any(not d[c].equals(dfs[0][c]) for d in dfs[1:])]
        status = "identical" if not bad else f"DIFFER in {bad}"
        print(f"   rows    {name}: {len(dfs[0]):,} rows, {len(inputs)} input columns {status}")
        if bad:
            fail(f"{name}: input columns differ: {bad}")


# --- 3. The model server ----------------------------------------------------------------------------------------
def server_settings(path):
    text = open(path, errors="replace").read()
    version = re.search(r"version (\d+\.\d+\.\d+)", text)
    args = re.search(r"non-default args: (\{.*\})", text)
    return (version.group(1) if version else None), (args.group(1) if args else None)


def check_server(runs):
    # Each old run had its own logs/serve.log. The 3-run plan's runs share the plan's logs (<runs folder>/logs/<start>/),
    # one serve.log per start of the model server: check those instead.
    logs = [f"{r}/logs/serve.log" for r in runs if os.path.exists(f"{r}/logs/serve.log")]
    logs += sorted(glob.glob(f"{os.path.dirname(runs[0])}/logs/20*/serve.log"))
    settings = {os.path.dirname(p): server_settings(p) for p in logs}
    for r, (v, a) in settings.items():
        print(f"   {r}: vLLM {v}, {a}")
    if not settings or len(set(settings.values())) != 1 or None in next(iter(settings.values())):
        fail("server version/settings differ or are missing")


if __name__ == "__main__":
    runs = [r.rstrip("/") for r in sys.argv[1:]]
    if len(runs) < 2:
        sys.exit(__doc__)
    for lib in LIBS:
        print(f"== {lib}")
        check_sent(runs, lib)
        check_rows(runs, lib)
    print("== model server")
    check_server(runs)
    print()
    print("ALL INPUTS IDENTICAL: only the model's replies differ" if not problems else f"FAIL: {len(problems)} problem(s)")
