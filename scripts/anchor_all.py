"""Written by us (not part of the paper's code).

Runs the whole anchor experiment (scripts/anchor.py) for all 3 models on the GPU server, with nobody watching. You don't start this one
yourself: scripts/anchor.sh (on the Mac) does.

    python scripts/anchor_all.py run      # on the server: everything that isn't finished yet
    python scripts/anchor_all.py check    # anywhere: what is finished (exit code 0 = everything)

For each model: wait for free memory -> a small test on a few questions -> the full run -> check every file. A crash is retried (5 tries,
carrying on where it stopped), a wrong or missing file is made again, and a model that keeps failing is skipped so the next one still runs.
Only one copy can run at a time. What happened: out/anchor/STATUS.txt; the last line is ALL DONE or FINISHED WITH PROBLEMS.
"""
import argparse
import fcntl
import os
import subprocess
import sys
import time

import pandas as pd

from all_runs_right import LIBS, history
from anchor import FORMS, ITEMS, PIECE, no_split

MODELS = {"RedHatAI/Llama-3.1-8B-Instruct": 25, "Qwen/Qwen3.5-9B": 30, "google/gemma-4-12B-it": 38}     # model: free GB it needs
CUT = 0.25          # go inside the model where the version moves the score the right way by at least this much (= CUT in anchor_excel.py)
TRIES = 5


def bad_pieces(folder, cut, limit=0):
    """Every file the finished run should have, compared with what is there -> (number of files expected, [files missing or wrong])."""
    items = pd.read_parquet(ITEMS)
    control = items.change.str.startswith("control")
    if limit:       # the same small sample anchor.py takes
        items = items.sample(frac=1, random_state=42).groupby(["task", "library", control]).head(limit).sort_values("item")
    n, bad, scores = 0, [], {}
    versions = {lib: history(lib)[0] for lib in LIBS}

    def read(path):
        try:
            return pd.read_parquet(path)
        except Exception:       # missing or broken
            return None

    for (t, lib), d in items.groupby(["task", "library"]):
        for p0 in range(0, len(d), PIECE):
            path = f"{folder}/behaviour/{t}_{lib}_{p0 // PIECE:03d}.parquet"
            want = {(x.item, f, v) for x in d.iloc[p0:p0 + PIECE].itertuples() if not no_split(x) for f in FORMS[t] for v in versions[lib]}
            b, n = read(path), n + 1
            if b is None or len(b) != len(want) or set(zip(b["item"], b.form, b.version)) != want or b.score.isna().any():
                bad.append(path)
            else:
                scores.update(zip(zip(b["item"], b.form, b.version), b.score))
    for (t, lib), d in items[~items.change.str.startswith("control")].groupby(["task", "library"]):
        for p0 in range(0, len(d), PIECE):
            path, n = f"{folder}/inside/{t}_{lib}_{p0 // PIECE:03d}.parquet", n + 1
            pairs = [(x, f) for x in d.iloc[p0:p0 + PIECE].itertuples() if not no_split(x) for f in FORMS[t]]
            i = read(path)
            if i is None or any((x.item, f, v) not in scores for x, f in pairs for v in (x.v_ref, x.v_ctr)):
                bad.append(path)
                continue
            want = {(x.item, f) for x, f in pairs if scores[x.item, f, x.v_ref] - scores[x.item, f, x.v_ctr] >= cut}
            # anchor.py's own proof that patching works: the final position patched after the last layer gives back the reference score
            ref = i[(i.what == "baseline") & (i["where"] == "ref")].set_index(["item", "form"]).score
            last = i[(i.what == "patch") & (i["where"] == "final position")].sort_values("layer").groupby(["item", "form"]).score.last()
            if set(zip(i["item"], i.form)) != want or i.score.isna().any() or ((last - ref).abs() > 0.01 * ref.abs().clip(lower=1)).any():
                bad.append(path)
    return n, bad


def folder_of(out, model):
    return os.path.join(out, model.split("/")[-1].lower())


def check(args):
    todo = 0
    for m in args.models:
        n, bad = bad_pieces(folder_of(args.out, m), CUT, args.limit)
        todo += len(bad)
        print(f"{m}: {'finished and checked' if not bad else f'{n - len(bad)} of {n} files done'}")
    return 1 if todo else 0


def run(args):
    os.makedirs(args.out, exist_ok=True)
    lock = open(f"{args.out}/.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("already running, nothing started")
        return 0

    def say(text):
        line = f"{time.strftime('%m-%d %H:%M')}  {text}"
        print(line, flush=True)
        open(f"{args.out}/STATUS.txt", "a").write(line + "\n")

    def anchor(model, out, log, *extra):
        """One go of anchor.py. Whether it worked is judged by its files (bad_pieces), not by what it says."""
        os.makedirs(folder_of(out, model), exist_ok=True)
        with open(log, "w") as f:
            code = subprocess.run([sys.executable, "scripts/anchor.py", "run", "--model", model, "--out", out, *extra],
                                  stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        if code:
            lines = open(log, errors="replace").read().strip().splitlines() or [f"exit code {code}"]
            say(f"  {model}: stopped with an error: {lines[-1][:200]} ({log})")

    def wait_for_memory(gb):
        told = False
        while os.path.exists("/proc/meminfo"):
            free = next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 1e6
            if free >= gb:
                return
            if not told:
                say(f"  waiting for memory ({free:.0f} GB free, needs {gb})")
                told = True
            time.sleep(60)

    say("STARTED")
    while subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", r"python[0-9.]* scripts/anchor\.py run"], capture_output=True).returncode == 0:
        time.sleep(30)          # a run started by hand: let it finish first
    problems = []
    for m in args.models:
        folder = folder_of(args.out, m)
        if not bad_pieces(folder, CUT, args.limit)[1]:
            say(f"{m}: finished and checked")
            continue
        test_out, ok = f"{args.out}_test", False
        for k in range(TRIES):
            wait_for_memory(MODELS.get(m, 0))
            if bad_pieces(folder_of(test_out, m), -100, 1)[1]:
                say(f"{m}: small test")
                for path in bad_pieces(folder_of(test_out, m), -100, 1)[1]:
                    if os.path.exists(path):
                        os.remove(path)
                anchor(m, test_out, f"{folder_of(test_out, m)}.log", "--limit", "1", "--min-effect", "-100")
                if bad_pieces(folder_of(test_out, m), -100, 1)[1]:
                    say(f"  {m}: small test failed")
                    time.sleep(args.pause)
                    continue
                say(f"{m}: small test passed")
            for path in bad_pieces(folder, CUT, args.limit)[1]:         # wrong files are made again
                if os.path.exists(path):
                    os.remove(path)
            say(f"{m}: full run, try {k + 1}")
            anchor(m, args.out, f"{folder}.log", "--min-effect", str(CUT), "--limit", str(args.limit))
            n, bad = bad_pieces(folder, CUT, args.limit)
            if not bad:
                ok = True
                break
            say(f"  {m}: {n - len(bad)} of {n} files done")
            time.sleep(args.pause)
        say(f"{m}: {'finished and checked' if ok else 'NOT OK, going on with the next model'}")
        if not ok:
            problems.append(m)
    say("FINISHED WITH PROBLEMS: " + ", ".join(problems) if problems else "ALL DONE")
    return 1 if problems else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "check"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", default="out/anchor")
    ap.add_argument("--limit", type=int, default=0, help="only for trying this script out on a few questions")
    ap.add_argument("--pause", type=int, default=60, help="seconds between tries")
    a = ap.parse_args()
    sys.exit(run(a) if a.step == "run" else check(a))
