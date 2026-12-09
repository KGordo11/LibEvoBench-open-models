"""Written by us (not part of the paper's code).

WHAT THIS DOES: prints questions in a form you can read: everything that was sent to the model (in full), the reply
exactly as it came back, the right answer, and the paper's grade. It only prints to the screen; it writes no files.
It reads two files that already exist in the run folder:
  eval_sent_received_<task>_<model>_<lib>.jsonl   what was sent and received (one line per question)
  eval_scored_<task>_<model>_<lib>.parquet        the paper's grades (made by their score.py)

    uv run python scripts/show_questions.py run2 numpy                  # questions 1-3 of run2, numpy, API-C
    uv run python scripts/show_questions.py run2 numpy t1 3123          # question 3123 (= line 3123 of the .jsonl file)
    uv run python scripts/show_questions.py run2 numpy t1 100 10        # 10 questions, starting at question 100
    uv run python scripts/show_questions.py run2 numpy t1 1 50 | less   # scroll through 50 with the arrow keys (q = quit)
    MODEL=gemma-4-12b-it uv run python scripts/show_questions.py run2 numpy t1 3123   # another model (its out/ folder name)

Task: t1 = API-C, t2 = API-I, t3 = SR (t2 and t3 work once they have been run). run1 has no record of what was sent.
"""
import json
import os
import sys
import textwrap

import pandas as pd

MODEL_DIR = os.environ.get("MODEL", "qwen3.5-9b")   # another model: MODEL=gemma-4-12b-it in front of the command
MODEL_TAG = f"spark_{MODEL_DIR}"
ROLE = {0: "system · the rules (the same for every question)",
        1: "user · practice question (the same for every question)",
        2: "assistant · practice answer (the same for every question)",
        3: "user · THE REAL QUESTION"}
GRADE = {"correct": "Correct", "wrong_api_valid": "Invalid", "anachronistic": "Anachronistic",
         "phantom": "Unknown", "no_api": "no function name in the answer"}
LINE = "=" * 100


def indent(text: str) -> str:
    return textwrap.indent(text, "    │ ", lambda _: True)


# --- The right answer, the cleaned reply and the grade, from the paper's graded file -----------------------------
def graded(task: str, row) -> list:
    if task == "t1":
        right = "RIGHT" if row["t1_L2_api_em"] else "WRONG"
        return [("After the paper's clean-up", row["t1_L2_completion"]),
                ("Right answer (not sent)", row["target"]),
                ("Right function (not sent)", f"{row['api_norm']}   ({row['api_type']})"),
                ("Grade (paper's score.py)", f"{right} · {GRADE.get(row['t1_L2_api_taxonomy'], row['t1_L2_api_taxonomy'])}")]
    if task == "t2":
        right = "RIGHT" if row["t2_api_em"] else "WRONG"
        return [("Name taken from the reply", row["t2_pred_api"]),
                ("Right answer (not sent)", f"{row['api']}   ({row['api_type']})"),
                ("Grade (paper's score.py)", f"{right} · {GRADE.get(row['t2_api_taxonomy'], row['t2_api_taxonomy'])}")]
    return [("Right signature (not sent)", f"{row['gt_signature']}   ({row['api_type']})"),
            ("Score (paper's score.py)", f"parameter F1 = {row['t3_param_f1']}  (1 = all input names right, 0 = none)")]


def main(run: str, lib: str, task: str = "t1", start: int = 1, count: int = 3) -> None:
    folder = os.path.join("out", MODEL_DIR, run, lib)
    record = os.path.join(folder, f"eval_sent_received_{task}_{MODEL_TAG}_{lib}.jsonl")
    if not os.path.exists(record):
        sys.exit(f"No record of what was sent: {record} doesn't exist (run1 has none; t2/t3 exist only after they run).")
    scored = pd.read_parquet(os.path.join(folder, f"eval_scored_{task}_{MODEL_TAG}_{lib}.parquet")).set_index("sample_id")
    lines = open(record).read().splitlines()

    for n in range(start, min(start + count, len(lines) + 1)):
        d = json.loads(lines[n - 1])
        req = d["request"]
        row = scored.loc[d["sample_id"]]
        version = d.get("version", d.get("lib_version"))
        print(LINE)
        print(f"Question {n:,} of {len(lines):,} · {run} · {lib} {version} · sample_id {d['sample_id']}")
        print(LINE)
        print(f"SENT · settings: model {req['model']} · temperature {req['temperature']} · "
              f"longest reply allowed {req['max_tokens']} tokens · timeout {req['timeout']} s")
        for i, m in enumerate(req["messages"]):
            print(f"\nSENT · message {i + 1} of 4 · {ROLE.get(i, m['role'])}")
            print(indent(m["content"]))
        print(f"\nRECEIVED · exactly as it came back ({d['attempts']} {'try' if d['attempts'] == 1 else 'tries'}, "
              f"{d['seconds']} s{', error: ' + d['error'] if d['error'] else ''}):")
        print(indent(d["received_raw"] if d["received_raw"] else "(empty)"))
        print()
        for label, value in graded(task, row):
            print(f"{label + ':':28} {value}")
        print()


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    main(a[0], a[1], a[2] if len(a) > 2 else "t1", int(a[3]) if len(a) > 3 else 1, int(a[4]) if len(a) > 4 else 3)
