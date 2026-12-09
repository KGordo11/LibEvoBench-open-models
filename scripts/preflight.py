"""Written by us (not part of the paper's code).

WHAT THIS DOES: a quick check before a real run. It asks the model 5 real API-C questions, built and sent by the
paper's own code, and prints each answer next to the right answer. It stops the run if:
  - the server is serving a different model than expected, or
  - an answer contains <think> or Gemma's <|channel>thought (the model is "thinking out loud"; the paper ran with
    thinking off), or
  - an answer is empty.
Whether the 5 answers are right doesn't matter here; that's graded later.

    uv run python scripts/preflight.py spark/qwen3.5-9b
"""
import os
import sys

import httpx
import pandas as pd
from openai import OpenAI

# Load the paper's run_eval.py, so the 5 test questions are built and sent exactly like in the real run.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.eval_benchmark import run_eval as R  # noqa: E402  the paper's code


# --- The check -----------------------------------------------------------------------------------------------
# 1. Connect to the model server (address from OPENAI_BASE_URL; default localhost:8000).
# 2. Make sure it serves the model we asked for.
# 3. Take 5 torch questions, build each one at level L2, send it, and look at the answer.
def main(model: str) -> int:
    base = os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:8000/v1")
    os.environ.setdefault("OPENAI_API_KEY", "local")
    client = OpenAI(timeout=httpx.Timeout(R.REQUEST_TIMEOUT, connect=10.0), max_retries=0)

    served = [m.id for m in client.models.list().data]
    if model not in served:
        print(f"FAIL: server at {base} serves {served}, not {model}")
        return 1

    t1 = pd.read_parquet("out/benchmark_db/torch/benchmark_t1.parquet").sample(5, random_state=0)
    system = R._get_template("t1_system")
    fewshot = [{"role": "user", "content": R._get_template("t1_fewshot_user")},
               {"role": "assistant", "content": R._get_template("t1_fewshot_assistant")}]
    bad = 0
    for _, row in t1.iterrows():
        rd = row.to_dict()
        raw = R._call_completion(client, model, system, R._compose_t1(rd, "L2"), fewshot=fewshot)
        # Qwen marks thinking with <think>; Gemma 4 with <|channel>thought ... <channel|>
        thinking = any(m in raw for m in ("<think>", "</think>", "<|channel>", "<channel|>")) or raw.startswith("thought\n")
        bad += thinking or not raw
        flag = "THINKING ON" if thinking else ("EMPTY" if not raw else "ok")
        print(f"[{flag:11}] answer: {raw[:60]!r:64} right answer: {rd['target'][:50]!r}")
    print("PREFLIGHT OK: thinking is off and the model answers" if not bad else
          "PREFLIGHT FAILED: fix the server before running (see flags above)")
    return 1 if bad else 0


# --- Run from the command line -------------------------------------------------------------------------------
# Exit code 1 = the check failed, and campaign.sh stops before asking any real question.
if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "spark/qwen3.5-9b"))
