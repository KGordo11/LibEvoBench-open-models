# LibEvoBench with small open models

By **Kaleb Gordon** ([@KGordo11](https://github.com/KGordo11)).

Do small open code models know **which version** of a Python library they are writing for? We ran the benchmark from
the NeurIPS 2026 paper **LibEvoBench** ("Probing Temporal Knowledge Stratification in Code Generation Models",
Cipollone, Titov, Izadi, Bogomolov, van Deursen; TU Delft + JetBrains Research) on three small open models, **three
times each**, using the paper's own code unchanged.

This folder is the paper's code ([JetBrains-Research/LibEvoBench](https://github.com/JetBrains-Research/LibEvoBench)),
cut down to the parts we run, plus small scripts we wrote to run it on a GPU server and to look at the results. Every
code file explains itself in plain words. In the paper's files, our explanations are the lines starting with `# >>`;
nothing else in them was changed (see [NOTICE](NOTICE) for the check).

## The test

Three libraries (torch 1.12-2.7, numpy 1.21-2.3, scipy 1.7-1.16: 29 versions released Jun 2021 - Jun 2025) and three
of the paper's tasks. Every question says which library version it is about (e.g. numpy 1.21): functions change
between versions, and models often answer with another version's function.

| Task | Paper's name | What the model gets | What it must answer | Questions |
|---|---|---|---|---|
| t1 | API-C (API Calling), level L2 | real code with a blank, a short description of the missing function (name hidden), the version | the code that fills the blank | 22,476 |
| t2 | API-I (API Identification) | a description of a function (name hidden), the module, the version | the function's name | 39,665 |
| t3 | SR (Signature Recall) | a function's name and the version | the function's signature (its inputs) | 55,094 |

The questions are exactly the paper's (their code picks them with seed 42), sent word for word as their code builds
them, with the paper's settings: temperature 0, "thinking" off, the same prompts and few-shot examples.

## The models

| Model | Made by | Size | Knowledge cutoff | Downloaded from (Hugging Face) |
|---|---|---|---|---|
| Qwen3.5-9B | Alibaba | 9B | not stated (released Feb 2026) | `Qwen/Qwen3.5-9B` |
| Gemma 4 12B | Google | 12B | Jan 2025 | `google/gemma-4-12B-it` |
| Llama 3.1 8B Instruct | Meta | 8B | Dec 2023 (15 of the 29 versions came out later) | `RedHatAI/Llama-3.1-8B-Instruct`, a byte-identical copy of `meta-llama/Llama-3.1-8B-Instruct` that doesn't need Meta's approval |

Served with vLLM 0.33.0 on one NVIDIA DGX Spark (128 GB). One model's 3 runs take about 10-12 hours.

## Results

**EM (exact match)** = % of questions answered right: API-C and API-I = the right function name; SR = every input
name right and none extra (the paper's SR score, the average parameter F1, is in the Excel file). Average of the 3
runs; torch / numpy / scipy in brackets.

| | API-C L2 | API-I | SR |
|---|---|---|---|
| Qwen3.5-9B | 39.6 (36.4 / 41.1 / 46.8) | 36.6 (36.4 / 42.5 / 32.7) | 21.4 (26.4 / 20.8 / 14.6) |
| Gemma 4 12B | 41.4 (39.0 / 39.4 / 54.1) | 42.2 (42.8 / 46.4 / 38.4) | 20.9 (25.4 / 19.7 / 15.3) |
| Llama 3.1 8B | 33.7 (30.3 / 36.6 / 38.4) | 30.9 (30.9 / 35.4 / 27.7) | 15.6 (22.0 / 12.0 / 8.8) |

**Consistency:** the 3 runs of a model got byte-for-byte the same input (`scripts/check_inputs.py`), yet temperature 0
on vLLM is not fully deterministic. Questions right in only 1 or 2 of the 3 runs: Qwen 1.0% (API-C) / 0.7% (API-I) /
1.0% (SR); Gemma 0.1% / 0.03% / 0.6%; Llama 0.05% / 0.3% / 1.0%. EM moves by at most 0.3 points between runs.

**`right_answers_all_3_models.xlsx`** has the 13,794 questions all 3 models got right in all 3 runs: the exact text sent,
the right answer, every reply, and what changed in every past and future version. It also has tabs for each model
(everything that model got right in all 3 runs). Everything is broken down per library, per run and run vs run in **`runs_1-3_comparison.xlsx`**, and the questions a
model got right in all 3 runs, with each function's version history, are in `out/<model>/all_3_runs_right/`
(section 4.7).

**Full results** (every request exactly as sent, every reply exactly as received, every grade; ~1.5 GB): on Hugging
Face, link to be added. Put them in `out/<model>/run1..run3/` to use the scripts below on them.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and, to run a model, a Linux machine with an NVIDIA GPU.
```
uv sync --managed-python --python 3.12            # Python + the paper's packages + vLLM 0.33.0 (Linux)
uv run python scripts/download_data.py            # the paper's questions and answer keys -> out/benchmark_db/
```
Look at results (any computer):
```
uv run --with openpyxl python scripts/compare_runs.py                       # rebuild runs_1-3_comparison.xlsx
uv run python scripts/all_runs_right.py out/gemma-4-12b-it spark/gemma-4-12b-it   # right-in-all-3-runs files
MODEL=gemma-4-12b-it uv run python scripts/show_questions.py run2 numpy t1 3123   # one question, in full
```
Run a model yourself (GPU server): section 6.

---

## 1. What happens in a run

`scripts/campaign.sh` does this for one model, 3 times (run1, run2, run3), with the model already running:

1. **Check** (`scripts/preflight.py`): 5 test questions. Is the model up? Is "thinking" off (the paper ran with it off)?
2. For each task (API-C L2, API-I, SR) and each library (torch, then numpy, then scipy):
   1. **Ask** (the paper's `src/eval_benchmark/run_eval.py`, run through `scripts/record.py`):
      picks the questions (always the same ones: seed 42), fills each into a template from `prompts/`, sends it to
      the model, tidies the reply, and saves `eval_raw_*.parquet`. `record.py` also saves every request exactly as
      sent and every reply exactly as received, in `eval_sent_received_*.jsonl` (the paper's code doesn't keep those).
   2. **Grade** (the paper's `src/eval_benchmark/score.py`): compares every answer with the right one using the
      answer-key tables in `out/benchmark_db/`, and saves `eval_scored_*.parquet` (the same rows plus grade columns).
   3. **Report** (the paper's `src/eval_benchmark/analysis.py`): counts up the grades and saves `report_*.json`.
3. **Summary scores** (the paper's `src/eval_benchmark/seus.py`): stable vs evolving scores per task, saved as `seus_*.csv`.
It skips what's already done, so after a crash it carries on where it stopped.

`scripts/wait_and_run.sh` wraps that on the server: it waits for free memory, starts the model (`scripts/serve.sh`),
runs `campaign.sh`, and stops the model at the end. `scripts/watchdog.sh` does that for every model in turn, by itself.

---

## 2. Where everything is

Items marked (not on GitHub) are too big or private; see Results and section 6.
```
README.md                  this file
LICENSE, NOTICE            the paper's Apache 2.0 license, and what we changed in their files
CITATION.cff               how to cite the paper and this project
pyproject.toml, uv.lock    the Python packages (the paper's file; uv.lock pins the exact versions we used)
runs_1-3_comparison.xlsx   Excel file. Tabs: Correct answers (only questions right in all 3 runs: how many, constant / sig_changed /
                           version_specific, unique answers, SR with and without inputs), Unique answers (the same counted as different
                           answers: by kind, library, version, at how many versions each was right, which model got which), EM overall, API-C L2 / API-I / SR (the
                           models compared, each model's runs, run vs run), Stable vs evolving, By version, Types of answers, SEUS.
                           Every term explained on the first tab
                           (made by scripts/compare_runs.py; a model shows up once its results are in out/)
right_answers_all_3_models.xlsx   Excel file: how the libraries changed (tabs Version changes, Changes vs right answers) and the questions
                           right in all 3 runs, for all 3 models and for each model. Tab "One question": type a
                           number, see that question as one page. Tabs torch / numpy / scipy: right for all 3 models,
                           one question per row. Tabs Qwen torch ... Llama scipy: right for that model, with its replies.
                           Every column and color explained on its Read me tab (made by scripts/right_answers.py)
anchor_experiment.xlsx     Excel file: the anchor experiment (section 7): what gets asked, does the version move the answer, and what
                           happens inside the model, layer by layer (made by scripts/anchor_excel.py)
src/eval_benchmark/        THE PAPER'S CODE (unchanged; plain-word comments added)
  run_eval.py                picks the questions, builds them, asks the model, saves the answers
  score.py                   grades every answer
  analysis.py                report per library
  seus.py                    the paper's summary scores
prompts/                   THE PAPER'S QUESTION TEMPLATES (the text around every question)
  t1_system.txt              t1 rules           t1_fewshot_user.txt + t1_fewshot_assistant.txt  t1 practice question + answer
  t1_L2.txt                  t1 question (level L2)
  t2_system.txt              t2 rules           t2_fewshot_user.txt + t2_fewshot_assistant.txt  t2 practice question + answer
  t2_user.txt                t2 question
  t3_system.txt              t3 rules           t3_fewshot_user.txt + t3_fewshot_assistant.txt  t3 practice question + answer
  t3.txt                     t3 question
scripts/
  download_data.py           the paper's: downloaded out/benchmark_db/ from Hugging Face (ran once)
  plot_model_families.py     the paper's: only kept because seus.py reads its list of model names
  serve.sh                   ours: starts the model on the server
  wait_and_run.sh            ours: waits for memory, starts the model, runs the job, stops the model
  campaign.sh                ours: the 3-run plan (every run × API-C L2, API-I, SR × 3 libraries); skips what's done, so it can restart
  watchdog.sh                ours: checks every 10 min: starts the plan for the next model that isn't done (Gemma, then Llama)
  record.py                  ours: runs run_eval.py and saves every request and reply
  preflight.py               ours: the 5-question check
  check_inputs.py            ours: proves runs sent the model exactly the same input, so only the replies differ (prints only)
  all_runs_right.py          ours: saves the questions right in all 3 runs, with each function's history (section 4.7)
  right_answers.py           ours: makes right_answers_all_3_models.xlsx (run: uv run --with openpyxl python scripts/right_answers.py)
  compare_runs.py            ours: makes runs_1-3_comparison.xlsx (run: uv run --with openpyxl python scripts/compare_runs.py)
  show_questions.py          ours: prints questions readably: all 4 messages sent, the reply, right answer, grade (prints only)
  fake_server.py             ours: a pretend model, for testing on the Mac
  anchor.py                  ours: the anchor experiment (section 7): picks the questions, runs a model with transformers on a GPU
  anchor_all.py              ours: runs anchor.py for all 3 models by itself on the server, and checks and repairs the files
  anchor.sh                  ours: the one command that starts anchor_all.py from the Mac and brings the results back
  anchor_excel.py            ours: makes anchor_experiment.xlsx
out/
  benchmark_db/{lib}/        THE PAPER'S DATA: questions and answer keys (section 4.1; scripts/download_data.py)
  anchor/                    THE ANCHOR EXPERIMENT (section 7): items.parquet (what gets asked), <model>/ (its results)
  qwen3.5-9b/                OUR RUNS of each model (section 3), all with the same layout:
  gemma-4-12b-it/              run1/ run2/ run3/       the 3 runs (not on GitHub: Hugging Face, see Results)
  llama-3.1-8b-instruct/       all_3_runs_right/       only the questions right in all 3 runs (section 4.7)
                               logs/                   the server logs, one folder per start (not on GitHub)
```

---

## 3. Our runs: `out/<model>/`

| Model | Folder (`<model>`) | Downloaded from (Hugging Face) | Ran |
|---|---|---|---|
| Qwen3.5-9B | `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | 2026-11-20/21, ~11.5 h |
| Gemma 4 12B | `gemma-4-12b-it` | `google/gemma-4-12B-it` | 2026-11-30/12-01, ~10 h |
| Llama 3.1 8B Instruct | `llama-3.1-8b-instruct` | `RedHatAI/Llama-3.1-8B-Instruct` (an exact copy of Meta's `meta-llama/Llama-3.1-8B-Instruct`, which needs Meta's approval to download) | 2026-12-01 |

Each model's `run1/`, `run2/`, `run3/` each hold API-C L2, API-I and SR on torch, numpy, scipy, made by
`scripts/campaign.sh`: the paper's run_eval.py (through record.py, which saves every request and reply), graded by
the paper's score.py.

All three runs are the same test done three separate times: same questions, same settings; only the model's replies
differ. They're done in order (run1 first) and each run is graded as soon as it's complete. Each task's files are in
`run<N>/{lib}/` with `t1` (API-C), `t2` (API-I) or `t3` (SR) in the name.

Every run folder looks like this (example run1; `<task>` = t1, t2 or t3):
```
run1/
  torch/  numpy/  scipy/                 one folder per library, each with, for every task:
    eval_sent_received_<task>_spark_qwen3.5-9b_<lib>.jsonl   SENT + RECEIVED: every request and reply
    eval_raw_<task>_spark_qwen3.5-9b_<lib>.parquet           the questions and the model's answers (paper's file)
    eval_scored_<task>_spark_qwen3.5-9b_<lib>.parquet        the same + the grade of every answer (paper's file)
    report_spark_qwen3.5-9b_<lib>.json                       counts per grade, per function type (paper's file)
  seus_model_scores.csv  seus_library_task_scores.csv  seus_version_scores.csv
  seus_anachronism_scores.csv  seus_taxonomy_scores.csv  the paper's summary scores (paper's files)
```
The logs are in `out/<model>/logs/`, one folder
per start (`<date>_<time>/`) with `run.log` (what the plan printed), `serve.log` (the model server) and
`wait_and_run.log` (waiting for memory).
How to open them in VS Code: `.jsonl`, `.json`, `.csv`, `.log` open as text; `.parquet` opens as a table
(e.g. the Parquet Viewer extension). The served model name is `spark/<model>`, so files are named
`..._spark_<model>_<lib>...`. The file name always says: task (`t1` = API-C, `t2` = API-I, `t3` = SR), model
(e.g. `spark_qwen3.5-9b`), library.

---

## 4. What's in each file

### 4.1 The paper's data: `out/benchmark_db/{lib}/`
| File | One row is | What it's for |
|---|---|---|
| `benchmark_t1.parquet` | one real piece of code that uses a library function | the pool of t1 questions (run_eval.py picks from it) |
| `benchmark_t2.parquet` | one function in one version | the pool of t2 questions |
| `benchmark_t3.parquet` | one function in one version, with its right signature | the pool of t3 questions |
| `api_dictionary.parquet` | one function | its documentation in every version (the descriptions in t1 L2 and t2 come from here) |
| `api_comp_matrix.parquet` | one function | one column per version (`v_1.21`, `v_2.0`, ...): True = the function exists in that version. Decides Invalid / Anachronistic / Unknown |
| `sign_comp_matrix.parquet` | one function + one signature | one column per version: True = that was its signature in that version. Used to pick t1 questions and to grade inputs and t3 |

Function types (column `api_type`, used everywhere): `constant` = never changed; `sig_changed` = its inputs changed
between versions; `version_specific` = it exists only in some versions. The paper calls the last two "evolving".

### 4.2 SENT and RECEIVED: `eval_sent_received_<task>_<model>_<lib>.jsonl`
One line per question that was sent (a skipped question has no line). Each line:
| Field | What it is |
|---|---|
| `task`, `sample_id`, `api`, `version` | which question (`sample_id` matches the parquet files). |
| `request` | **the full input, exactly as sent**: `model`, `max_tokens` (longest reply allowed: 64 for t1, 60 t2, 150 t3), `temperature` (0 = no randomness), `timeout`, and `messages`: |
| `request.messages[0]` | role `system`: the rules (from `prompts/<task>_system.txt`) |
| `request.messages[1]`, `[2]` | role `user` + `assistant`: a practice question and its right answer (from the `fewshot` templates) |
| `request.messages[3]` | role `user`: **the real question** |
| `received_raw` | **the reply exactly as received** |
| `attempts`, `seconds`, `error` | how many tries it took, how long the reply took, and the error if every try failed (then the reply is empty) |

To read questions in a clean layout (everything sent in full, the reply, the right answer, the grade):
`uv run python scripts/show_questions.py run2 numpy t1 3123` (question 3123 = line 3123 of the .jsonl file; another
model: put `MODEL=gemma-4-12b-it` in front).

The model server (vLLM) puts these 4 messages into the model's own chat format before the model reads them, with
thinking turned off; the words are exactly the ones in `messages`.

### 4.3 The answers: `eval_raw_<task>_<model>_<lib>.parquet` (made by the paper's run_eval.py)
**t1 (API-C)**, one row per picked question (torch 16,444 · numpy 9,275 · scipy 3,948); only some are asked at L2:
| Column | What it is |
|---|---|
| `sample_id` | the question's ID |
| `library`, `lib_version` | the library and the version the question is about |
| `api_norm` | the right function's full name, e.g. `numpy.broadcast_shapes` |
| `api_type` | constant / sig_changed / version_specific (see 4.1) |
| `group` | from the paper's data: `<lib>_direct_api` or `<lib>_indirect_api` (how the code calls the function) |
| `prompt` | the code before the blank |
| `code_str` | what's typed right before the blank, e.g. `np` (the blank comes after `np.`) |
| `target` | the right answer: the original line of code |
| `right_context_few_lines` | the code after the blank (the question shows up to 4 lines of it) |
| `signature_at_version` | the function's signature in that version |
| `docstring` | the function's documentation (the question shows a short part of it, with the name hidden) |
| `repo_url`, `file_path` | where the real code came from (GitHub) |
| `t1_doc_quality` | how useful the description is: only `short`, `medium`, `good`, `rich` get asked at L2 |
| `t1_L2_raw` | **the model's reply as received. Empty = this question was skipped at L2** (asked: torch 11,485 · numpy 7,660 · scipy 3,331) |
| `t1_L2_completion` | the code before the blank + the cleaned reply (this is what gets graded) |
| `t1_L2_shape_raw`, `t1_L2_shape` | what the reply looked like before / after clean-up: clean, echo (repeated the code), verbose (too long), wrapped (in a code box), explanation (words), empty |

**t2 (API-I)**: `sample_id`, `api` (the right answer), `version`, `library`, `api_type`, `gt_exists` (the right answer
exists in that version; only these are asked), `t2_balanced` (a flag from the paper's data, not used in grading),
`t2_response` (**the reply as received**), `t2_pred_api` (the name taken out of the reply, with the module in front),
`t2_doc_quality` (how useful the description was).

**t3 (SR)**: `sample_id`, `api`, `version`, `library`, `api_type`, `gt_signature` (the right signature),
`t3_response` (**the reply as received**).

### 4.4 The grades: `eval_scored_<task>_<model>_<lib>.parquet` (made by the paper's score.py)
The same rows and columns as `eval_raw`, plus:

**t1**
| Column | What it is |
|---|---|
| `t1_L2_api_em` | **right or wrong** (True / False): the function name in the answer = the right one. Inputs don't count. Empty = not asked |
| `t1_L2_api_taxonomy` | **the grade**: `correct` = Correct · `wrong_api_valid` = Invalid (a wrong function that exists in this version) · `anachronistic` = Anachronistic (exists only in other versions) · `phantom` = Unknown (not in any version the table knows; usually made up) · `no_api` (no function name in the answer) |
| `t1_L2_pred_api_resolved` | the full name of the function the model wrote |
| `t1_L2_pred_api_exists_versions` | the versions where that function exists |
| `t1_L2_pred_api_temporal_direction` | for Anachronistic: `backward` (from an older version) or `forward` (newer) |
| `t1_L2_api_leaf_es` | how similar the last part of the name is to the right one (0 to 1) |
| `t1_L2_param_precision` / `_recall` / `_f1` | named inputs (like `dtype=`) in the answer vs in the right line (only when both have some) |
| `t1_L2_param_correct_rate` / `_anachronistic_rate` / `_phantom_rate` | share of the answer's named inputs that are right / from another version / never existed |

**t2**: `t2_api_em` (right or wrong), `t2_empty` (no name in the reply), `t2_api_taxonomy` (the grade, same names as t1).

**t3**: `t3_param_f1` (**the main score**: input names in the reply vs the right signature, 0 to 1), `t3_param_precision`
(share of the reply's inputs that are right), `t3_param_recall` (share of the right inputs the reply has),
`t3_resp_norm` / `t3_gt_norm` (the reply and the right signature, tidied), `t3_es` (text similarity),
`t3_best_match_version` / `t3_best_match_f1` (which version's signature the reply matches best),
`t3_param_correct_rate` / `_anachronistic_rate` / `_phantom_rate` (share of the reply's inputs that are right / from
another version / never existed).

### 4.5 The report: `report_<model>_<lib>.json` (made by the paper's analysis.py)
| Key | What it is |
|---|---|
| `augmentation_staircase.L2` | `api_em_rate` (EM), `taxonomy` (share of each grade), `param_taxonomy`, `n` (questions asked) |
| `t1_by_api_type` | EM on constant / sig_changed / version_specific functions |
| `l0_l1_matrix` | empty for us (needs levels L0 and L1, which we didn't run) |
| t2 / t3 keys | appear once API-I and SR are run: EM, grades, F1, by version and function type |

### 4.6 The summary scores: `seus_*.csv` (made by the paper's seus.py)
| File | One row is | Main columns |
|---|---|---|
| `seus_version_scores.csv` | one library + task + version | `static_score` (average score on constant functions), `evolving_score` (average on evolving functions), `balanced_version_score` (the two combined) |
| `seus_library_task_scores.csv` | one library + task | `static_score`, `evolving_score` (averages over versions), `anachronism_rate`, `version_stability_penalty`, `temporal_confusion_penalty`, `seus_library_task` |
| `seus_model_scores.csv` | one model | `seus` (the overall score), and the averages of the columns above |
| `seus_anachronism_scores.csv` | one library + task | % of Anachronistic answers on evolving functions |
| `seus_taxonomy_scores.csv` | one library + task | a partial-credit score from the grades (a side measure, not part of SEUS) |

### 4.7 Right in all 3 runs: `all_3_runs_right/<lib>/all_3_runs_right_<task>_<model>_<lib>.parquet` (made by our all_runs_right.py)
Only the questions the model got right in run1, run2 AND run3. "Right" is the
same rule as the Excel: API-C and API-I = right function name (`t1_L2_api_em` / `t2_api_em`), SR = whole signature
right (`t3_param_f1` = 1). Make them again with `uv run python scripts/all_runs_right.py out/<model> spark/<model>`.

The first columns are the details of each question and the function's full history; then every column of run1's
`eval_scored` file (section 4.4); then the rest below.
| Column | What it is | Example (numpy SR, `numpy.argmax`, asked about 1.21) |
|---|---|---|
| `sample_id`, `library`, `api` (`api_norm` for API-C), `api_type` | the question's id, library, the right function, its kind (constant / sig_changed / version_specific) | `numpy`, `numpy.argmax`, `sig_changed` |
| `released` | the month the asked version came out (PyPI) | `Jun 2021` |
| `first_version`, `last_version` | the first and last version where the function exists | `1.21`, `2.3` |
| `history_before` | every EARLIER version, oldest first: what the function looked like and what changed from the version before it | empty (1.21 is the oldest numpy in the data) |
| `history_asked_version` | the asked version's own line | `1.21 (Jun 2021): oldest version in the data -> (a, axis=None, out=None)` |
| `history_after` | every LATER version, the same way | `1.22 (Dec 2021): inputs added: keepdims -> (a, axis=None, out=None, *, keepdims=<no value>) · 1.23 (Jun 2022): no change · ...` |
| `changes_up_to_asked`, `changes_after` | only the versions where something changed, or `none` | `none`, `1.22: inputs added: keepdims` |
| `same_inputs_in_versions` | every version where the function has exactly the asked version's input names | `1.21` |

A change is one of: `ADDED`, `REMOVED`, `inputs added: ...` / `inputs removed: ...`, or `same inputs, written
differently` (only type hints, default values, order, or the `/` and `*` marks changed). A version marked unknown is
skipped: the next one is compared with the last known one (`since 1.22`). Random memory addresses in signatures
(`<object at 0x7f15...>`) are ignored. The inputs are read by our own `input_names`: the paper's reader cuts at every
comma, so `/` or a piece of a type hint counts as an input there. The paper's "constant" functions never change their
signature, but some are only in the data from a later version on (shown as `ADDED`). In 18 rows the paper's own table
marks the asked version as "not in the library" even though the question was asked; that's the paper's data.

| Column (the rest) | What it is | Example |
|---|---|---|
| `reply_run2`, `reply_run3` | the reply in runs 2 and 3 (run1's is in `t1_L2_raw` / `t2_response` / `t3_response`) | `argmax(a, axis=None, out=None)` |
| `same_reply_all_runs` | True if all 3 replies are the exact same text | True |
| `asked_version` | the version the question is about | `1.21` |
| `exists_in_versions` | every version where the function exists (`api_comp_matrix` = True) | `1.21 1.22 ... 2.3` |
| `version_before`, `version_after` | the library's version just before / after the asked one (empty at the ends) | empty, `1.22` |
| `exists_before`, `exists_after` | does the function exist in that version? (empty = no version there, or unknown) | empty, True |
| `signature_in_asked_version` | its signature in the asked version (`sign_comp_matrix`), " \| " between several | `numpy.argmax(a, axis=None, out=None)` |
| `signature_before`, `signature_after` | the same for the version before / after | empty, `numpy.argmax(a, axis=None, out=None, *, keepdims=<no value>)` |
| `signature_changed_before`, `signature_changed_after` | True if the signature is different there | empty, True |
| `inputs_changed_before`, `inputs_changed_after` | True if inputs were added or removed there | empty, True |
| `n_signatures` | how many different signatures the function has over all versions | 2 |

So in this example the model left out `keepdims` for 1.21, and `keepdims` was only added in 1.22: it knew the version.
Careful: a "changed" signature is often only added type hints (`(path)` became `(path: str) -> str`). The input names
are the same, so the same answer is right for both versions.

Tasks in these files: `T1-L2` (API-C, score = EM), `T2` (API-I, EM), `T3` (SR, parameter F1).

---

## 5. How the paper's metrics are calculated

- **EM (t1, t2)**: % of questions where the function name in the answer is exactly the right one
  (`score.py`: `score_t1`, `score_t2`). For t1, the name is the part before `(`; the inputs don't count.
- **Grades (t1, t2)**: a wrong name is looked up in `api_comp_matrix.parquet` (`score.py`: `_classify_api_taxonomy`):
  exists in the question's version = Invalid; exists only in other versions = Anachronistic; in no version = Unknown.
  The paper's Table 5 shows these on version_specific functions only.
- **Parameter F1 (t3)**: the input names in the answer vs the right signature for that version (`score.py`:
  `score_t3`, `param_f1`). precision = share of the answer's names that are right; recall = share of the right
  names it has; F1 = the two combined (1 = perfect, 0 = none right).
- **SEUS** (`seus.py`): for each library, task and version: static score (constant functions) and evolving score
  (version_specific for t1 and t2; sig_changed + version_specific for t3), combined as 2·s·e / (s + e) so both have
  to be good. Averaged over versions, then minus 0.5 × how much the evolving score jumps between versions, minus
  0.5 × the anachronism rate. The model's SEUS is the average over all its library-task rows.
  The paper's SEUS also includes API-C at level L3 ("T1-L3 Param"), which we didn't run, so ours is not comparable
  to the paper's headline number yet.

---

## 6. Commands

**Check a model's runs** (proves all 3 runs sent the model exactly the same input), then make its "right in all 3
runs" files (section 4.7) and the Excel file:
```
uv run python scripts/check_inputs.py out/gemma-4-12b-it/run1 out/gemma-4-12b-it/run2 out/gemma-4-12b-it/run3
uv run python scripts/all_runs_right.py out/gemma-4-12b-it spark/gemma-4-12b-it
uv run --with openpyxl python scripts/compare_runs.py
uv run --with openpyxl python scripts/right_answers.py      # needs all 3 models' results in out/
```

**Run a model 3 times on a GPU server** (each model: 3 runs × API-C L2, API-I, SR × 3 libraries = 27 pieces, about
10-12 h on one DGX Spark). Setup once: copy this folder to the server, `uv sync --managed-python --python 3.12`
(installs vLLM 0.33.0). `campaign.sh` does one model's pieces in order and skips the ones that are done.
`watchdog.sh start` checks every 10 minutes: if nothing is running, it starts the next model in its `MODELS` list that
has pieces left. When all are done it stops by itself, and nothing of ours stays in the server's memory.
1. server, start it (once): `cd ~/LibEvoBench && bash scripts/watchdog.sh start`
2. server, check on it:
   ```
   cd ~/LibEvoBench && tail -3 out/watchdog.log; for m in gemma-4-12b-it llama-3.1-8b-instruct; do echo "$m: $(MODEL=spark/$m bash scripts/campaign.sh status | head -1)"; done; L=$(ls -d out/*/logs/20* 2>/dev/null | tail -1); [ -n "$L" ] && tail -2 $L/wait_and_run.log && grep ' · ' $L/run.log | tail -3
   ```
3. your computer, copy the results back (`<you>@<server>` = your login on the server):
   ```
   for m in gemma-4-12b-it llama-3.1-8b-instruct; do rsync -av <you>@<server>:~/LibEvoBench/out/$m/ out/$m/; done
   ```
Stop it by hand at any time: `bash ~/LibEvoBench/scripts/watchdog.sh stop` (stops the checks, the plan and the model server).

To add another model: put it in `MODELS` in `scripts/watchdog.sh` (Hugging Face id + share of GPU memory), and add a
line for it in `ALL_MODELS` in `scripts/compare_runs.py`. If it "thinks" before answering, turn that off in
`scripts/serve.sh` (`scripts/preflight.py` stops the run if a reply shows thinking).

**Test everything without a GPU** (a pretend model that always answers `zeros(3)`):
```
uv run python scripts/fake_server.py &
OPENAI_BASE_URL=http://127.0.0.1:8765/v1 MODEL=spark/smoke-test RUNS=1 LIBS=scipy TASKS=t1 bash scripts/campaign.sh
rm -rf out/smoke-test; kill %1
```

---

## 7. The anchor experiment (`scripts/anchor.py`)

A follow-up that copies the methods of "Tracing How Language Models Integrate Temporal Anchors into Factual Recall"
(arXiv 2611.01945, Niwa, Kaneko, Inui). There a year changes the right answer ("In 2010, Cristiano Ronaldo played for"); here
a library version does: `numpy.argmax` has the inputs `(a, axis, out)` in numpy 1.21 and `(a, axis, out, keepdims)` in 1.22.
The questions are the benchmark's own, word for word; only the version number in them is changed. Nothing is generated: one
pass of the model over the question gives its preference for the next word.

| Task | Items | Score |
|---|---|---|
| SR | every input-name change between two next-door versions asked (1,641), in the benchmark's wording and in "version first" wording (`In numpy 1.21, write the full ... signature of ...`) | the reply is written up to where the two answers split (`argmax(a, axis=None, out=None`); score = logit of the newer version's next word (`, keepdims`) minus the older one's (`)`) |
| API-I | every function ADDED or REMOVED between next-door versions (2,293) + as many never-changed functions (controls) | log-probability of the first piece of the right name |
| API-C L2 | the same for API-C (372) + controls | the same |

Each item is asked at every version of its library (behaviour). For each change where the version moves the score the right
way by at least 0.25: patching (the reference version's hidden state put into the other version's run, one layer at a time, at
the subject and at the final position; recovery 0-1), the final position's MLPs, and attention knockout (words stopped from
looking at the version for 9 layers), and route isolation (in every layer only the subject / only the final position / both /
nobody may look at the version: do the two routes add up, as the paper finds?). Like the paper, it runs Llama 3.1 8B first
(`RedHatAI/Llama-3.1-8B-Instruct`): normal attention in every layer, and every version is the same number of tokens. Qwen3.5
has normal attention in only 8 of 32 layers, so for Qwen the knockout and route isolation only block those 8.
Not done yet: the paper's head ablation and value injection.
```
scripts/anchor.sh                                             # EVERYTHING below for all 3 models: starts it on the GPU server, checks it, brings it back
uv run python scripts/anchor.py items                         # out/anchor/items.parquet (any computer)
python scripts/anchor.py run --limit 3 --min-effect -100 --out out/anchor_timing   # GPU: time a sample (Llama 3.1 8B)
python scripts/anchor.py run --min-effect 0.25                # GPU: everything -> out/anchor/llama-3.1-8b-instruct/ (carries on after a stop)
python scripts/anchor.py run --min-effect 0.25 --model Qwen/Qwen3.5-9B   # another model
uv run --with openpyxl python scripts/anchor_excel.py          # anchor_experiment.xlsx
```

---

## 8. Credits, citation, license

The benchmark, its data and the evaluation code are by Daniele Cipollone, Sergey Titov, Maliheh Izadi, Egor Bogomolov
and Arie van Deursen (TU Delft, JetBrains Research): [code](https://github.com/JetBrains-Research/LibEvoBench),
[data](https://huggingface.co/datasets/JetBrains/LibEvoBench) (CC BY 4.0). The dataset's authors ask that it is not
used to train models; that goes for our result files too, since they contain its questions.

If you use this, please cite their paper:
```bibtex
@inproceedings{cipollone2026libevobench,
  title     = {{LibEvoBench}: Probing Temporal Knowledge Stratification
               in Code Generation Models},
  author    = {Cipollone, Daniele and Titov, Sergey and Izadi, Maliheh
               and Bogomolov, Egor and van Deursen, Arie},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

License: Apache 2.0 ([LICENSE](LICENSE)), the same as the paper's code; [NOTICE](NOTICE) lists what we changed.
