"""Written by us (not part of the paper's code).

WHAT THIS DOES: makes runs_1-3_comparison.xlsx (at the top of the project): an Excel file with tables and charts that
compare our models (Qwen3.5-9B, Gemma 4 12B, Llama 3.1 8B), each run 3 times, on EM only, for all 3 tasks (API-C L2,
API-I, SR). Tabs: Read me (every term explained), Correct answers (only questions right in all 3 runs), the
paper's measurements for our models (Stable vs evolving, By version, Types of answers, SEUS), EM overall, and one per task
(API-C L2, API-I, SR).
A model whose results aren't in out/ yet is left out; run it again after new runs.

    uv run --with openpyxl python scripts/compare_runs.py

It only reads files the paper's code made (our grades, made by their score.py):
  out/<model>/<run>/<lib>/eval_scored_<t1|t2|t3>_spark_<model>_<lib>.parquet
and the right-in-all-3-runs files made by all_runs_right.py: out/<model>/all_3_runs_right/<lib>/*.parquet
and the paper's summary scores for each run, made by its seus.py: out/<model>/<run>/seus_*.csv
Counts are written as numbers; every percentage of a count is an Excel formula. Averages of the 3 runs are written as numbers.
"""
import os

import pandas as pd
from all_runs_right import RELEASED, input_names
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.text import RichText
from openpyxl.drawing.text import CharacterProperties, Paragraph, ParagraphProperties
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as COL

OUT = "runs_1-3_comparison.xlsx"
LIBS = ["torch", "numpy", "scipy"]
# (name in the file, folder, file tag, who made it + size + knowledge cutoff for the Read me)
ALL_MODELS = [("Qwen3.5-9B", "qwen3.5-9b", "Alibaba, 9B, released Feb 2026, cutoff not stated"),
              ("Gemma 4 12B", "gemma-4-12b-it", "Google, 12B, knowledge cutoff Jan 2025"),
              ("Llama 3.1 8B", "llama-3.1-8b-instruct", "Meta, 8B, knowledge cutoff Dec 2023 (RedHatAI copy of Meta's files)")]
MODELS = [m for m in ALL_MODELS if os.path.exists(f"out/{m[1]}/run1")]
RUNS = ["run1", "run2", "run3"]

ARIAL = "Arial"
BOLD = Font(name=ARIAL, bold=True)
TITLE = Font(name=ARIAL, bold=True, size=14)
NOTE = Font(name=ARIAL, italic=True, color="555555")
HEAD_FILL = PatternFill("solid", fgColor="DDE5F0")
TOTAL_FILL = PatternFill("solid", fgColor="F1F4F9")
PCT = "0.0%"


# --- Helpers to write a table and draw a chart ----------------------------------------------------------------
def font_all(ws):
    for r in ws.iter_rows():
        for c in r:
            if c.value is not None and c.font.name != ARIAL:
                c.font = Font(name=ARIAL, bold=c.font.bold, italic=c.font.italic, size=c.font.size, color=c.font.color)


def table(ws, top, left, title, row_labels, col_labels, values, fmt=None):
    """Write a titled table. values[i][j] is a number or an Excel formula string. Returns (first data row, first data col)."""
    ws.cell(top, left, title).font = BOLD
    for j, c in enumerate(col_labels):
        cell = ws.cell(top + 1, left + 1 + j, c)
        cell.font, cell.fill, cell.alignment = BOLD, HEAD_FILL, Alignment(horizontal="center", wrap_text=True)
    ws.cell(top + 1, left).fill = HEAD_FILL
    for i, rl in enumerate(row_labels):
        ws.cell(top + 2 + i, left, rl).font = BOLD
        for j, v in enumerate(values[i]):
            cell = ws.cell(top + 2 + i, left + 1 + j, v)
            if fmt:
                cell.number_format = fmt
    return top + 2, left + 1


def finish(ch, height, width):
    ch.height, ch.width = height, width
    ch.roundedCorners = False
    ch.legend.position, ch.legend.overlay = "b", False
    ch.x_axis.delete = ch.y_axis.delete = False
    for t in (ch.title, ch.x_axis.title, ch.y_axis.title):
        if t is not None:
            t.overlay = False


def ref(r, c, sheet=None):
    return f"{COL(c)}{r}"


wb = Workbook()

# --- Tab 1: read me --------------------------------------------------------------------------------------------
ws = wb.active
ws.title = "Read me"
ws.column_dimensions["A"].width = 100
lines = [
    ("OUR MODELS, EACH RUN 3 TIMES", TITLE),
    ("Every model got exactly the same test: the same questions, sent word for word the same, same settings. Each model "
     "did the whole test three separate times (run1, run2, run3); only the model's replies differ between runs.", None),
    ("The models:", None),
    *[(f"    {n}: {who}.", None) for n, _, who in MODELS],
    ("Each run has three tasks:", None),
    ("    API-C L2 (API Calling): fill in the blank in real code; 22,476 questions.", None),
    ("    API-I (API Identification): name the function from its description; 39,665 questions.", None),
    ("    SR (Signature Recall): write the function's inputs (its signature); 55,094 questions.", None),
    ("", None),
    ("EM (exact match) = the % of questions the model got RIGHT. Higher = better.", BOLD),
    ("API-C and API-I: right = the right function name. Only the name counts, not what's inside ( ): right answer "
     "np.zeros(3), model wrote zeros(5) -> counted right.", None),
    ("SR: right = every input name right and none extra (parameter F1 = 1). ", None),
    ("", None),
    ("TABS", BOLD),
    ("Correct answers: only questions right in ALL 3 runs: how many, how many are constant / sig_changed / version_specific, how many answers "
     "are unique, and for SR how many have inputs.", None),
    ("Unique answers: the same correct answers counted as DIFFERENT ANSWERS instead of questions (one function asked at many versions "
     "and, in API-C, with several pieces of code counts once): by kind, by library, at how many versions each answer was right, whether "
     "it was right at every version it was asked at, by version, and which model got which answers.", None),
    ("EM overall: for each task, questions right, questions asked, and EM (right / asked), per library and for all 3 "
     "libraries, for every model's run1, run2, run3 and '3 runs' (all 3 runs' answers counted together = the average of "
     "the three EMs). The chart compares the models.", None),
    ("API-C L2 · API-I · SR (one tab per task), for all 3 libraries and then torch, numpy, scipy: first 'models compared' "
     "(each model's 3 runs: correct = right in all 3 runs, inconsistent = right in only 1 or 2 runs, wrong = wrong in "
     "all 3 runs). Then each model on its own: run1, run2, run3 (one run is only correct or wrong) and its 3 runs; and "
     "'run vs run' = each pair of its runs (run1 vs run2, run1 vs run3, run2 vs run3, then all 3 runs). For a pair: "
     "correct = right in both runs, inconsistent = right in one and wrong in the other, wrong = wrong in both.", None),
    ("Stable vs evolving: how much better a model does on functions that never changed (stable) than on functions that changed "
     "between versions (evolving). Only questions right in ALL 3 runs.", None),
    ("By version: the same two groups for every library version, with line charts.", None),
    ("Types of answers: the correct answers by type of function, next to the questions asked.", None),
    ("SEUS: the paper's one score per model, which combines stable, evolving, and two penalties (average of the 3 runs).", None),
    ("", None),
    ("WHERE THE NUMBERS COME FROM", BOLD),
    ("The grade files out/<model>/run<N>/<lib>/eval_scored_<t1|t2|t3>_spark_<model>_<lib>.parquet (made by the paper's "
     "score.py). Right = t1_L2_api_em (API-C; only questions asked at L2, t1_L2_raw not empty), t2_api_em (API-I), "
     "t3_param_f1 = 1 (SR).", None),
    ("Correct answers: out/<model>/all_3_runs_right/. SEUS: out/<model>/run<N>/seus_*.csv (made by the paper's seus.py).", None),
    ("Every EM and every % of a count is an Excel formula; averages of the 3 runs are plain numbers. Made by scripts/compare_runs.py.", None),
]
for i, (text, f) in enumerate(lines, 1):
    c = ws.cell(i, 1, text)
    c.font = f or Font(name=ARIAL)
    c.alignment = Alignment(wrap_text=True, vertical="top")

# --- Load every grade: one True/False per question ---------------------------------------------------------------
# "Right" for each task (read from the paper's grade files):
#   API-C L2 (t1): t1_L2_api_em (right function name), only questions asked at L2 (t1_L2_raw not empty)
#   API-I (t2):    t2_api_em (right function name)
#   SR (t3):       t3_param_f1 == 1 (every input name right, none extra)
EM_TASKS = [("t1", "API-C L2", "right function name"), ("t2", "API-I", "right function name"),
            ("t3", "SR", "whole signature right (parameter F1 = 1)")]
EM_READ = {"t1": ["sample_id", "t1_L2_raw", "t1_L2_api_em"], "t2": ["sample_id", "t2_api_em"],
           "t3": ["sample_id", "t3_param_f1"]}


def grade_file(folder, run, t, lib):
    return f"out/{folder}/{run}/{lib}/eval_scored_{t}_spark_{folder}_{lib}.parquet"


def em_load(folder, run, t, lib):
    """One True/False per question (index = sample_id), or None if that run doesn't have this task yet."""
    p = grade_file(folder, run, t, lib)
    if not os.path.exists(p):
        return None
    d = pd.read_parquet(p, columns=EM_READ[t]).set_index("sample_id")
    if t == "t1":
        return d[d.t1_L2_raw.notna()].t1_L2_api_em.astype(bool)
    if t == "t2":
        return d.t2_api_em.astype(bool)
    return d.t3_param_f1.fillna(0) == 1


EM = {(m, r, t, l): em_load(f, r, t, l) for m, f, _ in MODELS for r in RUNS for t, _, _ in EM_TASKS for l in LIBS}
SR_F1 = {(m, r, l): pd.read_parquet(grade_file(f, r, "t3", l), columns=["t3_param_f1"]).t3_param_f1.mean()
         for m, f, _ in MODELS for r in RUNS for l in LIBS if os.path.exists(grade_file(f, r, "t3", l))}

TOGETHER = "3 runs"
RUN_COLORS = ["2A78D6", "1BAF7A", "6250D6", "3A3A38"]      # run1 blue, run2 aqua, run3 violet, 3 runs dark gray
MODEL_COLORS = ["2A78D6", "EB6834", "6250D6"]               # Qwen blue, Gemma orange, Llama violet (validated palette)


def color_chart(ch, colors, labels=True):
    """Colors in the given order; optionally the value printed on each bar."""
    for s_, color in zip(ch.series, colors):
        s_.graphicalProperties.solidFill = color
        s_.graphicalProperties.line.noFill = True
        if labels:
            s_.dLbls = DataLabelList()
            s_.dLbls.showVal, s_.dLbls.numFmt, s_.dLbls.position = True, "0.0%", "outEnd"
            for k_ in ("showSerName", "showCatName", "showLegendKey", "showPercent"):
                setattr(s_.dLbls, k_, False)
            s_.dLbls.txPr = RichText(p=[Paragraph(pPr=ParagraphProperties(defRPr=CharacterProperties(
                sz=700, solidFill="3A3A38")), endParaRPr=CharacterProperties())])


def pct_axis(ch, top=1):
    ch.y_axis.number_format = "0%"
    ch.y_axis.scaling.min, ch.y_axis.scaling.max, ch.y_axis.majorUnit = 0, top, 0.2


# --- Tab 2: EM overall ----------------------------------------------------------------------------------------
# Columns: for every model, run1, run2, run3, then '3 runs' (a formula: the sum of its 3 run columns).
ws = wb.create_sheet("EM overall")
ws.column_dimensions["A"].width = 18
ws["A1"] = ("EM = % of questions answered right, for every model's run1, run2, run3 and '3 runs' (all 3 runs' answers "
            "counted together = the average of the three EMs). Counts, then EM as a formula.")
ws["A1"].font = NOTE
HEADS = [f"{m} {r}" for m, _, _ in MODELS for r in RUNS + [TOGETHER]]
NC = len(HEADS)
top = 3
for t, tname, rdef in EM_TASKS:
    ws.cell(top, 1, f"{tname}  ·  right = {rdef}").font = TITLE
    blocks = {}
    for kind, title, off in [("right", "Questions answered right", 1), ("asked", "Questions asked", 8)]:
        vals = []
        for l in LIBS:
            row = []
            for m, _, _ in MODELS:
                for r in RUNS:
                    e = EM[m, r, t, l]
                    row.append(None if e is None else int(e.sum() if kind == "right" else len(e)))
                row.append(None)   # '3 runs': formula below
            vals.append(row)
        vals.append([None] * NC)
        r0, c0 = table(ws, top + off, 1, title, LIBS + ["all 3"], HEADS, vals)
        for j in range(NC):        # "all 3" row = sum of the 3 library rows
            ws.cell(r0 + 3, c0 + j, f'=IF(COUNT({ref(r0, c0 + j)}:{ref(r0 + 2, c0 + j)})=0,"",SUM({ref(r0, c0 + j)}:{ref(r0 + 2, c0 + j)}))')
        for k in range(len(MODELS)):   # '3 runs' = sum of that model's 3 run columns
            cj = c0 + 4 * k
            for i in range(4):
                ws.cell(r0 + i, cj + 3, f'=IF(COUNT({ref(r0 + i, cj)}:{ref(r0 + i, cj + 2)})<3,"",SUM({ref(r0 + i, cj)}:{ref(r0 + i, cj + 2)}))')
        blocks[kind] = r0
    r0, a0, c0 = blocks["right"], blocks["asked"], 2
    e0, _ = table(ws, top + 15, 1, "EM (right / asked)", LIBS + ["all 3"], HEADS,
                  [[f'=IF(N({ref(a0 + i, c0 + j)})=0,"",{ref(r0 + i, c0 + j)}/{ref(a0 + i, c0 + j)})' for j in range(NC)]
                   for i in range(4)], PCT)
    ch = BarChart()
    ch.type, ch.grouping, ch.gapWidth = "col", "clustered", 60
    ch.title = f"{tname}: EM by library (each model's 3 runs)"
    for k in range(len(MODELS)):
        ch.add_data(Reference(ws, min_col=c0 + 4 * k + 3, min_row=e0 - 1, max_row=e0 + 3), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=e0, max_row=e0 + 3))
    color_chart(ch, MODEL_COLORS)
    pct_axis(ch, 0.8)
    finish(ch, 8, 22)
    ws.add_chart(ch, f"A{top + 22}")
    top += 39
    if t == "t3":
        vals = []
        for l in LIBS:
            row = []
            for m, _, _ in MODELS:
                row += [None if (m, r, l) not in SR_F1 else round(float(SR_F1[m, r, l]), 4) for r in RUNS] + [None]
            vals.append(row)
        f0, _ = table(ws, top, 1, "SR: the score the paper uses for SR (average parameter F1, 0-1)", LIBS, HEADS, vals, "0.000")
        for k in range(len(MODELS)):
            cj = 2 + 4 * k
            for i in range(3):
                c = ws.cell(f0 + i, cj + 3, f'=IF(COUNT({ref(f0 + i, cj)}:{ref(f0 + i, cj + 2)})<3,"",AVERAGE({ref(f0 + i, cj)}:{ref(f0 + i, cj + 2)}))')
                c.number_format = "0.000"
        top += 7


# --- Tabs 3-5: one per task: correct / inconsistent / wrong ---------------------------------------------------------
# One run alone: a question is correct or wrong. Several runs compared: correct = right in all of them, inconsistent =
# right in some but not all, wrong = wrong in all.
OUTCOMES = ["correct", "inconsistent", "wrong"]
PAIRS = [("run1 vs run2", ["run1", "run2"]), ("run1 vs run3", ["run1", "run3"]), ("run2 vs run3", ["run2", "run3"]),
         ("all 3 runs", RUNS)]


def runs_counts(m, runs, t, libs):
    """[correct, inconsistent, wrong] for model m when the given runs are compared (None = no data)."""
    if any(EM[m, r, t, l] is None for r in runs for l in libs):
        return [None, None, None]
    c = [0, 0, 0]
    for l in libs:
        ids = EM[m, runs[0], t, l].index
        for r in runs[1:]:
            ids = ids.intersection(EM[m, r, t, l].index)
        k_right = sum(EM[m, r, t, l].loc[ids].astype(int) for r in runs)
        c[0] += int((k_right == len(runs)).sum()); c[1] += int(((k_right > 0) & (k_right < len(runs))).sum())
        c[2] += int((k_right == 0).sum())
    return c


def one_run_counts(m, r, t, libs):
    if any(EM[m, r, t, l] is None for l in libs):
        return [None, None, None]
    right = sum(int(EM[m, r, t, l].sum()) for l in libs)
    return [right, None, sum(len(EM[m, r, t, l]) for l in libs) - right]


def outcome_block(ws, top, title, row_labels, vals, colors, chart_title):
    """Counts table + % table (formulas) + chart. Returns the next free row."""
    ws.cell(top, 1, title).font = TITLE if "models compared" in title else BOLD
    n = len(row_labels)
    r0, c0 = table(ws, top + 1, 1, "Number of questions", row_labels, OUTCOMES + ["questions"], [v + [None] for v in vals])
    for i in range(n):
        ws.cell(r0 + i, c0 + 3, f'=IF(COUNT({ref(r0 + i, c0)}:{ref(r0 + i, c0 + 2)})=0,"",SUM({ref(r0 + i, c0)}:{ref(r0 + i, c0 + 2)}))')
    p0, _ = table(ws, top + n + 4, 1, "% of questions", row_labels, OUTCOMES,
                  [[f'=IF(OR(N({ref(r0 + i, c0 + 3)})=0,{ref(r0 + i, c0 + j)}=""),"",{ref(r0 + i, c0 + j)}/{ref(r0 + i, c0 + 3)})'
                    for j in range(3)] for i in range(n)], PCT)
    ch = BarChart()
    ch.type, ch.grouping, ch.gapWidth, ch.overlap = "col", "clustered", 50, -5
    ch.title = chart_title
    for i in range(n):
        ch.add_data(Reference(ws, min_col=1, max_col=4, min_row=p0 + i), from_rows=True, titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=2, max_col=4, min_row=p0 - 1))
    color_chart(ch, colors)
    pct_axis(ch)
    finish(ch, 8, 22)
    ws.add_chart(ch, f"H{top + 1}")
    return top + 17


def pct_incons(c):
    return f"{c[1] / sum(c):.1%} inconsistent across the 3 runs" if c[0] is not None else "no data yet"


for t, tname, rdef in EM_TASKS:
    ws = wb.create_sheet(tname)
    ws.column_dimensions["A"].width = 22
    ws["A1"] = (f"{tname} (right = {rdef}). For all 3 libraries, then torch, numpy, scipy: the models compared (each "
                "model's 3 runs), then each model on its own (run1, run2, run3 and its 3 runs; then run vs run). One run "
                "is only correct or wrong; 3 runs: correct = right in all 3, inconsistent = right in only 1 or 2, wrong = "
                "wrong in all 3. Counts, then %.")
    ws["A1"].font = NOTE
    top = 3
    for scope in ["all 3 libraries", *LIBS]:
        libs = LIBS if scope == "all 3 libraries" else [scope]
        vals = [runs_counts(m, RUNS, t, libs) for m, _, _ in MODELS]
        top = outcome_block(ws, top, f"{tname} · {scope} · models compared (3 runs each)", [m for m, _, _ in MODELS],
                            vals, MODEL_COLORS, f"{tname} · {scope}: models compared (3 runs each)")
        for m, _, _ in MODELS:
            vals = [one_run_counts(m, r, t, libs) for r in RUNS] + [runs_counts(m, RUNS, t, libs)]
            top = outcome_block(ws, top, f"{tname} · {scope} · {m}", RUNS + [TOGETHER], vals, RUN_COLORS,
                                f"{tname} · {scope} · {m}: {pct_incons(vals[3])}")
            vals = [runs_counts(m, runs, t, libs) for _, runs in PAIRS]
            top = outcome_block(ws, top, f"{tname} · {scope} · {m} · run vs run", [p for p, _ in PAIRS], vals,
                                RUN_COLORS, f"{tname} · {scope} · {m}: run vs run")

# --- Tab "Correct answers" -------------------------------------------------------------------------------------------
# Only the questions right in ALL 3 runs (out/<model>/all_3_runs_right/, made by all_runs_right.py; "all 3 models" = right in
# all 9 runs): the kind of function, how many answers are unique, and for SR whether the right answer has any inputs to write.
# "The answer" = the function (API-C, API-I), or the function with its input names (SR, where that's what is graded).
KINDS = ["constant", "sig_changed", "version_specific"]
EVERY = "All 3 models"


def right3(folder, t, lib):
    d = pd.read_parquet(f"out/{folder}/all_3_runs_right/{lib}/all_3_runs_right_{t}_spark_{folder}_{lib}.parquet")
    d["answer"] = d["api_norm" if t == "t1" else "api"]
    if t == "t3":
        names = d.gt_signature.map(input_names)
        d["has_inputs"] = names.map(bool)
        d["answer"] += names.map(lambda n: "(" + ", ".join(sorted(n)) + ")")
    return d.set_index("sample_id")


R3 = {(m, t, l): right3(f, t, l) for m, f, _ in MODELS for t, _, _ in EM_TASKS for l in LIBS}
for t, _, _ in EM_TASKS:
    for l in LIBS:
        d = R3[MODELS[0][0], t, l]
        R3[EVERY, t, l] = d[[all(i in R3[m, t, l].index for m, _, _ in MODELS) for i in d.index]]
WHO = [m for m, _, _ in MODELS] + [EVERY]

ws = wb.create_sheet("Correct answers", 1)
ws.column_dimensions["A"].width = 32
ws["A1"] = "Only questions answered right in ALL 3 runs. 'All 3 models' = right in all 3 runs of every model (9 out of 9)."
ws["A2"] = ("Unique = only one of its kind: that answer shows up once in all the correct answers. Different answers = every answer counted once, "
            "even if it repeats. (Answer = the function; for SR the function with its inputs.)")
ws["A3"] = ("constant = never changed · sig_changed = its inputs changed in some version · version_specific = only exists "
            "in some versions.")
for a in ("A1", "A2", "A3"):
    ws[a].font = NOTE


def count_table(ws, top, title, heads, count, who=None):
    """Rows: for each model, 'all 3 libraries' (a formula: the 3 rows under it added up), torch, numpy, scipy.
    count(who, lib) gives one row of numbers. Returns {who: its 'all 3 libraries' row} and the next free row."""
    who = who or WHO
    rows = [f"{w} · {s}" for w in who for s in ["all 3 libraries", *LIBS]]
    vals = [[None] * len(heads) if s is None else count(w, s) for w in who for s in [None, *LIBS]]
    r0, c0 = table(ws, top, 1, title, rows, heads, vals, "#,##0")
    totals = {}
    for k, w in enumerate(who):
        r = totals[w] = r0 + 4 * k
        for j in range(len(heads)):
            c = ws.cell(r, c0 + j, f"=SUM({ref(r + 1, c0 + j)}:{ref(r + 3, c0 + j)})")
            c.font, c.number_format = BOLD, "#,##0"
        for j in range(len(heads) + 1):
            ws.cell(r, 1 + j).fill = TOTAL_FILL
        for i in (1, 2, 3):
            ws.cell(r + i, 1).font = Font(name=ARIAL)
    return totals, r0 + len(rows) + 2


C_HEADS = ["correct in all 3 runs", *KINDS, "unique answers (only one of its kind)", "different answers"]


def answer_counts(t):
    def count(w, l):
        d = R3[w, t, l]
        n = d.answer.value_counts()
        kinds = [int((d.api_type == k).sum()) for k in KINDS]
        assert sum(kinds) == len(d) == n.sum()
        return [len(d), *kinds, int((n == 1).sum()), len(n)]
    return count


def input_counts(w, l):
    d = R3[w, "t3", l]
    return [len(d), int(d.has_inputs.sum()), int((~d.has_inputs).sum()),
            *[int((d.api_type.eq(k) & d.has_inputs.eq(h)).sum()) for k in KINDS for h in (True, False)]]


# The all-libraries numbers go first; their formulas point at the per-library tables below.
I_HEADS = ["correct in all 3 runs", "has inputs", "no inputs", *[f"{k}: {h}" for k in KINDS for h in ("has inputs", "no inputs")]]
base, tot = [(t, tname, w) for t, tname, _ in EM_TASKS for w in WHO], {}
base_top = 5
in_top = base_top + len(base) + 4
top = in_top + len(WHO) + 4
for t, tname, rdef in EM_TASKS:
    tot[t], top = count_table(ws, top, f"{tname}  ·  by library  (right = {rdef})", C_HEADS, answer_counts(t))
tot["in"], top = count_table(ws, top, "SR  ·  by library: does the right answer have inputs?", I_HEADS, input_counts)
table(ws, base_top, 1, "Correct in ALL 3 runs (all 3 libraries)", [f"{n} · {w}" for _, n, w in base], ["questions asked", *C_HEADS],
      [[sum(len(EM[MODELS[0][0], "run1", t, l]) for l in LIBS), *[f"={ref(tot[t][w], 2 + j)}" for j in range(len(C_HEADS))]] for t, _, w in base],
      "#,##0")
table(ws, in_top, 1, "SR: does the right answer have inputs?  (no inputs = empty brackets, only self / cls, or an attribute)",
      [f"SR · {w}" for w in WHO], I_HEADS, [[f"={ref(tot['in'][w], 2 + j)}" for j in range(len(I_HEADS))] for w in WHO], "#,##0")

# --- The paper's measurements, for our models ------------------------------------------------------------------------
# stable / evolving: the groups the paper's own code uses (seus.py). stable = constant functions, always. evolving:
#   API-C and API-I = version_specific (a sig_changed function keeps its name, so the right answer never changes)
#   SR              = sig_changed + version_specific
# Checked on the paper's Qwen3.5 35B files: these rules give its published numbers exactly.
EVOLVING = {"t1": ["version_specific"], "t2": ["version_specific"], "t3": ["sig_changed", "version_specific"]}
OUR = [m for m, _, _ in MODELS]


def asked_load(t, lib):
    """One row per question asked: kind of function, version (2.0.0 -> 2.0), stable / evolving. Every model and run was asked the same."""
    d = pd.read_parquet(grade_file(MODELS[0][1], "run1", t, lib)).set_index("sample_id")
    if t == "t1":
        d = d[d.t1_L2_raw.notna()]
    answer = d["api_norm" if t == "t1" else "api"]
    if t == "t3":                     # the same answer rule as right3()
        answer = answer + d.gt_signature.map(lambda s: "(" + ", ".join(sorted(input_names(s))) + ")")
    return pd.DataFrame({"kind": d.api_type, "version": d["lib_version" if t == "t1" else "version"].map(lambda v: ".".join(str(v).split(".")[:2])),
                         "evolving": d.api_type.isin(EVOLVING[t]), "stable": d.api_type == "constant", "answer": answer})


FULL = {(t, l): asked_load(t, l) for t, _, _ in EM_TASKS for l in LIBS}


def extra_columns(ws, r0, n, col, heads, formulas, fmts):
    """Formula columns next to a table: heads[k] goes in column col + k; formulas[k](row) gives the Excel formula."""
    for k, h in enumerate(heads):
        c = ws.cell(r0 - 1, col + k, h)
        c.font, c.fill, c.alignment = BOLD, HEAD_FILL, Alignment(horizontal="center", wrap_text=True)
        for r in range(r0, r0 + n):
            c = ws.cell(r, col + k, formulas[k](r))
            c.number_format = fmts[k]
            if (r - r0) % 4 == 0:
                c.font, c.fill = BOLD, TOTAL_FILL


def notes(ws, lines):
    for i, x in enumerate(lines, 1):
        ws.cell(i, 1, x).font = NOTE


# Tab: Stable vs evolving
ws = wb.create_sheet("Stable vs evolving", 2)
ws.column_dimensions["A"].width = 32
notes(ws, ["stable = functions that never changed (constant). evolving = functions that changed between versions: for API-C and API-I the "
           "version_specific ones, for SR the sig_changed + version_specific ones (the paper's own groups).",
           "Why sig_changed isn't evolving in API-C and API-I: its inputs changed but its name didn't, and those tasks only ask for the name.",
           "gap = stable % minus evolving %, in points. kept = evolving % / stable % (the paper calls it retention)."])
sum_top, top = 5, 31
tot = {}


def stable_counts(t):
    def count(w, l):
        a = FULL[t, l]
        right = a.index.isin(R3[w, t, l].index)
        groups = [a.stable, a.evolving] + ([a.kind == "sig_changed"] if t != "t3" else [])
        return [int(x) for g in groups for x in (g.sum(), (g & right).sum())]
    return count


for t, tname, rdef in EM_TASKS:
    heads = ["stable: asked", "stable: correct", "evolving: asked", "evolving: correct"]
    heads += ["sig_changed (neither group): asked", "sig_changed: correct"] if t != "t3" else []
    tot[t], nxt = count_table(ws, top, f"{tname} · correct in ALL 3 runs", heads, stable_counts(t))
    c = 2 + len(heads)
    S_, E_ = COL(c), COL(c + 1)
    extra_columns(ws, top + 2, 4 * len(WHO), c, ["stable %", "evolving %", "gap (points)", "kept"],
                  [lambda r: f"=C{r}/B{r}", lambda r: f"=E{r}/D{r}", lambda r: f"=({S_}{r}-{E_}{r})*100",
                   lambda r: f'=IF({S_}{r}=0,"",{E_}{r}/{S_}{r})'], [PCT, PCT, "0.0", "0%"])
    tot[t, "col"] = c
    top = nxt
rows = [(t, tname, m) for t, tname, _ in EM_TASKS for m in OUR]
s0, _ = table(ws, sum_top, 1, "At a glance: % correct in all 3 runs, all 3 libraries", [f"{n} · {m}" for _, n, m in rows],
              ["stable %", "evolving %", "gap (points)", "kept"],
              [[f"={COL(tot[t, 'col'] + k)}{tot[t][m]}" for k in range(4)] for t, _, m in rows])
for r in range(s0, s0 + len(rows)):
    for j, f in enumerate([PCT, PCT, "0.0", "0%"], 2):
        ws.cell(r, j).number_format = f
ch = BarChart()
ch.type, ch.grouping, ch.gapWidth = "col", "clustered", 60
ch.title = "Stable vs evolving: % correct in all 3 runs"
ch.add_data(Reference(ws, min_col=2, max_col=3, min_row=s0 - 1, max_row=s0 + len(rows) - 1), titles_from_data=True)
ch.set_categories(Reference(ws, min_col=1, min_row=s0, max_row=s0 + len(rows) - 1))
color_chart(ch, ["2A78D6", "EB6834"])
pct_axis(ch, 0.6)
finish(ch, 12, 26)
ws.add_chart(ch, f"G{sum_top}")


kinds_rows, vals = [], []
for t, tname, _ in EM_TASKS:
    for l in LIBS:
        d = pd.read_parquet(grade_file(MODELS[0][1], "run1", t, l))
        d = d[d.t1_L2_raw.notna()] if t == "t1" else d
        f = d.drop_duplicates("api_norm" if t == "t1" else "api")
        kinds_rows.append(f"{tname} · {l}")
        vals.append([len(d), *[int((d.api_type == k).sum()) for k in KINDS], len(f), *[int((f.api_type == k).sum()) for k in KINDS]])
table(ws, top, 1, "What was asked: questions and different functions", kinds_rows,
      ["questions", *[f"questions: {k}" for k in KINDS], "functions", *[f"functions: {k}" for k in KINDS]], vals, "#,##0")

# Tab: By version. The paper's main picture: stable stays flat, evolving drops in newer versions. Does it for ours?
CUTOFFS = [("Llama 3.1 8B", (2023, 12)), ("Gemma 4 12B", (2025, 1))]   # Qwen3.5-9B: cutoff not stated
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def after_cutoff(lib, v):
    mon, yr = RELEASED[lib][v].split()
    ym = (int(yr), MONTHS.index(mon) + 1)
    return ", ".join(f"{m} (same month)" if ym == c else m for m, c in CUTOFFS if ym >= c and m in OUR)


ws = wb.create_sheet("By version", 3)
ws.column_dimensions["A"].width = 14
notes(ws, ["Only questions right in ALL 3 runs: how many, and the % of the questions asked, for each library version, stable and evolving apart. "
           "In the charts: solid line = evolving, dashed = stable.",
           "Watch the number of evolving questions: with only a few, one answer moves the % a lot (numpy 2.0 in API-C).",
           "'after the cutoff of' = that version came out after the model's training data ends (Qwen's cutoff isn't published)."])
top = 5
for t, tname, _ in EM_TASKS:
    for l in LIBS:
        vers = list(RELEASED[l])
        a, GR = FULL[t, l], ("stable", "evolving")
        num = lambda d, g: d[d[g]].groupby("version").size()
        cols = [num(a, g) for g in GR] + [num(a[a.index.isin(R3[m, t, l].index)], g) for m in OUR for g in GR]
        n, P = 2 * len(OUR), 6 + 2 * len(OUR)          # P = first % column
        r0, _ = table(ws, top, 1, f"{tname} · {l}", vers, ["released", "after the cutoff of", "stable: asked", "evolving: asked"]
                      + [f"{m} {g}: correct" for m in OUR for g in GR] + [f"{m} {g} %" for m in OUR for g in GR],
                      [[RELEASED[l][v], after_cutoff(l, v), *[int(c.get(v, 0)) for c in cols]]
                       + [f'={COL(6 + k)}{top + 2 + i}/{"DE"[k % 2]}{top + 2 + i}' if cols[k % 2].get(v, 0) else None for k in range(n)]
                       for i, v in enumerate(vers)])
        for row in ws.iter_rows(min_row=r0, max_row=r0 + len(vers) - 1, min_col=P, max_col=P + n - 1):
            for c in row:
                c.number_format = PCT
        ch = LineChart()
        ch.title = f"{tname} · {l}: % correct in all 3 runs, by version"
        ch.add_data(Reference(ws, min_col=P, max_col=P + n - 1, min_row=r0 - 1, max_row=r0 + len(vers) - 1), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=r0, max_row=r0 + len(vers) - 1))
        for k, s_ in enumerate(ch.series):
            s_.graphicalProperties.line.solidFill = MODEL_COLORS[k // 2]
            s_.graphicalProperties.line.width = 22000
            s_.graphicalProperties.line.dashStyle = "dash" if k % 2 == 0 else "solid"
            s_.smooth = False
        pct_axis(ch, 0.8)
        finish(ch, 8, 20)
        ws.add_chart(ch, f"{COL(P + n + 1)}{top}")
        top += 18

# Tab: Types of answers = what kind of function the correct answers are about (only questions right in all 3 runs)
ws = wb.create_sheet("Types of answers", 4)
ws.column_dimensions["A"].width = 32
notes(ws, ["Only questions answered right in ALL 3 runs, split by the type of function. 'All 3 models' = right in all 3 runs of every model.",
           "constant = never changed (stable) · sig_changed = its inputs changed in some version · version_specific = only exists in some versions.",
           "'Questions asked' = the whole test, to compare with: if a type's % is lower for a model than for the questions asked, the model is "
           "weaker on that type."])
ASKED = "Questions asked"


def type_counts(t):
    def count(w, l):
        k = FULL[t, l].kind if w == ASKED else R3[w, t, l].api_type
        c = [int((k == x).sum()) for x in KINDS]
        assert sum(c) == len(k)
        return [len(k), *c]
    return count


top = 5
for t, tname, rdef in EM_TASKS:
    _, nxt = count_table(ws, top, f"{tname} · correct in ALL 3 runs (right = {rdef})", ["total", *KINDS], type_counts(t), [*WHO, ASKED])
    extra_columns(ws, top + 2, 4 * (len(WHO) + 1), 6, [f"{k} % of total" for k in KINDS],
                  [lambda r, c=c: f"={c}{r}/B{r}" for c in "CDE"], [PCT] * 3)
    top = nxt

# Tab: SEUS = the paper's single score per model, made by the paper's seus.py for each run (seus_*.csv)
ws = wb.create_sheet("SEUS", 5)
ws.column_dimensions["A"].width = 32
notes(ws, ["SEUS = the paper's single score for how well a model understands library changes (0-100, higher = better). Made by the paper's own code; "
           "average of the 3 runs.",
           "Balanced = stable and evolving combined (only high when both are high). SEUS = balanced - stability penalty (evolving score jumps around between "
           "versions) - anachronism penalty (answers from the wrong version).",
           "Ours uses 3 of the paper's 4 tests (no API-C L3), so it can't be put next to the SEUS numbers in the paper. Its SR anachronism penalty "
           "also counts answers that fit the asked version just as well as another one."])
SEUS = [("seus", "SEUS"), ("static_score", "stable"), ("evolving_score", "evolving"), ("evolution_retention", "kept (evolving / stable)"),
        ("balanced_mean", "balanced"), ("version_stability_penalty", "stability penalty"), ("temporal_confusion_penalty", "anachronism penalty")]


def seus_mean(folder, name, keys):
    """The average of the 3 runs' seus_<name>.csv."""
    return pd.concat([pd.read_csv(f"out/{folder}/{r}/seus_{name}.csv") for r in RUNS]).groupby(keys).mean(numeric_only=True)


def seus_table(top, title, rows, vals):
    r0, _ = table(ws, top, 1, title, rows, [n for _, n in SEUS], vals, "0.0")
    for r in range(r0, r0 + len(rows)):
        ws.cell(r, 5).number_format = "0%"
    return r0 + len(rows) + 2


top = seus_table(5, "Each model", OUR, [[float(seus_mean(f, "model_scores", "model_tag").iloc[0][k]) for k, _ in SEUS] for _, f, _ in MODELS])
for m, f, _ in MODELS:
    s = seus_mean(f, "library_task_scores", ["task", "library"])
    pairs = [(code, tname, l) for code, (_, tname, _) in zip(["T1-L2", "T2", "T3"], EM_TASKS) for l in LIBS]
    assert len(s) == len(pairs)
    top = seus_table(top, f"{m}: each task and library", [f"{n} · {l}" for _, n, l in pairs],
                     [[float(s.loc[(c, l)]["seus_library_task" if k == "seus" else k]) for k, _ in SEUS] for c, _, l in pairs])

# --- Tab "Unique answers": the correct answers counted as DIFFERENT ANSWERS, not as questions -------------------------
# The same answer is asked many times: the same function at up to 10 versions (all tasks) and, in API-C, up to 3 pieces of
# code per version. So 8,776 correct API-C questions are only 1,854 different answers. This tab counts answers.
# Only questions right in ALL 3 runs. answer = the function (API-C, API-I) or the function + its input names (SR).
ws = wb.create_sheet("Unique answers", 2)
ws.column_dimensions["A"].width = 34
notes(ws, ["Only questions right in ALL 3 runs, counted as DIFFERENT ANSWERS instead of questions. answer = the function (API-C, API-I); "
           "for SR the function with its input names (a new input = a new answer). 'All 3 models' = questions right in all 9 runs.",
           "Why there are far fewer answers than questions: the test asks the same function at up to 10 versions, and API-C asks up to 3 "
           "different pieces of code for each version. The tables below split that up.",
           "unique answer = right on exactly one question. kind = constant (never changed) / sig_changed (inputs changed) / "
           "version_specific (only in some versions)."])
ANS = [*WHO, ASKED]


def right_rows(w, t, l):
    """The questions (rows of FULL) that w got right in all 3 runs; ASKED = every question asked."""
    a = FULL[t, l]
    return a if w == ASKED else a[a.index.isin(R3[w, t, l].index)]


def kind_of(d):
    """One kind per answer (a function has one kind)."""
    return d.drop_duplicates("answer").set_index("answer").kind


# Table 1: questions -> different (answer, version) -> different answers, each by kind
U_HEADS = ["correct questions", "different answer + version", "different answers", *[f"answers: {k}" for k in KINDS],
           "unique answers (right on only 1 question)", *[f"unique: {k}" for k in KINDS], "answers right on 2+ questions"]


def unique_counts(t):
    def count(w, l):
        d = right_rows(w, t, l)
        n, kind = d.answer.value_counts(), kind_of(d)
        once = kind.loc[n[n == 1].index]
        return [len(d), len(d.drop_duplicates(["answer", "version"])), len(n), *[int((kind == k).sum()) for k in KINDS],
                int(len(once)), *[int((once == k).sum()) for k in KINDS], int((n > 1).sum())]
    return count


def per_kind_table(ws, top, title, heads, count):
    """Rows: for each of ANS, 'all kinds' (formula: the 3 kinds added up), then each kind. All 3 libraries together.
    count(w, kind) gives one row of numbers. Returns {w: its 'all kinds' row} and the next free row."""
    rows = [f"{w} · {k}" for w in ANS for k in ["all kinds", *KINDS]]
    vals = [[None] * len(heads) if k is None else count(w, k) for w in ANS for k in [None, *KINDS]]
    r0, c0 = table(ws, top, 1, title, rows, heads, vals, "#,##0")
    tot = {}
    for i, w in enumerate(ANS):
        r = tot[w] = r0 + 4 * i
        for j in range(len(heads)):
            c = ws.cell(r, c0 + j, f"=SUM({ref(r + 1, c0 + j)}:{ref(r + 3, c0 + j)})")
            c.font, c.number_format = BOLD, "#,##0"
        for j in range(len(heads) + 1):
            ws.cell(r, 1 + j).fill = TOTAL_FILL
    return tot, r0 + len(rows) + 2


def versions_right(t, w):
    """Per answer (all 3 libraries): how many versions it was asked at, and right at."""
    asked = pd.concat([FULL[t, l] for l in LIBS])
    right = pd.concat([right_rows(w, t, l) for l in LIBS])
    vr = right.groupby("answer").version.nunique()
    va = asked.groupby("answer").version.nunique().loc[vr.index]
    return vr, va, kind_of(right)


glance_top = 5
top = glance_top + 3 * len(ANS) + 5
glance = {}
for t, tname, rdef in EM_TASKS:
    ws.cell(top, 1, f"{tname}  (right = {rdef})").font = TITLE
    tot1, top = count_table(ws, top + 1, f"{tname} · 1. From correct questions to different answers, by library", U_HEADS,
                            unique_counts(t), ANS)
    extra_columns(ws, top - 4 * len(ANS) - 2, 4 * len(ANS), 2 + len(U_HEADS), ["questions per answer", "unique % of answers"],
                  [lambda r: f'=IF(D{r}=0,"",B{r}/D{r})', lambda r: f'=IF(D{r}=0,"",H{r}/D{r})'], ["0.0", PCT])

    # 2. at how many versions was each answer right
    def by_nver(w, k):
        if w == ASKED:
            a = pd.concat([FULL[t, l] for l in LIBS])
            nv, kind = a.groupby("answer").version.nunique(), kind_of(a)
        else:
            nv, _, kind = versions_right(t, w)
        nv = nv[kind.loc[nv.index] == k]
        return [int((nv == v).sum()) for v in range(1, 11)]
    tot2, top = per_kind_table(ws, top, f"{tname} · 2. Why answers repeat: at how many different versions was the answer right? "
                               "(questions asked: at how many versions it was asked)", [f"{v} version{'s' * (v > 1)}" for v in range(1, 11)], by_nver)

    # 3. right at every version it was asked at, or only some
    def every(w, k):
        vr, va, kind = versions_right(t, w)
        sel = kind.loc[vr.index] == k
        vr, va = vr[sel], va[sel]
        return [len(vr), int((va == 1).sum()), int((va > 1).sum()), int(((va > 1) & (vr == va)).sum()), int((vr < va).sum())]
    ANS_SAVE = ANS
    ANS = WHO                                     # 'questions asked' has nothing to be right or wrong here
    tot3, top = per_kind_table(ws, top, f"{tname} · 3. Was the answer right at EVERY version it was asked at, or only some?",
                               ["different answers right", "asked at only 1 version", "asked at 2+ versions",
                                "2+ versions: right at ALL of them", "right at only SOME of its versions"], every)
    extra_columns(ws, top - 4 * len(ANS) - 2, 4 * len(ANS), 7, ["% right at all (of 2+ versions)"],
                  [lambda r: f'=IF(D{r}=0,"",E{r}/D{r})'], [PCT])
    ANS = ANS_SAVE

    # 3b. API-C only: the same function and version asked with up to 3 pieces of code
    if t == "t1":
        def ways(w, k):
            d = pd.concat([right_rows(w, t, l) for l in LIBS])
            d = d[d.kind == k]
            per = d.groupby(["answer", "version"]).size()
            return [len(per), *[int((per == n).sum()) for n in (1, 2, 3)]]
        _, top = per_kind_table(ws, top, "API-C L2 · 3b. Asked in different ways: for each answer + version, how many of its pieces of "
                                "code (up to 3) were right", ["answer + version", "1 piece of code", "2 pieces", "3 pieces"], ways)
    glance[t] = tot1, tot3

    # 4. by version
    vrows, vvals = [], []
    for l in LIBS:
        for v in RELEASED[l]:
            asked = FULL[t, l][FULL[t, l].version == v]
            row = [RELEASED[l][v], asked.answer.nunique()]
            for w in WHO:
                d = right_rows(w, t, l)
                only = d.groupby("answer").version.nunique()
                here = d[d.version == v]
                k = kind_of(here)
                row += [here.answer.nunique(), *[int((k == x).sum()) for x in KINDS],
                        int((only.loc[here.answer.unique()] == 1).sum()) if len(here) else 0]
            vrows.append(f"{l} {v}")
            vvals.append(row)
    vh = ["released", "different answers asked"] + [f"{w}: {x}" for w in WHO for x in
                                                    ["answers right", *KINDS, "right ONLY at this version"]]
    r0, _ = table(ws, top, 1, f"{tname} · 4. By version: different answers right at each version", vrows, vh, vvals, "#,##0")
    pc = 2 + len(vh)
    extra_columns(ws, r0, len(vrows), pc, [f"{w}: % of answers asked" for w in WHO],
                  [lambda r, j=j: f'=IF(C{r}=0,"",{COL(4 + 5 * j)}{r}/C{r})' for j in range(len(WHO))], [PCT] * len(WHO))
    for r in range(r0, r0 + len(vrows)):          # undo the every-4th-row shading extra_columns does
        for j in range(len(WHO)):
            ws.cell(r, pc + j).font, ws.cell(r, pc + j).fill = Font(name=ARIAL), PatternFill()
    ch = LineChart()
    ch.title = f"{tname}: % of the answers asked at that version that were right in all 3 runs"
    for j in range(len(WHO)):
        ch.add_data(Reference(ws, min_col=pc + j, min_row=r0 - 1, max_row=r0 + len(vrows) - 1), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=r0, max_row=r0 + len(vrows) - 1))
    for k, s_ in enumerate(ch.series):
        s_.graphicalProperties.line.solidFill = (MODEL_COLORS + ["3A3A38"])[k]
        s_.graphicalProperties.line.width = 22000
        s_.smooth = False
    pct_axis(ch, 0.8)
    finish(ch, 9, 28)
    ws.add_chart(ch, f"{COL(pc + len(WHO) + 1)}{top}")
    top = r0 + len(vrows) + 3

    # 5. which model got which answers
    rows5, vals5 = [], []
    for l in LIBS:
        asked = set(FULL[t, l].answer)
        got = {m: set(R3[m, t, l].answer) for m in OUR}
        n = {a: sum(a in got[m] for m in OUR) for a in asked}
        rows5.append(l)
        vals5.append([len(asked), sum(x == 3 for x in n.values()), sum(x == 2 for x in n.values()),
                      *[len(got[m] - set().union(*[got[o] for o in OUR if o != m])) for m in OUR], sum(x == 0 for x in n.values())])
    r0, c0 = table(ws, top, 1, f"{tname} · 5. Which model got which answers (an answer counts for a model if it got at least one of "
                   "its questions right in all 3 runs)", [*rows5, "all 3 libraries"],
                   ["different answers asked", "right by all 3 models", "right by exactly 2", *[f"right ONLY by {m}" for m in OUR],
                    "right by none"], vals5 + [[None] * (4 + len(OUR))], "#,##0")
    for j in range(4 + len(OUR)):
        c = ws.cell(r0 + 3, c0 + j, f"=SUM({ref(r0, c0 + j)}:{ref(r0 + 2, c0 + j)})")
        c.font, c.number_format = BOLD, "#,##0"
    top = r0 + 6

# At a glance (top of the tab): every number points at the 'all 3 libraries' / 'all kinds' rows above
g_rows, g_vals = [], []
for t, tname, _ in EM_TASKS:
    tot1, tot3 = glance[t]
    for w in ANS:
        g_rows.append(f"{tname} · {w}")
        r1 = tot1[w]
        row = [f"=B{r1}", f"=C{r1}", f"=D{r1}", f"=H{r1}", f'=IF(D{r1}=0,"",H{r1}/D{r1})', f'=IF(D{r1}=0,"",B{r1}/D{r1})']
        row += [f'=IF(D{tot3[w]}=0,"",E{tot3[w]}/D{tot3[w]})' if w in tot3 else None]
        g_vals.append(row)
g0, _ = table(ws, glance_top, 1, "At a glance (all 3 libraries)", g_rows,
              ["correct questions", "different answer + version", "different answers", "unique answers", "unique % of answers",
               "questions per answer", "answers asked at 2+ versions: % right at ALL of them"], g_vals, "#,##0")
for r in range(g0, g0 + len(g_rows)):
    ws.cell(r, 6).number_format, ws.cell(r, 7).number_format, ws.cell(r, 8).number_format = PCT, "0.0", PCT

# Tab order
ORDER = ["Read me", "Correct answers", "Unique answers", "EM overall", *[n for _, n, _ in EM_TASKS], "Stable vs evolving", "By version", "Types of answers", "SEUS"]
wb._sheets.sort(key=lambda w: ORDER.index(w.title))

# --- Widths, fonts, save ---------------------------------------------------------------------------------------
for w in wb.worksheets[1:]:
    for j in range(2, 18):
        w.column_dimensions[COL(j)].width = 14 if w.title in ("EM overall", "API-C L2", "API-I", "SR") else 17
    w.freeze_panes = "B2"
wb["By version"].column_dimensions["C"].width = 40
for w in wb.worksheets:
    font_all(w)
wb.calculation.fullCalcOnLoad = True
wb.save(OUT)
print("wrote", OUT, "· models:", ", ".join(m for m, _, _ in MODELS))
