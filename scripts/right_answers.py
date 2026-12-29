"""Written by us (not part of the paper's code).

WHAT THIS DOES: makes right_answers_all_3_models.xlsx (at the top of the project). It has the questions all 3 models got
right in all 3 runs (9 right answers out of 9), then the questions each single model got right in all 3 runs. It shows for each one: the exact text sent to the model,
the right answer, the model's exact reply, and what changed in every past and future version of the library.

    uv run --with openpyxl python scripts/right_answers.py

Tabs: "One question" (type a number, see that question as one page), torch / numpy / scipy (right for all 3 models, one
question per row), "Qwen torch" ... "Llama scipy" (right for that model, the same columns with only its replies), "Read me".

It reads:
  out/<model>/all_3_runs_right/     which questions were right (made by all_runs_right.py; run that first)
  out/<model>/run1..3/<lib>/eval_sent_received_*.jsonl     the exact text sent and received. It stops if the 9 runs
                                    were not all sent exactly the same text.
  out/benchmark_db/<lib>/           the paper's data: each function's inputs and documentation in every version
"""
import difflib
import json
import re
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as COL
from openpyxl.worksheet.datavalidation import DataValidation

from all_runs_right import LIBS, RELEASED, history, input_list, input_names, inputs_text, version_steps

OUT = "right_answers_all_3_models.xlsx"
MODELS = {"Qwen3.5-9B": "qwen3.5-9b", "Gemma 4 12B": "gemma-4-12b-it", "Llama 3.1 8B": "llama-3.1-8b-instruct"}
SHORT = ["Qwen", "Gemma", "Llama"]      # the same order as MODELS (tab names)
ALL = "all 3 models"
RUNS = ["run1", "run2", "run3"]
TASKS = {"t1": "API-C L2 (fill in the blank in real code)", "t2": "API-I (name the function from its description)",
         "t3": "SR (write the function's inputs)"}
DOC_MAX = 1000          # longest piece of documentation text shown per version
COLORS = [("ADDED", "C6E7C8", "green: the function was ADDED in this version"),
          ("REMOVED", "F4B9B5", "red: the function was REMOVED in this version"),
          ("inputs ", "FBD09A", "orange: inputs were added or removed in this version"),
          ("same inputs, written", "FFF3B8", "yellow: same inputs, written differently (type hints, default values, order, or the / and * marks)"),
          ("not in the library", "D9D9D9", "gray: the function is not in this version"),
          ("unknown", "EFEFEF", "light gray: unknown (the docs and the real library disagree, so the paper left it blank)")]
fill = lambda c: PatternFill("solid", fgColor=c)
BLUE, HEAD = "BDD7F5", "DDE5F0"
FONT, BOLD = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
TITLE, MONO = Font(name="Arial", size=14, bold=True), Font(name="Menlo", size=9)
TOP = Alignment(wrap_text=True, vertical="top")
LINE = Border(*[Side(style="thin", color="BFBFBF")] * 4)


def doc_sentences(text):
    """The documentation as a list of sentences, without its code examples (so moved line breaks don't count as changes)."""
    text = re.split(r"\n\s*Examples?:?:?\s*\n", text)[0]
    text = re.sub(r"\n\s*-{3,}\s*\n", ": ", text)                       # a heading underlined with ----- : keep the word only
    return [x for part in re.split(r"\n\s*\n", text) for x in re.split(r"(?<=\.)\s+", " ".join(part.split()))]


def doc_change(old, new):
    """The sentences added to / removed from the documentation, as text ("" = the same)."""
    a, b = doc_sentences(old), doc_sentences(new)
    gone, add = [], []
    for op, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            gone += a[i:j]
            add += b[k:m]
    cut = lambda x: x if len(x) <= DOC_MAX else x[:DOC_MAX] + " ... (cut)"
    return "\n".join(f"{label}: {cut(' '.join(x))}" for label, x in (("Docs, new text", add), ("Docs, text taken out", gone))
                     if " ".join(x).strip())


def history_cells(lib, api, asked, versions, exists, sigs, steps, doc_changes):
    """One text per version: what changed, how it differs from the asked version, its inputs, what the docs changed."""
    e, s = exists.get(api, {}), sigs.get(api, {})
    nm = lambda v: set().union(*[input_names(x) for x in s.get(v, [])])
    cells = []
    for i, v in enumerate(versions):
        parts = [steps[v][0]]
        if v == asked:
            parts.append("THIS IS THE VERSION IN THE QUESTION")
        elif e.get(v) is True and s.get(v) and s.get(asked):
            extra, less = sorted(nm(v) - nm(asked)), sorted(nm(asked) - nm(v))
            diff = " and ".join(x for x in [extra and "also has " + ", ".join(extra),
                                            less and "doesn't have " + ", ".join(less)] if x)
            same = "exactly the same" if inputs_text(s[v]) == inputs_text(s[asked]) else "same inputs, written differently"
            when = "PAST" if i < versions.index(asked) else "FUTURE"
            parts.append(f"{when}, compared with {asked}: {diff or same}")
        if e.get(v) is True:
            parts.append("Inputs: " + (inputs_text(s.get(v, [])) or "not in the data"))
            parts.append(doc_changes.get(v, ""))
        cells.append("\n".join(x for x in parts if x))
    return cells


def load(lib):
    """Every question at least one model got right in all 3 runs. Returns (column names, rows, which): which[i] = the
    models that got rows[i] right in all 3 runs."""
    versions, exists, sigs = history(lib)
    docs = pd.read_parquet(f"out/benchmark_db/{lib}/api_dictionary.parquet").set_index("api").doc_versions.map(json.loads)
    per_api, cells, rows, which = {}, {}, [], []
    for t, task in TASKS.items():
        right = {m: pd.read_parquet(f"out/{f}/all_3_runs_right/{lib}/all_3_runs_right_{t}_spark_{f}_{lib}.parquet")
                 for m, f in MODELS.items()}
        ids = {k: set(d.sample_id) for k, d in zip(SHORT, right.values())}
        keep = set.union(*ids.values())
        sent, replies = {}, {}
        for m, f in MODELS.items():
            for run in RUNS:
                with open(f"out/{f}/{run}/{lib}/eval_sent_received_{t}_spark_{f}_{lib}.jsonl") as fh:
                    for x in map(json.loads, fh):
                        if x["sample_id"] in keep:
                            messages = [sys.intern(y["content"]) for y in x["request"]["messages"]]
                            assert sent.setdefault(x["sample_id"], messages) == messages, "the runs were sent different text"
                            replies.setdefault((x["sample_id"], m), []).append(x["received_raw"])
        d = pd.concat(right.values()).drop_duplicates("sample_id").rename(columns={"api_norm": "api"})
        for r in sorted(d.itertuples(), key=lambda r: (r.api, versions.index(r.asked_version))):
            api, v = r.api, r.asked_version
            if api not in per_api:
                doc, changes, last = docs.get(api, {}), {}, None
                for x in versions:
                    if doc.get(x):
                        changes[x] = doc_change(doc[last], doc[x]) if last else ""
                        last = x
                per_api[api] = version_steps(api, versions, exists, sigs), changes
            steps, doc_changes = per_api[api]
            if (api, v) not in cells:
                cells[api, v] = history_cells(lib, api, v, versions, exists, sigs, steps, doc_changes)
            answer = r.gt_signature if t == "t3" else api.split(".")[-1]
            given = []
            for m in MODELS:
                x = replies[r.sample_id, m]
                assert len(x) == 3
                given.append(x[0] if len(set(x)) == 1 else "\n".join(f"{n}: {y}" for n, y in zip(RUNS, x)))
            still = r.same_inputs_in_versions if t == "t3" else r.exists_in_versions
            changed = [f"{x}: {what}" for x, (what, c) in steps.items() if c]
            which.append({k for k in SHORT if r.sample_id in ids[k]})
            rows.append([None, task, api, r.api_type, f"{lib} {v} ({RELEASED[lib][v]})", sent[r.sample_id][3], answer,
                         *given, r.target if t == "t1" else "", " ".join(still.split()).replace(" ", ", "), len(changed),
                         "\n".join(changed) or "nothing",
                         *cells[api, v], *sent[r.sample_id][:3],
                         r.repo_url if t == "t1" else "", r.sample_id])
    heads = ["number", "task", "function", "kind", "version in the question", "THE QUESTION (exact text sent)",
             "right answer", *[f"{m}'s reply" for m in MODELS], "the real line of code (API-C)",
             "versions where the same answer is right", "number of changes", "everything that changed",
             *[f"{v} ({RELEASED[lib][v]})" for v in versions], "sent before the question, 1: the rules",
             "sent before the question, 2: practice question", "sent before the question, 3: practice answer",
             "where the code is from (API-C)", "sample_id"]
    return heads, rows, which


def put(ws, r, c, value, font=FONT, color=None):
    """Write a cell as plain text (a reply that starts with "=" must not turn into an Excel formula)."""
    cell = ws.cell(r, c)
    if isinstance(value, str):
        cell.value = ILLEGAL_CHARACTERS_RE.sub("", value)
        cell.data_type = "s"
    else:
        cell.value = value
    cell.font, cell.alignment = font, TOP
    if color:
        cell.fill = fill(color)
    return cell


def question_tab(who, lib):
    """One tab with one question per row, numbered from 1. who = ALL, or one model (then only its reply column is kept)."""
    heads, rows, which = data[lib]
    drop = [] if who == ALL else [7 + i for i, k in enumerate(SHORT) if k != who]
    fit = lambda row: [x for i, x in enumerate(row) if i not in drop]
    heads = fit(heads)
    rows = [[n] + fit(r)[1:] for n, r in enumerate((r for r, w in zip(rows, which) if (len(w) == 3 if who == ALL else who in w)), 1)]
    first_v, n_v = FIRST_V - len(drop), len(RELEASED[lib])
    counts[who, lib] = (len(rows), len({r[2] for r in rows}), {t: sum(r[1] == t for r in rows) for t in TASKS.values()})
    ws = wb.create_sheet(lib if who == ALL else f"{who} {lib}")
    if who != ALL:
        ws.sheet_properties.tabColor = TAB_COLORS[who]
    for c, h in enumerate(heads, 1):
        put(ws, 1, c, h, BOLD, HEAD)
    ws.row_dimensions[1].height = 45
    for i, row in enumerate(rows, 2):
        ws.row_dimensions[i].height = 130
        asked = row[4].split(" ", 1)[1]
        for c, x in enumerate(row, 1):
            in_history = first_v <= c < first_v + n_v
            color = next((k for start, k, _ in COLORS if x.startswith(start)), None) if in_history else None
            color = BLUE if in_history and heads[c - 1] == asked and not color else color
            cell = put(ws, i, c, x, BOLD if c in (3, 7) else MONO if c == 6 or 8 <= c <= first_v - 4 else FONT, color)
            if in_history and heads[c - 1] == asked:
                cell.border = THICK
    for c, w in enumerate(fit([8, 18, 34, 15, 18, 70, 30, 34, 34, 34, 34, 24, 10, 36] + [44] * n_v + [40, 40, 20, 30, 38]), 1):
        ws.column_dimensions[COL(c)].width = w
    ws.freeze_panes, ws.auto_filter.ref = "D2", ws.dimensions
    return rows


wb = Workbook()
one = wb.active
one.title = "One question"
counts, FIRST_V, THICK = {}, 15, Border(*[Side(style="thick", color="1F5FA8")] * 4)
TAB_COLORS = dict(zip(SHORT, ["2A78D6", "EB6834", "7A5BD0"]))
data = {lib: load(lib) for lib in LIBS}
for who in [ALL, *SHORT]:
    for lib in LIBS:
        rows = question_tab(who, lib)
        if (who, lib) == (ALL, "numpy"):      # the question the page opens with: an SR one whose inputs changed
            example = next(r[0] for r in rows if r[1] == TASKS["t3"] and "inputs added" in r[13])

# --- Tab "One question": type a library and a number, and every cell below looks that question up --------------------
for c, w in zip("ABCD", [85, 2, 26, 110]):
    one.column_dimensions[c].width = w
put(one, 1, 1, "ONE QUESTION AT A TIME", TITLE)
put(one, 2, 1, "Change the 3 yellow boxes to see another question.")
for r, (label, x, choices) in enumerate([("right in all 3 runs for", ALL, [ALL, *SHORT]), ("library", "numpy", LIBS),
                                         ("question number", example, None)], 2):
    put(one, r, 3, label, BOLD)
    put(one, r, 4, x, BOLD, "FFF3B8").alignment = Alignment(horizontal="left")
    if choices:
        dv = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=False)
        one.add_data_validation(dv)
        dv.add(f"D{r}")
TAB = f'"\'"&IF($D$2="{ALL}","",$D$2&" ")&$D$3&"\'!'          # the chosen tab, inside INDIRECT(...)
LESS = f'-2*($D$2<>"{ALL}")'                                  # one model's tab has 2 reply columns less
one["A3"] = (f'="This list has questions 1 to "&COUNT(INDIRECT({TAB}A:A"))&IF(ISNUMBER(MATCH($D$4,INDIRECT({TAB}A:A"),0)),"",'
             '"  <-- THERE IS NO QUESTION WITH THAT NUMBER")')
one["A3"].font = FONT


def look(r, c, col, font=FONT, header=False):
    """A formula that shows column `col` of the chosen question (or that column's header)."""
    row = "1" if header else f'MATCH($D$4,INDIRECT({TAB}A:A"),0)'
    x = f'INDEX(INDIRECT({TAB}A:AZ"),{row},{col})'
    cell = one.cell(r, c, f'=IFERROR(IF({x}="","",{x}),"")')
    cell.font, cell.alignment, cell.border = font, TOP, LINE


# scipy has 9 versions, the others 10, so what comes after the versions sits one column earlier there
after = lambda k: f'{FIRST_V + 10 + k}{LESS}-($D$3="scipy")'
put(one, 5, 1, "EXACTLY WHAT WAS SENT (4 messages, in this order)", BOLD, HEAD)
put(one, 5, 3, "THE ANSWERS", BOLD, HEAD)
put(one, 5, 4, "", BOLD, HEAD)
for label, r0, r1, col in [("1. system: the rules", 6, 8, after(0)), ("2. user: a practice question", 9, 12, after(1)),
                           ("3. assistant: the practice answer", 13, 14, after(2)), ("4. user: THE QUESTION", 15, 26, 6)]:
    put(one, r0, 1, label, BOLD)
    look(r0 + 1, 1, col, MONO)
    if r1 > r0 + 1:
        one.merge_cells(start_row=r0 + 1, end_row=r1, start_column=1, end_column=1)
for r, (label, col, font, h) in enumerate([
        ("task", 2, FONT, 18), ("function", 3, BOLD, 30), ("version in the question", 5, BOLD, 30), ("kind", 4, FONT, 18),
        ("RIGHT ANSWER", 7, BOLD, 48), *[(f"{m} replied", 8 + i, MONO, 48) for i, m in enumerate(MODELS)],
        ("the real line of code (only API-C)", f"11{LESS}", MONO, 30), ("the same answer is right in", f"12{LESS}", FONT, 18)], 6):
    put(one, r, 3, label, BOLD).border = LINE
    look(r, 4, col, font)
    one.row_dimensions[r].height = h
for i, (m, k) in enumerate(zip(MODELS, SHORT)):      # one model chosen: only its reply, the other two lines stay empty
    show = f'OR($D$2="{ALL}",$D$2="{k}")'
    one.cell(11 + i, 3).value = f'=IF({show},"{m} replied","")'
    look(11 + i, 4, f'IF($D$2="{ALL}",{8 + i},8)', MONO)
    one.cell(11 + i, 4).value = f'=IF({show},{one.cell(11 + i, 4).value[1:]},"")'
put(one, 16, 3, "EVERY VERSION", BOLD, HEAD)
put(one, 16, 4, "oldest first: what changed, the difference from the version in the question, the inputs, what the docs say", BOLD, HEAD)
for k in range(10):
    r = 17 + k
    one.row_dimensions[r].height = 90
    in_lib = f'OR($D$3<>"scipy",{k}<9)'
    for c, header in ((3, True), (4, False)):
        look(r, c, f"{FIRST_V + k}{LESS}", BOLD if header else FONT, header)
        one.cell(r, c).value = f'=IF({in_lib},{one.cell(r, c).value[1:]},"")'
for start, color, _ in COLORS:
    one.conditional_formatting.add("D17:D26", FormulaRule(formula=[f'LEFT($D17,{len(start)})="{start}"'], fill=PatternFill(bgColor=color, fill_type="solid")))
one.conditional_formatting.add("C17:C26", FormulaRule(formula=['ISNUMBER(SEARCH("THIS IS THE VERSION",$D17))'],
                                                      fill=PatternFill(bgColor=BLUE, fill_type="solid")))
one.freeze_panes = "A5"

def line(who, lib):
    n, f, by = counts[who, lib]
    return f"{lib}: {n:,} questions about {f:,} different functions (" + ", ".join(f"{t.split(' (')[0]} {k:,}" for t, k in by.items()) + ")"


# --- Tabs "Version changes" and "Changes vs right answers": how every library changed, version by version ---------------
# From the paper's tables (api_comp_matrix: does the function exist; sign_comp_matrix: its signature), for EVERY function
# in the data, not only the ones in the test. Same rules as the version columns: version_steps() in all_runs_right.py.
CUTOFF = {"Llama 3.1 8B": (2023, 12), "Gemma 4 12B": (2025, 1)}
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
STEP_KINDS = [("ADDED", "ADDED"), ("REMOVED", "REMOVED"), ("inputs ", "inputs added or removed"),
              ("same inputs", "same inputs, written differently"), ("no change", "no change"),
              ("exists, no signature", "exists, no signature to compare"), ("not in the library", "not in the library"),
              ("unknown", "unknown (docs and import disagree)"), ("oldest version", "oldest version in the data"),
              ("the versions before", "versions before unknown")]
TASK_OF = {"t1": "API-C L2", "t2": "API-I", "t3": "SR"}


def step_kind(text):
    return next(name for start, name in STEP_KINDS if text.startswith(start))


def cutoff_note(lib, v):
    mon, yr = RELEASED[lib][v].split()
    ym = (int(yr), MON.index(mon) + 1)
    return ", ".join(m for m, c in CUTOFF.items() if ym > c) or ""


def fill_table(ws, top, title, heads, rows, widths=None):
    for c, h in enumerate([title], 1):
        put(ws, top, 1, h, BOLD)
    for c, h in enumerate(heads, 1):
        put(ws, top + 1, c, h, BOLD, HEAD)
    for i, row in enumerate(rows, top + 2):
        for c, x in enumerate(row, 1):
            cell = put(ws, i, c, x, BOLD if c == 1 else FONT)
            if isinstance(x, int):
                cell.number_format = "#,##0"
    return top + len(rows) + 3


vc = wb.create_sheet("Version changes", 1)
vc.column_dimensions["A"].width = 26
for c in range(2, 16):
    vc.column_dimensions[COL(c)].width = 16
put(vc, 1, 1, "HOW EACH LIBRARY CHANGED, VERSION BY VERSION (every function in the paper's data, not only the ones in the test)", TITLE)
put(vc, 2, 1, "Each version is compared with the version before it. ADDED = new in this version; REMOVED = gone in this version; inputs "
    "added or removed = the input NAMES changed (what SR grades); same inputs, written differently = only type hints, defaults, order or "
    "the / and * marks changed. 'functions in the library' = the paper's table says it exists in that version.")
vrows, kinds_seen = [], [n for _, n in STEP_KINDS]
all_steps = {}
for lib in LIBS:
    versions, exists, sigs = history(lib)
    steps = {api: version_steps(api, versions, exists, sigs) for api in exists}
    all_steps[lib] = versions, exists, sigs, steps
    for v in versions:
        c = {n: 0 for n in kinds_seen}
        for api in steps:
            c[step_kind(steps[api][v][0])] += 1
        vrows.append([f"{lib} {v}", RELEASED[lib][v], cutoff_note(lib, v), sum(exists[a].get(v) is True for a in exists),
                      *[c[n] for n in kinds_seen]])
top = fill_table(vc, 4, "Every version: how many functions changed coming INTO it", ["version", "released", "came out after the cutoff of",
                 "functions in the library", *kinds_seen], vrows)

# per library and kind of function (the paper's kind, from the questions; functions not in the test = 'not asked')
kind = {}
for lib in LIBS:
    for t in TASKS:
        d = pd.read_parquet(f"out/qwen3.5-9b/run1/{lib}/eval_scored_{t}_spark_qwen3.5-9b_{lib}.parquet",
                            columns=["api_norm" if t == "t1" else "api", "api_type"])
        kind.update({(lib, a): k for a, k in zip(d.iloc[:, 0], d.api_type)})
krows = []
for lib in LIBS:
    versions, exists, sigs, steps = all_steps[lib]
    for k in ["constant", "sig_changed", "version_specific", "not asked in the test"]:
        apis = [a for a in steps if kind.get((lib, a), "not asked in the test") == k]
        n_chg = [sum(changed for _, changed in steps[a].values()) for a in apis]
        names = [sum(changed and t.startswith("inputs ") for t, changed in steps[a].values()) for a in apis]
        krows.append([f"{lib} · {k}", len(apis), *[sum(x == n for x in n_chg) for n in (0, 1, 2)], sum(x >= 3 for x in n_chg),
                      sum(x > 0 for x in names),
                      sum(any(t.startswith("ADDED") for t, _ in steps[a].values()) for a in apis),
                      sum(any(t.startswith("REMOVED") for t, _ in steps[a].values()) for a in apis)])
top = fill_table(vc, top, "Every function: how many times it changed (over all versions)",
                 ["library · kind", "functions", "never changed", "changed once", "changed twice", "changed 3+ times",
                  "input names changed at least once", "ADDED at some version", "REMOVED at some version"], krows)

# SR: every next-door pair of asked versions where the input NAMES change: was each model right (all 3 runs) before, after, both?
right_sr = {m: set() for m in SHORT}
for k, f in zip(SHORT, MODELS.values()):
    for lib in LIBS:
        d = pd.read_parquet(f"out/{f}/all_3_runs_right/{lib}/all_3_runs_right_t3_spark_{f}_{lib}.parquet", columns=["api", "asked_version"])
        right_sr[k] |= {(lib, a, v) for a, v in zip(d.api, d.asked_version)}
CH = ["inputs added at the end", "inputs added (it had none)", "inputs removed from the end", "changed in the middle or renamed"]


def change_type(a, b):
    if not a:
        return CH[1]
    if b[:len(a)] == a:
        return CH[0]
    if a[:len(b)] == b:
        return CH[2]
    return CH[3]


pairs = []
for lib in LIBS:
    versions, exists, sigs, steps = all_steps[lib]
    t3 = pd.read_parquet(f"out/qwen3.5-9b/run1/{lib}/eval_scored_t3_spark_qwen3.5-9b_{lib}.parquet", columns=["api", "version"])
    for api, vs in t3.groupby("api").version:
        av = [v for v in versions if v in set(vs)]
        s = sigs.get(api, {})
        for a, b in zip(av, av[1:]):
            la = [x for sig in s.get(a, []) for x in input_list(sig)]
            lb = [x for sig in s.get(b, []) for x in input_list(sig)]
            if set(la) != set(lb):
                pairs.append((lib, api, a, b, change_type(la, lb), cutoff_note(lib, b)))
chg = wb.create_sheet("Changes vs right answers", 2)
chg.column_dimensions["A"].width = 44
for c in range(2, 20):
    chg.column_dimensions[COL(c)].width = 13
put(chg, 1, 1, "WHEN A FUNCTION'S INPUTS CHANGE, DOES THE MODEL KNOW? (SR, the questions asked about the versions right before and after the change)", TITLE)
put(chg, 2, 1, "One row = one change: a function asked in SR at two next-door versions whose input NAMES differ. right = right in all 3 runs. "
    "old only = right at the version before the change only (it answers the old way); new only = only after; both = right on both sides "
    "(knows the version); neither = wrong on both. The anchor experiment uses exactly these changes.")


def tally(sel):
    row = [len(sel)]
    for k in SHORT:
        o = [(l, api, a) in right_sr[k] for l, api, a, b, *_ in sel]
        n = [(l, api, b) in right_sr[k] for l, api, a, b, *_ in sel]
        row += [sum(x and not y for x, y in zip(o, n)), sum(y and not x for x, y in zip(o, n)), sum(x and y for x, y in zip(o, n)),
                sum(not x and not y for x, y in zip(o, n))]
    return row


rows = [[f"{lib} · {c}", *tally([p for p in pairs if p[0] == lib and p[4] == c])] for lib in LIBS for c in CH]
rows += [[f"all 3 libraries · {c}", *tally([p for p in pairs if p[4] == c])] for c in CH]
rows += [["all 3 libraries · every change", *tally(pairs)],
         ["before Llama's cutoff (Dec 2023)", *tally([p for p in pairs if not p[5]])],
         ["after Llama's cutoff only", *tally([p for p in pairs if p[5] == "Llama 3.1 8B"])],
         ["after Gemma's cutoff (Jan 2025) too", *tally([p for p in pairs if "Gemma" in p[5]])]]
heads = ["changes"] + [f"{k}: {x}" for k in SHORT for x in ("old only", "new only", "both", "neither")]
top = fill_table(chg, 4, "Right in all 3 runs, before vs after each input change", ["library · type of change", *heads], rows)
top = fill_table(chg, top, "Every change (one row each)", ["function", "library", "version before", "version after", "type of change",
                 "came out after the cutoff of", "inputs before", "inputs after",
                 *[f"{k}: right before" for k in SHORT], *[f"{k}: right after" for k in SHORT]],
                 [[api, lib, a, b, c, cut, inputs_text(all_steps[lib][2].get(api, {}).get(a, [])), inputs_text(all_steps[lib][2].get(api, {}).get(b, [])),
                   *["yes" if (lib, api, a) in right_sr[k] else "no" for k in SHORT], *["yes" if (lib, api, b) in right_sr[k] else "no" for k in SHORT]]
                  for lib, api, a, b, c, cut in pairs])
chg.freeze_panes = "B4"
print("version changes:", len(vrows), "versions ·", len(pairs), "SR input changes")

readme = wb.create_sheet("Read me")
readme.column_dimensions["A"].width = 130
total = sum(counts[ALL, l][0] for l in LIBS)
totals = {k: sum(counts[k, l][0] for l in LIBS) for k in SHORT}
for r, (text, font, color) in enumerate([
    ("THE QUESTIONS THE MODELS GOT RIGHT IN ALL 3 RUNS", TITLE, None),
    (f"ALL 3 MODELS: {total:,} questions. Each one was answered 9 times (3 models x 3 runs) and all 9 answers were right.", BOLD, None),
    *[(line(ALL, l), FONT, None) for l in LIBS],
    *[x for k, m in zip(SHORT, MODELS) for x in
      [(f"{m.upper()}: {totals[k]:,} questions right in all 3 of its runs (the other two models can be right or wrong)", BOLD, None),
       *[(line(k, l), FONT, None) for l in LIBS]]],
    ("", FONT, None),
    ("THE TABS", BOLD, None),
    ("Version changes: how each library changed, version by version, for EVERY function in the paper's data (added, removed, inputs "
     "changed, only written differently, no change), and how many times each function changed.", FONT, None),
    ("Changes vs right answers: every SR question pair right before and after a function's inputs changed: was each model right "
     "before, after, on both sides, or neither? One row per change at the bottom.", FONT, None),
    ("One question: pick a model (or all 3) and a library, type a number, see everything about that question on one page.", FONT, None),
    ("torch, numpy, scipy: the questions all 3 models got right, one per row.", FONT, None),
    ("Qwen torch ... Llama scipy: the questions THAT model got right, with only its replies. Each tab has its own question numbers.", FONT, None),
    ("Use the filter arrows (for example: kind, task, number of changes).", FONT, None),
    ("", FONT, None),
    ("THE COLUMNS", BOLD, None),
    ("THE QUESTION: the exact text sent to the model. Before it, every model also got 3 fixed messages (the rules, a "
     "practice question and its answer); they're in the last columns. All 9 runs were sent exactly the same text.", FONT, None),
    ("right answer: API-C and API-I = the function's name. SR = its inputs.", FONT, None),
    ("reply: the model's exact reply. One text = the same in all 3 runs; run1 / run2 / run3 = they were worded differently "
     "(all still right). API-C only grades the function name, not what's inside ( ). SR only grades the input names.", FONT, None),
    ("kind (the paper's): constant = its signature never changed, sig_changed = its signature changed, version_specific = only in some versions", FONT, None),
    ("versions where the same answer is right: API-C and API-I = the function exists there. SR = it has the same input names there.", FONT, None),
    ("the version columns, oldest to newest: what changed since the version before · how it differs from the version in "
     "the question (PAST or FUTURE) · its inputs · what was added to or taken out of the library's own documentation "
     f"(code examples left out; long text cut at {DOC_MAX:,} letters)", FONT, None),
    ("'(since 1.22; unknown in between)' = the versions in between are unknown, so it's compared with 1.22.", FONT, None),
    ("If text is cut off in a cell, click the cell to read all of it.", FONT, None),
    ("", FONT, None),
    ("THE COLORS", BOLD, None),
    ("blue, or a thick blue border: the version in the question", FONT, BLUE),
    *[(text, FONT, c) for _, c, text in COLORS],
    ("", FONT, None),
    ("CAREFUL", BOLD, None),
    ("The version data is the paper's. It says 50 old numpy.random functions (choice, shuffle, beta, ...) were REMOVED in "
     "numpy 2.0, but they still exist in the real numpy.", FONT, None),
], 1):
    put(readme, r, 1, text, font, color)
wb.calculation.fullCalcOnLoad = True
wb.save(OUT)
print("wrote", OUT, f"· all 3 models {total:,} ·", totals)
