"""Written by us (not part of the paper's code).

WHAT THIS DOES: makes anchor_experiment.xlsx (at the top of the project) from the anchor experiment's files (scripts/anchor.py):
the questions it asks (out/anchor/items.parquet) and, for every model that has run, its results (out/anchor/<model>/).

    uv run --with openpyxl python scripts/anchor_excel.py              # [root folder, default out/anchor]

Tabs: Read me · Setup (what gets asked, with examples) · Behaviour (does the version move the answer?) · By version (the score at
every version, lined up on the change) · Inside the model (patching, MLPs, knockout, by layer) · Changes <model> (one row each) ·
Timing. A model shows up once out/anchor/<model>/behaviour/ has files. Counts are numbers; every % of a count is a formula.
"""
import json
import os
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as COL

sys.path.insert(0, os.path.dirname(__file__))
from all_runs_right import LIBS, RELEASED, history  # noqa: E402

ROOT = sys.argv[1] if len(sys.argv) > 1 else "out/anchor"
OUT = "anchor_experiment.xlsx" if ROOT == "out/anchor" else os.path.join(ROOT, "anchor_experiment.xlsx")
TASKS = {"t1": "API-C L2", "t2": "API-I", "t3": "SR"}
ARIAL = "Arial"
CUT = 0.25          # the --min-effect used for the inside-the-model run
BOLD, TITLE, NOTE = Font(name=ARIAL, bold=True), Font(name=ARIAL, bold=True, size=14), Font(name=ARIAL, italic=True, color="555555")
HEAD = PatternFill("solid", fgColor="DDE5F0")
COLORS = ["2A78D6", "EB6834", "6250D6", "1BAF7A", "3A3A38", "D6A62A"]
VERS = {lib: history(lib)[0] for lib in LIBS}

items = pd.read_parquet(f"{ROOT}/items.parquet")
items["control"] = items.change.str.startswith("control")
MODELS = sorted(m for m in os.listdir(ROOT) if os.path.isdir(f"{ROOT}/{m}/behaviour") and os.listdir(f"{ROOT}/{m}/behaviour"))


def read_parts(model, what):
    folder = f"{ROOT}/{model}/{what}"
    files = sorted(f for f in os.listdir(folder) if f.endswith(".parquet")) if os.path.isdir(folder) else []
    return pd.concat([pd.read_parquet(f"{folder}/{f}") for f in files]) if files else None


def table(ws, top, left, title, rows, heads, values, fmt=None):
    ws.cell(top, left, title).font = BOLD
    for j, h in enumerate(heads):
        c = ws.cell(top + 1, left + 1 + j, h)
        c.font, c.fill, c.alignment = BOLD, HEAD, Alignment(horizontal="center", wrap_text=True)
    ws.cell(top + 1, left).fill = HEAD
    for i, r in enumerate(rows):
        ws.cell(top + 2 + i, left, r).font = BOLD
        for j, v in enumerate(values[i]):
            c = ws.cell(top + 2 + i, left + 1 + j, v)
            c.number_format = (fmt[j] if isinstance(fmt, list) else fmt) or "General"
    return top + 2, top + 2 + len(rows) + 2


def line_chart(ws, anchor, title, cat_ref, series_refs, y_title, height=8, width=22):
    ch = LineChart()
    ch.title, ch.y_axis.title, ch.height, ch.width = title, y_title, height, width
    for k, r in enumerate(series_refs):
        ch.add_data(r, titles_from_data=True)
        s = ch.series[-1]
        s.graphicalProperties.line.solidFill = COLORS[k % len(COLORS)]
        s.graphicalProperties.line.width = 22000
        s.smooth = False
    ch.set_categories(cat_ref)
    ch.legend.position = "b"
    ch.x_axis.delete = ch.y_axis.delete = False
    ws.add_chart(ch, anchor)


MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def after_llama(lib, v):
    """Did this version come out after Llama 3.1's knowledge cutoff (Dec 2023)?"""
    mon, yr = RELEASED[lib][v].split()
    return (int(yr), MONTHS.index(mon) + 1) > (2023, 12)


def notes(ws, lines):
    for i, x in enumerate(lines, 1):
        ws.cell(i, 1, x).font = NOTE


wb = Workbook()

# --- Read me --------------------------------------------------------------------------------------------------------
ws = wb.active
ws.title = "Read me"
ws.column_dimensions["A"].width = 120
for i, (x, f) in enumerate([
    ("THE ANCHOR EXPERIMENT", TITLE),
    ("Question: does the model use the library VERSION written in the question, and where inside the model does that information go?", BOLD),
    ("It copies the methods of 'Tracing How Language Models Integrate Temporal Anchors into Factual Recall' (arXiv 2611.01945, Niwa, Kaneko, "
     "Inui). There a year changes the right answer ('In 2010, Cristiano Ronaldo played for' -> Real Madrid; in 2020 -> Juventus). Here a "
     "library version changes the right answer: numpy.argmax in numpy 1.21 has the inputs (a, axis, out); in numpy 1.22 also keepdims.", None),
    ("We only take real questions from the benchmark, with the exact text it sent, and change ONLY the version number in them.", None),
    ("", None),
    ("THE THREE TASKS", BOLD),
    ("SR: functions whose input names change between two next-door versions. We write the reply for the model up to where the two right "
     "answers split ('argmax(a, axis=None, out=None') and read which next word it prefers: ')' (the 1.21 answer) or ', keepdims' (the 1.22 answer). "
     "score = logit of the newer version's next word minus logit of the older version's next word: above 0 = it prefers the newer answer.", None),
    ("SR is run in two wordings: 'paper' = the benchmark's own text (the function name comes BEFORE the version) and 'version first' "
     "('In numpy 1.21, write the full ... signature of `numpy.argmax`.', the anchor paper's word order). A word can only read the words "
     "before it, so in the paper wording the function name can't see the version.", None),
    ("API-I and API-C: functions ADDED or REMOVED between two next-door versions, asked with the benchmark's question. score = how likely "
     "the model is to start writing the function's name (log-probability; 0 = certain, more negative = less likely). A model that knows "
     "versions should be less likely to name it in a version where it doesn't exist. Controls = functions that never changed: there the "
     "version should make no difference at all.", None),
    ("", None),
    ("WORDS", BOLD),
    ("reference version = the version whose answer we score (SR: the newer one; API: the one where the function exists). contrast version = the other one.", None),
    ("effect = score at the reference version minus score at the contrast version. Above 0 = the version moved the model the right way.", None),
    ("right on both sides (the paper's filter): SR = it picks the right next word at BOTH versions; API = the name is its top choice where "
     "the function exists and NOT where it doesn't.", None),
    ("patching: run the contrast question, but at one layer put in the reference run's hidden state at one position. recovery = how much "
     "of the effect that brings back: 0 = none, 1 = all (the paper's R).", None),
    ("knockout: run the reference question, but stop some words from looking at the version for 9 layers in a row. Reported as the change in "
     "probability of the right next word (the paper's delta p): below 0 = those words needed to look at the version.", None),
    ("route isolation: in every layer, nothing after the version may look at it except the subject only / the final position only / both / "
     "nothing. gain of a route = its score minus the 'nothing' score. The paper finds subject gain + final gain = both gain: two routes that add up.", None),
    ("Llama 3.1 8B is the paper's own model and runs first: normal attention in all 32 layers, and every version number is the same number of "
     "tokens ('1', '.', '21'). Qwen3.5 has normal attention in only 8 of its 32 layers (the other 24 are 'linear attention', which can't block "
     "one word from another), so for Qwen the knockout and route isolation only block those 8. Patching works on every layer of every model.", None),
    ("", None),
    ("TABS", BOLD),
    ("Setup: what gets asked, with one full example per task. Behaviour: does the version move the answer (per task, library, type of "
     "change). By version: the average score at every version, lined up on the change. Inside the model: patching and knockout, layer by "
     "layer. Changes (one tab per model): one row each. Timing: how long each model took.", None),
    ("", None),
    ("MODELS WITH RESULTS: " + (", ".join(MODELS) if MODELS else "none yet (run scripts/anchor.py run on the GPU server)"), BOLD),
    ("Made by scripts/anchor_excel.py from out/anchor/items.parquet and out/anchor/<model>/ (made by scripts/anchor.py).", None),
], 1):
    c = ws.cell(i, 1, x)
    c.font, c.alignment = f or Font(name=ARIAL), Alignment(wrap_text=True, vertical="top")

# --- Setup ----------------------------------------------------------------------------------------------------------
ws = wb.create_sheet("Setup")
ws.column_dimensions["A"].width = 46
notes(ws, ["What gets asked. Every item = one real benchmark question; only the version number in it is changed. SR items are asked in 2 "
           "wordings. Every item is asked at EVERY version of its library (10 for torch and numpy, 9 for scipy)."])
rows, vals = [], []
for t, name in TASKS.items():
    for ch in sorted(items[items.task == t].change.unique()):
        d = items[(items.task == t) & (items.change == ch)]
        rows.append(f"{name} · {ch}")
        vals.append([*[int((d.library == l).sum()) for l in LIBS], len(d), d.api.nunique()])
_, top = table(ws, 3, 1, "Items: what changes, per library", rows, [*LIBS, "all 3 libraries", "different functions"], vals, "#,##0")
rows, vals = [], []
for t, name in TASKS.items():
    d = items[(items.task == t) & ~items.control]
    for k in ["constant", "sig_changed", "version_specific"]:
        if (d.kind == k).any():
            rows.append(f"{name} · {k}")
            vals.append([*[int(((d.library == l) & (d.kind == k)).sum()) for l in LIBS], int((d.kind == k).sum())])
_, top = table(ws, top, 1, "Changes by the paper's kind of function", rows, [*LIBS, "all 3 libraries"], vals, "#,##0")
rows, vals = [], []
for lib in LIBS:
    for v in VERS[lib]:
        d = items[(items.library == lib) & ~items.control]
        d = d[[max(a, b, key=VERS[lib].index) == v for a, b in zip(d.v_ref, d.v_ctr)]]
        rows.append(f"{lib} {v}")
        vals.append([RELEASED[lib][v], *[int((d.task == t).sum()) for t in TASKS]])
_, top = table(ws, top, 1, "Changes by the version they happen in (the newer of the two versions)", rows,
               ["released", *[TASKS[t] for t in TASKS]], vals, ["General", "#,##0", "#,##0", "#,##0"])
ws.cell(top, 1, "One example per task (the exact text the model reads, before its chat format is added)").font = BOLD
top += 1
for t, name in TASKS.items():
    ex = items[(items.task == t) & ~items.control]
    ex = ex[ex.api == "numpy.argmax"].iloc[0] if t == "t3" and (ex.api == "numpy.argmax").any() else ex.iloc[0]
    msgs = json.loads(ex.messages)
    for label, x in [("task", name), ("function", ex.api), ("change", f"{ex.change}: {ex.v_ctr} -> {ex.v_ref}" if t == "t3" else
                                                          f"{ex.change}: exists in {ex.v_ref}, not in {ex.v_ctr}"),
                     ("question (benchmark text, asked here at every version)", msgs[3]),
                     ("reply written for the model", ex.reply or "(nothing: the model starts the answer)"),
                     ("next word scored", f"reference: {ex.go_ref!r}   contrast: {ex.go_ctr!r}" if t == "t3" else f"the start of {ex.answer!r}")]:
        ws.cell(top, 1, label).font = BOLD
        c = ws.cell(top, 2, x)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=top, end_row=top, start_column=2, end_column=8)
        ws.row_dimensions[top].height = min(400, 15 * (1 + str(x).count("\n") + len(str(x)) // 110))
        top += 1
    top += 1
for c in "BCDEFGH":
    ws.column_dimensions[c].width = 16

# --- results per model ------------------------------------------------------------------------------------------------
beh_all, ins_all = {}, {}
for m in MODELS:
    b = read_parts(m, "behaviour").merge(items.drop(columns=["messages"]), on="item")
    beh_all[m] = b
    ins_all[m] = read_parts(m, "inside")

ws_b = wb.create_sheet("Behaviour")
ws_b.column_dimensions["A"].width = 52
notes(ws_b, ["Does the version move the answer the right way? effect = score at the reference version - score at the contrast version "
             "(SR: in logits, API: in log-probability). Controls (never-changed functions): the score at the asked version minus the "
             "next version's, where nothing changed: that is how much the score moves by chance.",
             "right way = effect above 0. right on both sides = the paper's filter (see Read me).",
             "39 SR changes (35 scipy, 4 torch) are left out: one input name starts the other, so there is no single next word to compare."])
per_item = {}
top = 6
for m in MODELS:
    b = beh_all[m]
    rec = []
    for (it, form), g in b.groupby(["item", "form"]):
        s = g.set_index("version")
        x = s.iloc[0]
        lib = x.library
        if x.control:
            vs = VERS[lib]
            nxt = vs[vs.index(x.v_ref) + 1] if vs.index(x.v_ref) + 1 < len(vs) else vs[vs.index(x.v_ref) - 1]
            ref, ctr = s.score[x.v_ref], s.score[nxt]
            both, x = None, x.copy()
            x["v_ctr"] = nxt               # a control's 'contrast' = the next version, where nothing changed
        else:
            ref, ctr = s.score[x.v_ref], s.score[x.v_ctr]
            both = (ref > 0 > ctr) if x.task == "t3" else bool(s.top_is_ref[x.v_ref] and not s.top_is_ref[x.v_ctr])
        rec.append(dict(item=it, form=form, task=x.task, library=lib, change=x.change, kind=x.kind, api=x.api, v_ref=x.v_ref,
                        v_ctr=x.v_ctr, score_ref=ref, score_ctr=ctr, effect=ref - ctr, right_both=both,
                        spread=float(s.score.max() - s.score.min())))
    per_item[m] = r = pd.DataFrame(rec)
    ws_b.cell(top, 1, m).font = TITLE
    top += 1
    rows, vals = [], []
    for t, name in TASKS.items():
        for form in sorted(r[r.task == t].form.unique()):
            for ch in sorted(r[r.task == t].change.unique()):
                for lib in [*LIBS, "all 3 libraries"]:
                    d = r[(r.task == t) & (r.form == form) & (r.change == ch) & ((r.library == lib) if lib != "all 3 libraries" else True)]
                    if not len(d):
                        continue
                    rows.append(f"{name}{' · ' + form if t == 't3' else ''} · {ch} · {lib}")
                    vals.append([len(d), round(d.score_ref.mean(), 3), round(d.score_ctr.mean(), 3), round(d.effect.mean(), 3),
                                 round(d.effect.median(), 3), int((d.effect > 0).sum()), None,
                                 None if ch.startswith("control") else int(d.right_both.fillna(False).astype(bool).sum()),
                                 None, int((d.effect >= CUT).sum())])
    r0, nxt = table(ws_b, top, 1, f"{m}: does the version move the answer?", rows,
                    ["items", "avg score, reference version", "avg score, contrast version", "avg effect", "median effect",
                     "right way (effect > 0)", "right way %", "right on both sides", "right on both %", f"effect >= {CUT} (goes inside)"],
                    vals, ["#,##0", "0.000", "0.000", "0.000", "0.000", "#,##0", "0.0%", "#,##0", "0.0%", "#,##0"])
    for i, row in enumerate(rows):
        rr = r0 + i
        ws_b.cell(rr, 8, f"=G{rr}/B{rr}").number_format = "0.0%"
        if vals[i][7] is not None:
            ws_b.cell(rr, 10, f"=I{rr}/B{rr}").number_format = "0.0%"
    top = nxt + 1
    # before vs after Llama 3.1's knowledge cutoff (Dec 2023): the newer of the two versions came out by then, or later
    ch = r[~r.change.str.startswith("control")].copy()
    ch["after"] = [after_llama(l, max(a, b, key=VERS[l].index)) for l, a, b in zip(ch.library, ch.v_ref, ch.v_ctr)]
    rows, vals = [], []
    for t, name in TASKS.items():
        for form in sorted(ch[ch.task == t].form.unique()):
            for aft in (False, True):
                d = ch[(ch.task == t) & (ch.form == form) & (ch.after == aft)]
                rows.append(f"{name}{' · ' + form if t == 't3' else ''} · {'after' if aft else 'up to'} Dec 2023")
                vals.append([len(d), round(d.effect.mean(), 3) if len(d) else None, int((d.effect > 0).sum()), None,
                             int(d.right_both.fillna(False).astype(bool).sum()), None])
    r0, nxt = table(ws_b, top, 1, f"{m}: changes up to / after Llama 3.1's knowledge cutoff (Dec 2023; the newer version's release month)",
                    rows, ["changes", "avg effect", "right way", "right way %", "right on both sides", "right on both %"], vals,
                    ["#,##0", "0.000", "#,##0", "0.0%", "#,##0", "0.0%"])
    for i in range(len(rows)):
        rr = r0 + i
        ws_b.cell(rr, 5, f'=IF(B{rr}=0,"",D{rr}/B{rr})').number_format = "0.0%"
        ws_b.cell(rr, 7, f'=IF(B{rr}=0,"",F{rr}/B{rr})').number_format = "0.0%"
    top = nxt + 1
for c in range(2, 12):
    ws_b.column_dimensions[COL(c)].width = 14

# By version: the average score at each version, lined up on the change (0 = the first version on the reference side)
ws_v = wb.create_sheet("By version")
ws_v.column_dimensions["A"].width = 30
notes(ws_v, ["The average score at every version, lined up on the change: step 0 = the reference version (SR: the newer version; API: the "
             "version where the function exists), -1 = the contrast version, +1 / -2 ... = the versions further away on each side.",
             "A model that knows versions shows a jump between -1 and 0 and flat lines on each side. Flat everywhere = it ignores the version."])
top = 4
for m in MODELS:
    b = beh_all[m]
    b = b[~b.control].copy()
    b["step"] = [(VERS[l].index(v) - VERS[l].index(r)) * (1 if VERS[l].index(r) > VERS[l].index(c) else -1)
                 for l, v, r, c in zip(b.library, b.version, b.v_ref, b.v_ctr)]
    cols = [(t, f) for t in TASKS for f in sorted(b[b.task == t].form.unique())]
    steps = list(range(-6, 7))
    vals = [[round(float(b[(b.task == t) & (b.form == f) & (b.step == s)].score.mean()), 3) if ((b.task == t) & (b.form == f) & (b.step == s)).any() else None
             for t, f in cols] for s in steps]
    heads = [f"{TASKS[t]}{' · ' + f if t == 't3' else ''}" for t, f in cols]
    r0, nxt = table(ws_v, top, 1, f"{m}: average score by step from the change", [str(s) for s in steps], heads, vals, "0.000")
    sr = [k for k, (t, _) in enumerate(cols) if t == "t3"]
    api = [k for k, (t, _) in enumerate(cols) if t != "t3"]
    for group, label, anchor_col in ((sr, "SR (logit, newer minus older answer)", "H"), (api, "API-I and API-C (log-probability of the name)", "T")):
        if group:
            line_chart(ws_v, f"{anchor_col}{top}", f"{m}: {label}", Reference(ws_v, min_col=1, min_row=r0, max_row=r0 + len(steps) - 1),
                       [Reference(ws_v, min_col=2 + k, min_row=r0 - 1, max_row=r0 + len(steps) - 1) for k in group], "score")
    top = max(nxt, top + 18) + 1

# Inside the model
ws_i = wb.create_sheet("Inside the model")
ws_i.column_dimensions["A"].width = 12
notes(ws_i, ["Route isolation: nothing after the version may look at it, in any layer, except the subject / the final position / both. "
             "Valid for models with normal attention in every layer (Llama); for Qwen3.5 it only blocks 8 of 32 layers.",
             f"Only the changes where the version moved the score the right way by at least {CUT} (the run's --min-effect). Averages over those changes.",
             "patching recovery (the paper's R): run the contrast question, put in the reference run's hidden state at ONE layer at one position. "
             "1 = the whole effect comes back, 0 = nothing. A high value at the subject means the version information sits in the subject at that layer.",
             "knockout (the paper's delta p): run the reference question, stop these words from looking at the version for 9 layers around this one. "
             "Below 0 = they needed it. For Qwen only its 8 normal-attention layers can be blocked.",
             "MLPs: the reference run's MLP outputs at the final position put into the contrast run (all layers / upper half), as recovery."])
top = 6
for m in MODELS:
    ins = ins_all[m]
    if ins is None or not len(ins):
        ws_i.cell(top, 1, f"{m}: no results inside the model yet").font = BOLD
        top += 2
        continue
    base = ins[ins.what == "baseline"].pivot_table(index=["item", "form"], columns="where", values=["score", "p_ref"])
    base.columns = [f"base_{a}_{b}" for a, b in base.columns]            # base_score_ref, base_score_ctr, base_p_ref_ref, ...
    x = ins[ins.what != "baseline"].join(base, on=["item", "form"])
    x["recovery"] = (x.score - x.base_score_ctr) / (x.base_score_ref - x.base_score_ctr)
    x["delta_p"] = x.p_ref - x.base_p_ref_ref
    x = x.merge(items[["item", "task"]], on="item")
    ws_i.cell(top, 1, f"{m}  ({x.groupby(['item', 'form']).ngroups} changes)").font = TITLE
    top += 1
    for t in TASKS:
        for form in sorted(x[x.task == t].form.unique()):
            d = x[(x.task == t) & (x.form == form)]
            name = f"{TASKS[t]}{' · ' + form if t == 't3' else ''}"
            n = d.groupby(["item", "form"]).ngroups
            layers = sorted(d[d.layer >= 0].layer.unique())
            cols = [("patch", "subject (last word)", "recovery"), ("patch", "final position", "recovery"),
                    ("knockout", "subject", "delta_p"), ("knockout", "final position", "delta_p"), ("knockout", "rest of the question", "delta_p")]
            vals = [[round(float(d[(d.what == w) & (d["where"] == p) & (d.layer == L)][col].mean()), 4)
                     if ((d.what == w) & (d["where"] == p) & (d.layer == L)).any() else None for w, p, col in cols] for L in layers]
            r0, nxt = table(ws_i, top, 1, f"{name}: {n} changes", [int(L) for L in layers],
                            ["patching: subject (recovery)", "patching: final position (recovery)", "knockout: subject (delta p)",
                             "knockout: final position (delta p)", "knockout: rest (delta p)"], vals, "0.000")
            cat = Reference(ws_i, min_col=1, min_row=r0, max_row=r0 + len(layers) - 1)
            line_chart(ws_i, f"H{top}", f"{m} · {name}: patching (recovery) by layer", cat,
                       [Reference(ws_i, min_col=c, min_row=r0 - 1, max_row=r0 + len(layers) - 1) for c in (2, 3)], "recovery")
            line_chart(ws_i, f"U{top}", f"{m} · {name}: knockout (delta p) by layer", cat,
                       [Reference(ws_i, min_col=c, min_row=r0 - 1, max_row=r0 + len(layers) - 1) for c in (4, 5, 6)], "delta p")
            mlp = d[d.what == "MLPs at final position"].groupby("where").recovery.mean()
            ws_i.cell(nxt - 1, 1, "MLPs at the final position (recovery): " + ", ".join(f"{k} {v:.3f}" for k, v in mlp.items())).font = BOLD
            # route isolation: gain of each route = its score minus the score when nobody may look at the version
            ri = d[d.what == "route isolation"].pivot_table(index=["item", "form"], columns="where", values="score")
            if len(ri) and "none" in ri:
                full = d.groupby(["item", "form"]).base_score_ref.first().reindex(ri.index)
                g = {k: ri[k] - ri["none"] for k in ("subject only", "final position only", "subject and final position") if k in ri}
                g["full (nobody blocked)"] = full - ri["none"]
                gs, gl, gb = g.get("subject only"), g.get("final position only"), g.get("subject and final position")
                vals = [[round(float(v.mean()), 4) for v in g.values()]
                        + [round(float((gs + gl).mean() / gb.mean()), 3) if gb is not None and gb.mean() else None,
                           round(float(gs.mean() / (gs.mean() + gl.mean())), 3) if gs is not None and (gs.mean() + gl.mean()) else None]]
                _, nxt = table(ws_i, nxt + 1, 1, "Route isolation (every layer; gain = score minus the score when nothing after the version may "
                               "look at it): do the two routes add up?", ["average"],
                               [f"gain: {k}" for k in g] + ["(subject + final) / both (1 = they add up)", "subject's share"], vals, "0.000")
            top = max(nxt + 1, top + 18)
for c in range(2, 7):
    ws_i.column_dimensions[COL(c)].width = 15

# Every change: one tab per model
heads = ["task", "wording", "library", "function", "kind", "change", "reference version", "contrast version",
         "score, reference", "score, contrast", "effect", "right on both sides", "highest - lowest score over all versions"]
for m in MODELS:
    ws_e = wb.create_sheet(f"Changes {m}"[:31])
    ws_e.append(heads)
    for c in ws_e[1]:
        c.font, c.fill, c.alignment = BOLD, HEAD, Alignment(wrap_text=True)
    for x in per_item[m].itertuples():
        ws_e.append([TASKS[x.task], x.form, x.library, x.api, x.kind, x.change, x.v_ref, x.v_ctr, round(x.score_ref, 4), round(x.score_ctr, 4),
                     round(x.effect, 4), "" if x.right_both is None else ("yes" if x.right_both else "no"), round(x.spread, 4)])
    ws_e.freeze_panes, ws_e.auto_filter.ref = "A2", ws_e.dimensions
    for j, w in enumerate([10, 13, 8, 46, 15, 30, 10, 10, 11, 11, 11, 11, 13], 1):
        ws_e.column_dimensions[COL(j)].width = w

# Timing
ws_t = wb.create_sheet("Timing")
ws_t.column_dimensions["A"].width = 140
ws_t.cell(1, 1, "How long the run took (written by scripts/anchor.py into out/anchor/<model>/timing.txt)").font = BOLD
r = 3
for m in sorted(os.listdir(ROOT)):
    p = f"{ROOT}/{m}/timing.txt"
    if os.path.exists(p):
        ws_t.cell(r, 1, m).font = BOLD
        for line in open(p).read().splitlines():
            r += 1
            ws_t.cell(r, 1, line)
        r += 2

for w in wb.worksheets:
    for row in w.iter_rows():
        for c in row:
            if c.value is not None and c.font.name != ARIAL:
                c.font = Font(name=ARIAL, bold=c.font.bold, italic=c.font.italic, size=c.font.size, color=c.font.color)
wb.save(OUT)
print("wrote", OUT, "· models with results:", ", ".join(MODELS) or "none yet")
