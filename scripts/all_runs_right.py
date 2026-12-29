"""Written by us (not part of the paper's code).

WHAT THIS DOES: keeps only the questions a model got RIGHT IN ALL 3 RUNS, for every task and library, and saves them
as one parquet file each. Then it prints a short summary of what's in them.

    uv run python scripts/all_runs_right.py                      # Qwen3.5-9B (out/qwen3.5-9b)
    uv run python scripts/all_runs_right.py out/llama-3.1-8b-instruct spark/llama-3.1-8b-instruct

"Right" is the same rule as the Excel (compare_runs.py):
  API-C L2 (t1): t1_L2_api_em is True (right function name), only questions asked at L2
  API-I (t2):    t2_api_em is True (right function name)
  SR (t3):       t3_param_f1 == 1 (every input name right, none extra)

Output: <model folder>/all_3_runs_right/<lib>/all_3_runs_right_<task>_<model>_<lib>.parquet. One row = one question.
Columns (the details come first, then everything else):
  - sample_id, library, the function (api / api_norm), asked_version, released (its PyPI month), api_type
  - first_version / last_version: the first and last version of the library where the function exists
  - history_before: every EARLIER version, oldest first, with what changed from the version before it. Example:
      "1.21 (Jun 2021): not in the library · 1.22 (Dec 2021): ADDED (a, axis=None) · 1.23 (Jun 2022): no change"
    A change is one of: ADDED, REMOVED, "inputs added: x" / "inputs removed: y" (the input NAMES changed), or "same inputs, written differently" (only type hints, default values, order or the / and *
    marks changed).
    A version marked unknown is skipped: the next one is compared with the last known one ("since 1.22")
  - history_asked_version: the asked version's own line (what changed coming INTO it)
  - history_after: every LATER version, the same way
  - changes_up_to_asked / changes_after: only the versions where something changed ("none" if nothing)
  - same_inputs_in_versions: every version where the function has exactly the asked version's input names
  - every column of run1's eval_scored file (the paper's score.py made it: the question, the right answer, the reply,
    the grade). README §4 explains each one.
  - reply_run2, reply_run3: the reply in runs 2 and 3 (run1's is in t1_L2_raw / t2_response / t3_response), and
    same_reply_all_runs: True if all 3 replies are the exact same text.
  - the function's history, looked up in the paper's own tables (out/benchmark_db/<lib>/):
      asked_version                the version the question is about (e.g. 2.0)
      exists_in_versions           every version where the function exists (api_comp_matrix True), e.g. "1.22 1.23 1.24"
      version_before / version_after   the library's version just before / after the asked one (empty at the ends)
      exists_before / exists_after     does the function exist in that version? (True / False / empty = unknown)
      signature_in_asked_version   its signature(s) in the asked version (sign_comp_matrix True); " | " between several
      signature_before / signature_after   the same for the version before / after
      signature_changed_before / signature_changed_after   True if the signature is different there
      inputs_changed_before / inputs_changed_after         True if the input names are different there
      n_signatures                 how many different signatures the function has over all versions
"""
import os
import re
import sys

import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "out/qwen3.5-9b"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "spark/qwen3.5-9b"
TAG = MODEL.replace("/", "_")
RUNS = ["run1", "run2", "run3"]
LIBS = ["torch", "numpy", "scipy"]
TASKS = {"t1": ("API-C L2", "t1_L2_raw"), "t2": ("API-I", "t2_response"), "t3": ("SR", "t3_response")}
RELEASED = {   # PyPI release month of each version (compare_runs.py uses it too)
    "torch": {"1.12": "Jun 2022", "1.13": "Oct 2022", "2.0": "Mar 2023", "2.1": "Oct 2023", "2.2": "Jan 2024",
              "2.3": "Apr 2024", "2.4": "Jul 2024", "2.5": "Oct 2024", "2.6": "Jan 2025", "2.7": "Apr 2025"},
    "numpy": {"1.21": "Jun 2021", "1.22": "Dec 2021", "1.23": "Jun 2022", "1.24": "Dec 2022", "1.25": "Jun 2023",
              "1.26": "Sep 2023", "2.0": "Jun 2024", "2.1": "Aug 2024", "2.2": "Dec 2024", "2.3": "Jun 2025"},
    "scipy": {"1.7": "Jun 2021", "1.9": "Jul 2022", "1.10": "Jan 2023", "1.11": "Jun 2023", "1.12": "Jan 2024",
              "1.13": "Apr 2024", "1.14": "Jun 2024", "1.15": "Jan 2025", "1.16": "Jun 2025"}}


def right(task, d):
    """Questions graded right, as a True/False column (questions not asked at L2 are dropped for t1)."""
    if task == "t1":
        d = d[d.t1_L2_raw.notna()]
        return d.t1_L2_api_em.astype(bool)
    if task == "t2":
        return d.t2_api_em.astype(bool)
    return d.t3_param_f1 == 1


def input_names(sig):
    """The real input names in a signature, as a set: see input_list."""
    return set(input_list(sig))


def input_list(sig):
    """The real input names in a signature, in order: "f(a, /, b: Union[int, str] = (1, 2)[, c])" -> [a, b, c].
    (The paper's own _param_names_from_sig cuts at EVERY comma, so "/" and bits of type hints like "str]" count as
    inputs there. Fine for its grading, wrong for telling what really changed.)"""
    sig = re.sub(r"\[\s*,", ",", sig)              # numpy writes optional inputs as "a[, b, c]"
    names, name, in_name, depth, quote = [], "", True, 0, None
    for ch in sig[sig.find("(") + 1:] if "(" in sig else "":
        if quote:                                   # inside "..." or '...': skip until it closes
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch == "," and (in_name or depth == 0):  # the next input starts
            names.append(name)
            name, in_name = "", True
        elif ch == ")" and depth == 0:              # the end of the signature
            break
        elif ch in "([{" and not (in_name and ch == "["):     # "[" before a name = numpy's way to write "optional"
            depth += 1
        elif ch in ")]}":
            depth -= depth > 0 and not (in_name and ch == "]")
        elif in_name and ch in ":=":
            in_name = False
        elif in_name and ch != "[":
            name += ch
    names.append(name)
    out = [n for n in (x.strip().lstrip("*$") for x in names) if n.isidentifier() and n not in ("self", "cls")]
    return list(dict.fromkeys(out))


def history(lib):
    """The paper's tables, turned into lookups: function -> {version: exists}, and function -> {version: signature}."""
    db = f"out/benchmark_db/{lib}"
    comp = pd.read_parquet(f"{db}/api_comp_matrix.parquet").set_index("api")
    versions = [c[2:] for c in comp.columns]          # columns are v_1.21, v_1.22, ... in release order
    exists = {api: {v: row[f"v_{v}"] for v in versions} for api, row in comp.iterrows()}
    sigs = {}
    for _, row in pd.read_parquet(f"{db}/sign_comp_matrix.parquet").iterrows():
        per = sigs.setdefault(row.api, {})
        for v in versions:
            if row.get(f"v_{v}") is True:
                # "<object at 0x7f15...>" -> "<object>": the address is random, so it isn't a real change
                per.setdefault(v, []).append(re.sub(r" at 0x[0-9a-fA-F]+", "", row.signature))
    return versions, exists, sigs


def inputs_text(sigs):
    """Only the "(...)" part of the signature(s)."""
    return " | ".join(sorted(x[x.find("("):] if "(" in x else "no ( ): an attribute, not a function" for x in sigs))


def version_steps(api, versions, exists, sigs):
    """What changed in each version, compared with the last known version before it: {version: (text, is it a change?)}.
    Example (numpy.argmax): {"1.21": ("oldest version in the data", False), "1.22": ("inputs added: keepdims", True), ...}"""
    e, s = exists.get(api, {}), sigs.get(api, {})
    sig = lambda v: inputs_text(s.get(v, []))
    nm = lambda v: set().union(*[input_names(x) for x in s.get(v, [])])
    steps = {}
    p = None                        # the last version before v where the data says yes or no (unknown ones are skipped)
    for j, v in enumerate(versions):
        change = None
        if e.get(v) is not True and e.get(v) is not False:
            steps[v] = ("unknown (the docs and the real import disagree)", False)
            continue
        if e.get(v) is False:
            what = "not in the library"
            change = "REMOVED" if p and e.get(p) is True else None
        elif p is None:
            what = "the versions before are unknown" if j else "oldest version in the data"
        elif e.get(p) is False:
            change = "ADDED"
        elif not sig(v) or not sig(p):
            what = "exists, no signature in the data to compare"
        elif sig(v) == sig(p):
            what = "no change"
        elif nm(v) == nm(p):
            change = "same inputs, written differently"
        else:
            add, gone = sorted(nm(v) - nm(p)), sorted(nm(p) - nm(v))
            change = "; ".join(x for x in [add and "inputs added: " + ", ".join(add),
                                           gone and "inputs removed: " + ", ".join(gone)] if x)
        since = f" (since {p}; unknown in between)" if p and p != versions[j - 1] else ""
        steps[v] = ((change or what) + (since if change or what == "no change" else ""), bool(change))
        p = v
    return steps


def full_history(lib, api, ver, versions, exists, sigs):
    """Every version of the library, oldest first, as text: what changed from the version before and the new inputs.
    Example (numpy.argmax asked at 1.21):
      1.22 (Dec 2021): inputs added: keepdims -> (a, axis=None, out=None, *, keepdims=<no value>)"""
    e, s = exists.get(api, {}), sigs.get(api, {})
    nm = lambda v: set().union(*[input_names(x) for x in s.get(v, [])])
    steps = version_steps(api, versions, exists, sigs)
    change = {v: what for v, (what, changed) in steps.items() if changed}
    line = {}
    for v, (what, changed) in steps.items():
        show = e.get(v) is True and (changed or not what.startswith("no change"))
        line[v] = f"{v} ({RELEASED[lib][v]}): {what}" + (f" -> {inputs_text(s.get(v, [])) or 'no signature in the data'}" if show else "")
    i = versions.index(ver)
    past, future = versions[:i], versions[i + 1:]
    joined = lambda vs: " · ".join(line[v] for v in vs) or None
    changes = lambda vs: " · ".join(f"{v}: {change[v]}" for v in vs if v in change) or "none"
    here = [v for v in versions if e.get(v) is True]
    return {
        "released": RELEASED[lib][ver],
        "first_version": here[0] if here else None, "last_version": here[-1] if here else None,
        "history_before": joined(past), "history_asked_version": line[ver], "history_after": joined(future),
        "changes_up_to_asked": changes(versions[:i + 1]), "changes_after": changes(future),
        "same_inputs_in_versions": " ".join(v for v in here if s.get(v) and nm(v) == nm(ver)),
    }


def add_history(d, api_col, ver_col, versions, exists, sigs, lib):
    def one(api, ver):
        ver = ".".join(str(ver).split(".")[:2])     # t1 writes 2.0.0, the tables use 2.0
        e, s = exists.get(api, {}), sigs.get(api, {})
        i = versions.index(ver) if ver in versions else None
        before = versions[i - 1] if i else None
        after = versions[i + 1] if i is not None and i + 1 < len(versions) else None
        sig = lambda v: " | ".join(sorted(s.get(v, []))) if v else None
        nm = lambda v: set().union(*[input_names(x) for x in s.get(v, [])])
        return {
            "asked_version": ver,
            "exists_in_versions": " ".join(v for v in versions if e.get(v) is True),
            "version_before": before, "version_after": after,
            "exists_before": e.get(before) if before else None, "exists_after": e.get(after) if after else None,
            "signature_in_asked_version": sig(ver), "signature_before": sig(before), "signature_after": sig(after),
            "signature_changed_before": (sig(before) != sig(ver)) if before and sig(before) else None,
            "signature_changed_after": (sig(after) != sig(ver)) if after and sig(after) else None,
            "inputs_changed_before": (nm(before) != nm(ver)) if before and sig(before) else None,
            "inputs_changed_after": (nm(after) != nm(ver)) if after and sig(after) else None,
            "n_signatures": len({x for v in s for x in s[v]}),
        } | full_history(lib, api, ver, versions, exists, sigs)
    h = pd.DataFrame([one(a, v) for a, v in zip(d[api_col], d[ver_col])], index=d.index)
    return pd.concat([d, h], axis=1)


def main():
    summary = []
    for lib in LIBS:
        versions, exists, sigs = history(lib)
        os.makedirs(f"{ROOT}/all_3_runs_right/{lib}", exist_ok=True)
        for task, (name, reply_col) in TASKS.items():
            runs = {r: pd.read_parquet(f"{ROOT}/{r}/{lib}/eval_scored_{task}_{TAG}_{lib}.parquet").set_index("sample_id")
                    for r in RUNS}
            ok = pd.concat([right(task, runs[r]) for r in RUNS], axis=1).fillna(False).all(axis=1)
            keep = ok[ok].index
            d = runs["run1"].loc[keep].copy()
            for r in RUNS[1:]:
                d[f"reply_{r}"] = runs[r].loc[keep, reply_col]
            d["same_reply_all_runs"] = (d[reply_col] == d.reply_run2) & (d[reply_col] == d.reply_run3)
            api_col, ver_col = ("api_norm", "lib_version") if task == "t1" else ("api", "version")
            d = add_history(d.reset_index(), api_col, ver_col, versions, exists, sigs, lib)
            first = ["sample_id", "library", api_col, "asked_version", "released", "api_type", "first_version",
                     "last_version", "signature_in_asked_version", "history_before", "history_asked_version",
                     "history_after", "changes_up_to_asked", "changes_after", "same_inputs_in_versions"]
            d = d[first + [c for c in d.columns if c not in first]]          # the details first, then everything else
            d.to_parquet(f"{ROOT}/all_3_runs_right/{lib}/all_3_runs_right_{task}_{TAG}_{lib}.parquet", index=False)
            asked = len(right(task, runs["run1"]))
            summary.append({
                "task": name, "lib": lib, "asked": asked, "right 3/3": len(d), "%": round(100 * len(d) / asked, 1),
                "functions": d[api_col].nunique(),
                "constant": (d.api_type == "constant").sum(), "sig_changed": (d.api_type == "sig_changed").sum(),
                "version_specific": (d.api_type == "version_specific").sum(),
                "new in this version": (d.exists_before == False).sum(),          # noqa: E712  (True/False/None column)
                "gone in the next": (d.exists_after == False).sum(),              # noqa: E712
                "sig changed before or after": (d.signature_changed_before.eq(True) | d.signature_changed_after.eq(True)).sum(),
                "same reply 3/3": d.same_reply_all_runs.sum(),
            })

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"Right in all 3 runs · {MODEL} · files in {ROOT}/all_3_runs_right/")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
