"""Written by us (not part of the paper's code).

THE ANCHOR EXPERIMENT: does the model use the VERSION in the question, and how does that information travel inside it?
It copies the methods of "Tracing How Language Models Integrate Temporal Anchors into Factual Recall" (arXiv 2611.01945,
Niwa, Kaneko, Inui): there a year ("In 2010, Cristiano Ronaldo played for") changes the right answer; here a library
version ("numpy 1.21" vs "numpy 1.22") changes the right answer.

Two steps:
    uv run python scripts/anchor.py items                          # any computer: picks the questions -> out/anchor/items.parquet
    uv run python scripts/anchor.py run                            # GPU: Llama 3.1 8B (the paper's model) -> out/anchor/<model>/
    uv run python scripts/anchor.py run --model Qwen/Qwen3.5-9B    # another model
    uv run python scripts/anchor.py run --limit 3 --min-effect -100 --out out/anchor_timing   # time a small sample

WHAT GETS ASKED (items). Only real questions of the benchmark, with the exact text it sent (out/qwen3.5-9b/run1/, all 3 models
were sent the same text); only the version number in the question is changed.
  SR (t3):   every function whose input NAMES change between two next-door versions asked in SR (1,641 changes). Two right
             answers, like the paper's two years: numpy.argmax at 1.21 = (a, axis, out), at 1.22 = (a, axis, out, keepdims).
             The reply is written for the model up to where the two answers split ("argmax(a, axis=None, out=None"), and we
             read which next word it prefers: ")" (the 1.21 answer) or ", keepdims" (the 1.22 answer).
             Two wordings: "paper" = the benchmark's text (the function name comes BEFORE the version) and "version first"
             ("In numpy 1.21, write the full ... signature of `numpy.argmax`."), the anchor paper's word order. A word can only
             read words before it, so in "paper" wording the function name can't see the version.
  API-I (t2), API-C (t1): every function that is ADDED or REMOVED between two next-door versions (the paper's table says
             True in one, False in the other), asked with the benchmark's question at the version where it exists. One right
             answer: the function's name. We read how likely the model is to start it, in the version where it exists vs the
             version where it doesn't. Plus "controls": functions that never changed (the same number), where the version
             shouldn't matter at all.
  Left out: functions with 2+ signatures in a version (can't tell which answer is right), and the 50 numpy.random functions
  the paper's table wrongly marks REMOVED in numpy 2.0.

WHAT THE MODEL DOES (run). No text is generated: one pass of the model over the question gives its preference for the next word.
  1. behaviour: every item asked at EVERY version of its library (not only the two next to the change).
       SR score  = logit(new answer's next word) - logit(old answer's next word). > 0 = prefers the new version's answer.
       API score = log-probability of the first piece of the right name. Higher = more likely to say it.
  2. inside the model, for every change where the version moves the score the right way by at least --min-effect:
       reference run = the version where the answer is the one we score (SR: the newer version; API: where it exists);
       contrast run  = the other version.
       patching (the paper's "subject-state patching", §4.2): run the contrast question, but at one layer replace the hidden
         state at one position with the reference run's. Done for every layer, at 2 positions: the last word of the subject
         (SR: the function name; API-I / API-C: the description) and the final position (where the answer is decided).
         recovery = (patched score - contrast score) / (reference score - contrast score): 0 = nothing moved, 1 = all of it.
       knockout (the paper's §4.1): run the reference question, but stop the subject / the final position / the rest of the
         text from looking at the version, in a window of 9 layers (the paper's); reported as the change in probability of
         the right next word. Qwen3.5 only has normal attention in 8 of its 32 layers (the other 24 are "linear attention",
         which can't block one word from another), so for Qwen the knockout only covers those 8.
       MLPs at the final position (simplified from the paper's §4.3.2): in the contrast run, put in the reference run's MLP
         outputs at the final position, in all layers, or only the upper half.
       route isolation (the paper's route test): in the reference run, in every layer, no word after the version may look at it except
         the subject only / the final position only / both / none. Gain of a route = its score minus the 'none' score; the paper
         finds subject gain + final gain = both gain (two routes that add up). Needs normal attention in every layer: Llama yes,
         Qwen3.5 no (only 8 of 32 layers), so for Qwen these rows only block those 8.
  Not done (yet): the paper's head ablation and value injection.
  The paper used Llama 3.1 8B (and 3 others), so we start with Llama: RedHatAI/Llama-3.1-8B-Instruct, the byte-identical copy of
  Meta's model the benchmark runs used. Llama writes every version with the same number of tokens ('1', '.', '21').

OUTPUT, out/anchor/<model>/ (one file per piece, so a stopped run carries on where it stopped):
  behaviour/<task>_<lib>_<n>.parquet       one row per item x version x wording
  inside/<task>_<lib>_<n>.parquet          one row per change x wording x intervention x layer
  timing.txt                               seconds per model pass and the time the whole run needs
anchor_excel.py turns them into anchor_experiment.xlsx.
"""
import argparse
import json
import os
import re
import sys
import time

import pandas as pd

from all_runs_right import LIBS, history, input_list

ITEMS = "out/anchor/items.parquet"
SRC = "qwen3.5-9b"          # the exact question texts come from this model's run1 (every model got the same text)
TASKS = {"t1": "API-C L2", "t2": "API-I", "t3": "SR"}
VERSION_RE = {"t1": r"# requires: \w+==(\d+\.\d+)\.0", "t2": r"library, version (\d+\.\d+)\.",
              "t3": r"as it appears in \w+ (\d+\.\d+)\."}
SR_Q = re.compile(r"Write the full function/method signature of `(.+?)` as it appears in (\w+) (\d+\.\d+)\. (.*)", re.S)
FORMS = {"t1": ["paper"], "t2": ["paper"], "t3": ["paper", "version first"]}
WINDOW = 9                  # knockout window, layers (the paper's: center +- 4)
PIECE = 100                 # items per saved file


# --- 1. items ------------------------------------------------------------------------------------------------------
def split_params(sig):
    """The text between the outer ( ) cut at the top-level commas: "f(a, b=(1, 2), *, c)" -> ["a", "b=(1, 2)", "*", "c"]."""
    if "(" not in sig:
        return []
    out, cur, depth, quote = [], "", 0, None
    for ch in sig[sig.find("(") + 1:]:
        if quote:
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        cur += ch
    return [p for p in out + [cur.strip()] if p]


def sr_reply(api, sig_old, la, lb):
    """The reply written for the model up to where the two answers split, and how each answer goes on from there.
    numpy.argmax, (a, axis=None, out=None) -> (..., keepdims): "argmax(a, axis=None, out=None", ")", ", keepdims"."""
    k = 0
    while k < min(len(la), len(lb)) and la[k] == lb[k]:
        k += 1
    shared = []
    if k:
        for p in split_params(sig_old):
            shared.append(p)
            if input_list(f"f({p})") == [la[k - 1]]:
                break
    go_on = lambda names: (", " if k else "") + names[k] if k < len(names) else ")"
    return api.split(".")[-1] + "(" + ", ".join(shared), go_on(la), go_on(lb)


def questions(lib, t, ids):
    """The exact 4 messages sent for these sample_ids."""
    out = {}
    with open(f"out/{SRC}/run1/{lib}/eval_sent_received_{t}_spark_{SRC}_{lib}.jsonl") as fh:
        for x in map(json.loads, fh):
            if x["sample_id"] in ids:
                out[x["sample_id"]] = [m["content"] for m in x["request"]["messages"]]
    return out


def make_items():
    rows, skipped = [], {"2+ signatures": 0, "no question at that version": 0, "numpy.random (data problem)": 0}
    for lib in LIBS:
        versions, exists, sigs = history(lib)
        scored = {t: pd.read_parquet(f"out/{SRC}/run1/{lib}/eval_scored_{t}_spark_{SRC}_{lib}.parquet") for t in TASKS}
        scored["t1"] = scored["t1"][scored["t1"].t1_L2_raw.notna()]
        for t in TASKS:
            d = scored[t].rename(columns={"api_norm": "api", "lib_version": "version"})
            d["version"] = d.version.map(lambda v: ".".join(str(v).split(".")[:2]))
            first_q = d.sort_values("sample_id").drop_duplicates(["api", "version"]).set_index(["api", "version"])
            found = []
            if t == "t3":
                for api, vs in d.groupby("api").version:
                    av = [v for v in versions if v in set(vs)]
                    for a, b in zip(av, av[1:]):
                        sa, sb = sigs.get(api, {}).get(a, []), sigs.get(api, {}).get(b, [])
                        if not sa or not sb:
                            continue
                        la, lb = input_list(sa[0]), input_list(sb[0])
                        if len(sa) > 1 or len(sb) > 1:
                            skipped["2+ signatures"] += set(input_list(sa[0])) != set(input_list(sb[0]))
                            continue
                        if set(la) == set(lb):
                            continue
                        prefix, go_old, go_new = sr_reply(api, sa[0], la, lb)
                        found.append(dict(api=api, kind=first_q.loc[(api, a)].api_type, change=change_type(la, lb),
                                          v_ref=b, v_ctr=a, ask_at=a, sample_id=first_q.loc[(api, a)].sample_id,
                                          answer="", reply=prefix, go_ref=go_new, go_ctr=go_old,
                                          inputs_ref=", ".join(lb), inputs_ctr=", ".join(la)))
            else:
                asked = set(d.api)
                for api in sorted(asked):
                    e = exists.get(api, {})
                    for a, b in zip(versions, versions[1:]):
                        if not isinstance(e.get(a), bool) or not isinstance(e.get(b), bool) or e[a] == e[b]:
                            continue
                        here, gone = (a, b) if e[a] else (b, a)
                        if lib == "numpy" and api.startswith("numpy.random.") and b == "2.0":
                            skipped["numpy.random (data problem)"] += 1
                            continue
                        # the benchmark's question about this function at the version nearest to `here` where it exists
                        # (only the version number in it gets changed, so which version it came from doesn't matter much)
                        asked_at = [v for v in versions if (api, v) in first_q.index and e.get(v) is True]
                        if not asked_at:
                            skipped["no question at that version"] += 1
                            continue
                        near = min(asked_at, key=lambda v: abs(versions.index(v) - versions.index(here)))
                        q = first_q.loc[(api, near)]
                        found.append(dict(api=api, kind=q.api_type, change="ADDED" if e[b] else "REMOVED", v_ref=here, v_ctr=gone,
                                          ask_at=near, sample_id=q.sample_id, answer=api.split(".")[-1], reply="",
                                          go_ref="", go_ctr="", inputs_ref="", inputs_ctr=""))
                # controls: never-changed functions, as many as the changes, picked with seed 42
                const = first_q[first_q.api_type == "constant"].reset_index()
                const = const.drop_duplicates("api").sample(n=min(len(found), const.api.nunique()), random_state=42)
                found += [dict(api=q.api, kind="constant", change="control (never changed)", v_ref=q.version, v_ctr="",
                               ask_at=q.version, sample_id=q.sample_id, answer=q.api.split(".")[-1], reply="",
                               go_ref="", go_ctr="", inputs_ref="", inputs_ctr="") for q in const.itertuples()]
            msgs = questions(lib, t, {x["sample_id"] for x in found})
            for x in found:
                rows.append(dict(task=t, library=lib, **x, messages=json.dumps(msgs[x["sample_id"]])))
    items = pd.DataFrame(rows)
    items.insert(0, "item", range(len(items)))
    os.makedirs(os.path.dirname(ITEMS), exist_ok=True)
    items.to_parquet(ITEMS, index=False)
    print(f"wrote {ITEMS}: {len(items):,} items")
    print(items.groupby(["task", "library", items.change.str.startswith("control")]).size().rename("items").to_string())
    print("left out:", skipped)


def change_type(a, b):
    if not a:
        return "inputs added (it had none)"
    if b[:len(a)] == a:
        return "inputs added at the end"
    if a[:len(b)] == b:
        return "inputs removed from the end"
    return "changed in the middle or renamed"


# --- 2. the model --------------------------------------------------------------------------------------------------
STATE = {"patch": {}, "mlp": {}, "ko": {}, "keep": None}      # what to change in the current batch: {layer: [(row, positions, ...)]}


def load_model(name):
    import torch
    from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import sdpa_mask

    def knockout_attention(module, query, key, value, attention_mask, **kw):
        """Normal attention (PyTorch's), except that some words can't look at some other words (the knockout)."""
        todo = STATE["ko"].get(getattr(module, "layer_idx", -1))
        if todo:
            b, q, k = query.shape[0], query.shape[2], key.shape[2]
            if attention_mask is None:
                m = torch.ones(q, k, dtype=torch.bool, device=query.device).tril(k - q)[None, None]
            elif attention_mask.dtype == torch.bool:
                m = attention_mask[:, :, :, :k]
            else:
                m = attention_mask[:, :, :, :k] == 0
            m = m.expand(b, 1, q, k).clone()
            for row, frm, to in todo:
                m[row, 0, frm[:, None], to[None, :]] = False
            attention_mask = m
            kw.pop("is_causal", None)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

    AttentionInterface.register("anchor", knockout_attention)
    AttentionMaskInterface.register("anchor", sdpa_mask)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="anchor").to(device).eval()
    n = model.config.get_text_config().num_hidden_layers
    layers = next(m for k, m in model.named_modules() if k.endswith("layers") and isinstance(m, torch.nn.ModuleList) and len(m) == n)
    types = getattr(model.config.get_text_config(), "layer_types", None) or ["full_attention"] * n

    def after_layer(i):
        def hook(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            for row, pos, vec in STATE["patch"].get(i, []):
                h[row, pos] = vec
            if STATE["keep"] is not None:          # keep each layer's output (row 0) for patching later
                STATE["keep"].append(h[0].clone())
        return hook

    def after_mlp(i):
        def hook(_, __, out):
            for row, pos, vec in STATE["mlp"].get(i, []):
                out[row, pos] = vec
        return hook

    mlp_out = {}

    def keep_mlp(i):
        def hook(_, __, out):
            mlp_out[i] = out[0, -1].clone()
        return hook

    for i, layer in enumerate(layers):
        layer.register_forward_hook(after_layer(i))
        layer.mlp.register_forward_hook(after_mlp(i))
        layer.mlp.register_forward_hook(keep_mlp(i))
    # the last step (hidden state -> a score for every word) in 32-bit: in the model's own 16-bit, scores move in steps of 1/8
    STATE["unembed"] = model.get_output_embeddings().weight.float()
    STATE["cap"] = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    return tok, model, device, n, types, mlp_out


def render(tok, item, version, form, model_name):
    """The full text the model reads (its own chat format, thinking off) for this item at this version, and where the
    version, the subject and the rest of the question are in it (character positions)."""
    msgs, t = json.loads(item.messages), item.task
    q = msgs[3]
    m = re.search(VERSION_RE[t], q)
    q = q[:m.start(1)] + version + q[m.end(1):]
    if form == "version first":
        fs = SR_Q.match(msgs[1])
        msgs[1] = f"In {fs[2]} {fs[3]}, write the full function/method signature of `{fs[1]}`. {fs[4]}"
        x = SR_Q.match(q)
        q = f"In {x[2]} {x[3]}, write the full function/method signature of `{x[1]}`. {x[4]}"
    chat = [{"role": r, "content": c} for r, c in zip(["system", "user", "assistant", "user"], msgs[:3] + [q])]
    extra = {"date_string": "26 Jul 2024"} if "llama" in model_name.lower() else {}
    text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False, **extra) + item.reply
    at = text.rfind(q)
    if form == "paper":
        vs = at + m.start(1)
        version_span = (vs, vs + len(version) + (2 if t == "t1" else 0))
    else:
        vs = at + q.find(version)
        version_span = (vs, vs + len(version))
    if t == "t3":
        s = at + q.find(f"`{item.api}`") + 1
        subject = (s, s + len(item.api))
    elif t == "t2":
        subject = (at + q.find("API path:"), at + len(q))
    else:
        start = q.find("# Documentation")
        end = start
        for line in q[start:].split("\n"):
            if not line.startswith("#"):
                break
            end += len(line) + 1
        subject = (at + start, at + end - 1)
    return text, version_span, subject, at + len(q)


def encode(tok, text, item):
    """Token ids up to the decision point, and the token(s) we score there.
    SR: the first token where the two answers split -> (ids, ref_token, ctr_token). API: (ids, first token of the name, None)."""
    if item.task == "t3":
        a = tok(text + item.go_ref, add_special_tokens=False, return_offsets_mapping=True)
        b = tok(text + item.go_ctr, add_special_tokens=False)["input_ids"]
    else:
        a = tok(text + item.answer, add_special_tokens=False, return_offsets_mapping=True)
        b = tok(text, add_special_tokens=False)["input_ids"] + [None]
    ids = a["input_ids"]
    i = next(k for k in range(len(ids)) if k >= len(b) or ids[k] != b[k])
    return ids[:i], a["offset_mapping"][:i], ids[i], (b[i] if item.task == "t3" else None)


def no_split(item):
    """SR changes where one input name is the start of the other (`from` vs `from_`, `model` vs `model_proto`): the two
    answers share every token up to the end of the shorter name, so there is no single next token to compare. Skipped
    (39 of 1,641: scipy 35, torch 4). Skipped inside the loops, not removed from the items, so finished pieces stay valid."""
    return item.task == "t3" and (item.go_ref.startswith(item.go_ctr) or item.go_ctr.startswith(item.go_ref))


def tokens_in(offsets, span):
    return [k for k, (s, e) in enumerate(offsets) if s < span[1] and e > span[0] and e > s]


def score(logits, c_ref, c_ctr):
    """SR: logit(reference answer's token) - logit(contrast answer's token). API: log-probability of the name's first token."""
    import torch
    if c_ctr is not None:
        return (logits[:, c_ref] - logits[:, c_ctr]).float()
    return torch.log_softmax(logits.float(), -1)[:, c_ref]


def forward(model, ids, n_rows=1, hidden=False):
    """One pass of the model: the score of every word at the last position (32-bit), and the hidden states if asked."""
    import torch
    x = torch.tensor([ids] * n_rows, device=model.device)
    with torch.no_grad():
        out = model.get_decoder()(input_ids=x, output_hidden_states=hidden, use_cache=False)
        logits = out.last_hidden_state[:, -1].float() @ STATE["unembed"].T
        if STATE["cap"]:
            logits = STATE["cap"] * torch.tanh(logits / STATE["cap"])
    return logits, (out.hidden_states if hidden else None)


def save(df, path):
    """Write under another name first, so a stopped run never leaves a half-written piece."""
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def run(args):
    import torch
    items = pd.read_parquet(ITEMS)
    if args.tasks:
        items = items[items.task.isin(args.tasks.split(","))]
    if args.limit:
        items = items.sample(frac=1, random_state=42).groupby(["task", "library", items.change.str.startswith("control")]).head(
            args.limit).sort_values("item")
    folder = os.path.join(args.out, args.model.split("/")[-1].lower())
    os.makedirs(f"{folder}/behaviour", exist_ok=True)
    os.makedirs(f"{folder}/inside", exist_ok=True)
    tok, model, device, n_layers, types, mlp_out = load_model(args.model)
    # sliding_attention (Gemma) = normal attention over the last ~1,000 words: words can be blocked there too. Not in linear attention (Qwen).
    full_layers = [i for i, t in enumerate(types) if t in ("full_attention", "sliding_attention")]
    print(f"model {args.model} on {device}: {n_layers} layers, normal attention in {len(full_layers)}", flush=True)
    clock = {"behaviour passes": 0, "behaviour s": 0.0, "inside passes": 0, "inside s": 0.0, "changes inside": 0}
    versions = {lib: history(lib)[0] for lib in LIBS}

    # 1. behaviour: every item at every version
    for (t, lib), d in items.groupby(["task", "library"]):
        for p0 in range(0, len(d), PIECE):
            path = f"{folder}/behaviour/{t}_{lib}_{p0 // PIECE:03d}.parquet"
            if os.path.exists(path):
                continue
            rows, t0 = [], time.time()
            for item in d.iloc[p0:p0 + PIECE].itertuples():
                if no_split(item):
                    continue
                for form in FORMS[t]:
                    for v in versions[lib]:
                        text, *_ = render(tok, item, v, form, args.model)
                        ids, _, c_ref, c_ctr = encode(tok, text, item)
                        logits, _ = forward(model, ids)
                        top = int(logits[0].argmax())
                        rows.append(dict(item=item.item, form=form, version=v, score=float(score(logits, c_ref, c_ctr)[0]),
                                         top_is_ref=top == c_ref, top_is_ctr=c_ctr is not None and top == c_ctr,
                                         tokens=len(ids), ref_token=tok.decode([c_ref]),
                                         ctr_token=tok.decode([c_ctr]) if c_ctr is not None else ""))
                        clock["behaviour passes"] += 1
            save(pd.DataFrame(rows), path)
            clock["behaviour s"] += time.time() - t0
            print(f"behaviour {t} {lib} piece {p0 // PIECE}: {len(rows)} passes, {time.time() - t0:.0f} s", flush=True)

    # 2. inside the model, for the changes where the version moves the score the right way enough
    beh = pd.concat([pd.read_parquet(f"{folder}/behaviour/{f}") for f in sorted(os.listdir(f"{folder}/behaviour")) if f.endswith(".parquet")])
    for (t, lib), d in items[~items.change.str.startswith("control")].groupby(["task", "library"]):
        for p0 in range(0, len(d), PIECE):
            path = f"{folder}/inside/{t}_{lib}_{p0 // PIECE:03d}.parquet"
            if os.path.exists(path):
                continue
            rows, t0 = [], time.time()
            for item in d.iloc[p0:p0 + PIECE].itertuples():
                if no_split(item):
                    continue
                for form in FORMS[t]:
                    b = beh[(beh["item"] == item.item) & (beh.form == form)].set_index("version").score
                    if b.get(item.v_ref, 0) - b.get(item.v_ctr, 0) < args.min_effect:
                        continue
                    rows += inside(tok, model, item, form, n_layers, full_layers, mlp_out, args, clock)
                    clock["changes inside"] += 1
            save(pd.DataFrame(rows, columns=["item", "form", "what", "where", "layer", "score", "p_ref"]), path)
            clock["inside s"] += time.time() - t0
            print(f"inside {t} {lib} piece {p0 // PIECE}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    timing(folder, items, beh, clock, args, n_layers)


def inside(tok, model, item, form, n_layers, full_layers, mlp_out, args, clock):
    """Patching, MLPs and knockout for one change (reference version vs contrast version)."""
    import torch
    runs = {}
    for side, v in (("ref", item.v_ref), ("ctr", item.v_ctr)):
        text, vspan, sspan, qend = render(tok, item, v, form, args.model)
        ids, off, c_ref, c_ctr = encode(tok, text, item)
        STATE["keep"] = []
        logits, _ = forward(model, ids)
        hs, STATE["keep"] = [None] + STATE["keep"], None      # hs[layer + 1] = the output of that layer
        vpos, spos = tokens_in(off, vspan), tokens_in(off, sspan)
        rest = [k for k in range(vpos[-1] + 1, len(ids) - 1) if k not in spos]
        runs[side] = dict(ids=ids, hs=hs, mlp=dict(mlp_out), base=score(logits, c_ref, c_ctr)[0],
                          p=torch.softmax(logits.float(), -1)[0, c_ref], v=vpos, s=spos, rest=rest, c=(c_ref, c_ctr))
        clock["inside passes"] += 1
    ref, ctr = runs["ref"], runs["ctr"]
    out = [dict(item=item.item, form=form, what="baseline", where=side, layer=-1, score=float(r["base"]), p_ref=float(r["p"]))
           for side, r in runs.items()]
    dev = model.device

    def batch(ids, specs):
        """specs: one dict per row -> (what, where, layer, {patch|mlp|ko: {layer: [(positions, ...)]}})."""
        for b0 in range(0, len(specs), args.batch):
            chunk = specs[b0:b0 + args.batch]
            for k in ("patch", "mlp", "ko"):
                STATE[k] = {}
            for row, (_, _, _, change) in enumerate(chunk):
                for k, per_layer in change.items():
                    for layer, items_ in per_layer.items():
                        STATE[k].setdefault(layer, []).extend((row, *x) for x in items_)
            logits, _ = forward(model, ids, n_rows=len(chunk))
            for k in ("patch", "mlp", "ko"):
                STATE[k] = {}
            s = score(logits, *runs["ref"]["c"])
            p = torch.softmax(logits.float(), -1)[:, runs["ref"]["c"][0]]
            for row, (what, where, layer, _) in enumerate(chunk):
                out.append(dict(item=item.item, form=form, what=what, where=where, layer=layer, score=float(s[row]), p_ref=float(p[row])))
            clock["inside passes"] += len(chunk)

    t = lambda xs: torch.tensor(xs, device=dev)
    specs = []
    for layer in range(n_layers):          # patching: reference hidden state into the contrast run, one layer at a time
        for where, pr, pc in (("subject (last word)", ref["s"][-1], ctr["s"][-1]), ("final position", len(ref["ids"]) - 1, len(ctr["ids"]) - 1)):
            specs.append(("patch", where, layer, {"patch": {layer: [(pc, ref["hs"][layer + 1][pr])]}}))
    last_c = len(ctr["ids"]) - 1
    for where, ls in (("all layers", range(n_layers)), ("upper half", range(n_layers // 2, n_layers))):
        specs.append(("MLPs at final position", where, -1, {"mlp": {i: [(last_c, ref["mlp"][i])] for i in ls}}))
    batch(ctr["ids"], specs)
    # check: the reference state put in at the final position after the last layer must give the reference score exactly
    last = next(o["score"] for o in out if o["what"] == "patch" and o["where"] == "final position" and o["layer"] == n_layers - 1)
    if abs(last - float(ref["base"])) > 1e-2 * max(1.0, abs(float(ref["base"]))):
        print(f"CHECK FAILED item {item.item}: patched {last:.4f} vs reference {float(ref['base']):.4f}", flush=True)
    specs = []
    for center in range(n_layers):         # knockout in the reference run: these words can't look at the version
        window = [i for i in range(center - WINDOW // 2, center + WINDOW // 2 + 1) if i in full_layers]
        for where, frm in (("subject", ref["s"]), ("final position", [len(ref["ids"]) - 1]), ("rest of the question", ref["rest"])):
            if frm:
                specs.append(("knockout", where, center, {"ko": {i: [(t(frm), t(ref["v"]))] for i in window}}))
    # route isolation (the paper's route test): in the reference run, NO word after the version may look at it, except the chosen ones,
    # in every layer. none = nobody; subject only; final only; both. (full = nobody blocked = the reference baseline.)
    last_r = len(ref["ids"]) - 1
    for where, allowed in (("none", []), ("subject only", ref["s"]), ("final position only", [last_r]),
                           ("subject and final position", ref["s"] + [last_r])):
        frm = [k for k in range(ref["v"][-1] + 1, len(ref["ids"])) if k not in allowed]
        if frm:
            specs.append(("route isolation", where, -1, {"ko": {i: [(t(frm), t(ref["v"]))] for i in full_layers}}))
    batch(ref["ids"], specs)
    return out


def timing(folder, items, beh, clock, args, n_layers):
    """How long the whole run takes for this model, from the speed measured here."""
    every = pd.read_parquet(ITEMS)
    n_ver = {lib: len(history(lib)[0]) for lib in LIBS}
    n_beh = sum(len(FORMS[t]) * n_ver[l] for t, l in zip(every.task, every.library))
    # share of changes whose effect is >= 1 (the default --min-effect), from the behaviour measured here
    eff = beh.merge(items[["item", "v_ref", "v_ctr"]], on="item")
    eff = eff[eff.v_ctr != ""]
    ref = eff[eff.version == eff.v_ref].set_index(["item", "form"]).score
    ctr = eff[eff.version == eff.v_ctr].set_index(["item", "form"]).score
    passed = float(((ref - ctr.reindex(ref.index)) >= 1.0).mean()) if len(ref) else 0.0
    n_changes = sum(len(FORMS[t]) for t in every[~every.change.str.startswith("control")].task)
    per_b = clock["behaviour s"] / max(1, clock["behaviour passes"])
    per_c = clock["inside s"] / max(1, clock["changes inside"])
    lines = [f"model {args.model}, {n_layers} layers, batch {args.batch}",
             f"behaviour: {clock['behaviour passes']:,} passes in {clock['behaviour s']:.0f} s = {per_b:.3f} s each",
             f"inside: {clock['changes inside']} changes ({clock['inside passes']:,} passes) in {clock['inside s']:.0f} s = {per_c:.1f} s per change",
             f"share of changes with effect >= 1 (they go inside with the default --min-effect 1): {passed:.0%}",
             f"WHOLE RUN: behaviour {n_beh:,} passes = {n_beh * per_b / 3600:.1f} h; inside about {passed * n_changes:,.0f} changes = "
             f"{passed * n_changes * per_c / 3600:.1f} h; total {(n_beh * per_b + passed * n_changes * per_c) / 3600:.1f} h",
             f"(if ALL {n_changes:,} changes went inside: {n_changes * per_c / 3600:.1f} h more)"]
    if not (clock["behaviour passes"] and clock["changes inside"]):      # a resumed run measured only one step: no total to give
        lines = lines[:3]
    open(f"{folder}/timing.txt", "a").write("\n".join([time.strftime("%Y-%m-%d %H:%M"), *lines]) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["items", "run"])
    ap.add_argument("--model", default="RedHatAI/Llama-3.1-8B-Instruct")
    ap.add_argument("--out", default="out/anchor")
    ap.add_argument("--tasks", default="", help="e.g. t3 or t1,t2 (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="only this many items per task and library (for timing)")
    ap.add_argument("--min-effect", type=float, default=1.0, help="go inside the model only if the version moves the score this much")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    sys.exit(make_items() if a.step == "items" else run(a))
