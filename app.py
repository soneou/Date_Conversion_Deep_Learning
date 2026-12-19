"""
Real-time demo of the date-conversion model (BiGRU + Bahdanau attention).

    streamlit run app.py

Loads the final model from results_generated/ (trained on the lecturer's data plus the
generated data) and converts whatever you type into YYYYMMDD, live.
"""
import json
import os
import re
import time
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

from date_conversion import (MONTHS, PAD, SOS, TGT_LEN, AttentionSeq2Seq, Vocab, normalize,
                             normalize_basic)

RESULTS = "results_generated"
WEIGHTS = f"{RESULTS}/attention.pt"
YEAR_RANGE = (100, 9999)  # years covered by the training data (see generate_dates.py)
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
WORD_EXAMPLES = ["27 august 1814", "Nov 06, 1700", "feb 17, 613", "27 august 4000"]
NUMERIC_EXAMPLES = ["12/25/2020", "3/7/2020", "2020-12-25"]
CLEANED = ["Saturday May 9 2018", "March 3rd 2001"]      # handled by the cleaning step
OUT_DIST = ["25.12.2020", "25/12/2020", "31 feb 2000"]   # not supported -> warning
# The least confident correct prediction on the 2,400 test dates scores 0.85; unsupported
# formats such as "25.12.2020" score 0.40-0.54.
CONF_THRESHOLD = 0.70

# The formats in the training data (after normalisation).
_MON = "(?:" + "|".join(MONTHS + [m[:3] for m in MONTHS]) + ")"
KNOWN_FORMATS = [re.compile(p) for p in (
    rf"\d{{1,2}} {_MON} \d{{3,4}}",                          # 27 august 1814
    rf"{_MON} \d{{1,2}},? \d{{3,4}}",                        # nov 06, 1700
    r"(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/\d{4}",   # 12/25/2020 (month first)
    r"\d{4}-\d{2}-\d{2}",                                   # 2020-12-25
)]

st.set_page_config(page_title="Date Conversion Demo", page_icon="📅", layout="wide")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_everything(version):  # version = file times, so the cache reloads after retraining
    meta = json.load(open(f"{RESULTS}/metrics.json"))
    itos = meta["data"]["src_vocab"]
    src_vocab = Vocab(itos[2:], itos[:2])          # rebuild exactly the training vocab
    assert src_vocab.itos == itos
    tgt_vocab = Vocab("0123456789", [PAD, SOS])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttentionSeq2Seq(len(src_vocab), len(tgt_vocab))
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    return meta, src_vocab, tgt_vocab, model.to(device).eval(), device


def encode(text, src_vocab, max_len):
    norm = normalize(text)
    ids = src_vocab.encode(norm)
    unknown = sorted({c for c in norm if c not in src_vocab.stoi})
    truncated = len(ids) > max_len
    ids = ids[:max_len]
    x = torch.zeros((1, max_len), dtype=torch.long)
    if ids:
        x[0, :len(ids)] = torch.tensor(ids)
    return x, norm[:max_len], unknown, truncated


@torch.no_grad()
def convert(model, x, tgt_vocab, device):
    t0 = time.perf_counter()
    logits, attn = model(x.to(device), return_attn=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    probs = F.softmax(logits[0], -1)
    conf, ids = probs.max(-1)
    pred = tgt_vocab.decode(ids.tolist())
    return {"pred": pred, "digit_conf": conf.cpu().tolist(), "ms": ms,
            "attn": attn[0].cpu().numpy()}


def find_issues(o, norm, unknown, truncated, max_len):
    """Reasons why a prediction should not be trusted (empty list = looks reliable)."""
    issues = []
    if unknown:
        issues.append(f"characters never seen in training: {' '.join(repr(c) for c in unknown)}")
    if truncated:
        issues.append(f"input longer than {max_len} characters (the longest training input), so it was cut off")
    if not any(f.fullmatch(norm) for f in KNOWN_FORMATS):
        issues.append("this date format is not in the training data")
    bad_years = [int(n) for n in re.findall(r"\d{3,}", norm) if not YEAR_RANGE[0] <= int(n) <= YEAR_RANGE[1]]
    if bad_years:
        issues.append(f"year {bad_years[0]} is outside the training range {YEAR_RANGE[0]}–{YEAR_RANGE[1]}")
    if not readable(o["pred"])[0]:
        issues.append("the output is not a real calendar date")
    conf = min(o["digit_conf"])
    if conf < CONF_THRESHOLD:
        issues.append(f"low confidence ({conf:.0%} on its least certain digit)")
    return issues


def readable(pred):
    try:
        d = date(int(pred[:4]), int(pred[4:6]), int(pred[6:8]))
        return True, f"{d.day} {MONTH_NAMES[d.month - 1]} {d.year}"
    except ValueError:
        return False, "not a real calendar date"


def attention_figure(attn, chars, pred):
    L = max(1, len(chars))
    fig, ax = plt.subplots(figsize=(max(4, 0.42 * L + 1.2), 3.6))
    ax.imshow(attn[:, :L], cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(L)); ax.set_xticklabels(["␣" if c == " " else c for c in chars])
    ax.set_yticks(range(TGT_LEN))
    ax.set_yticklabels([f"{d}  ({lbl})" for d, lbl in zip(pred, ["Y"] * 4 + ["M"] * 2 + ["D"] * 2)])
    ax.set_xlabel("input character"); ax.set_ylabel("output digit")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
try:
    version = tuple(os.path.getmtime(f) for f in (f"{RESULTS}/metrics.json", WEIGHTS))
    meta, src_vocab, tgt_vocab, model, device = load_everything(version)
except FileNotFoundError:
    st.error("Trained model not found. Run `python generate_dates.py` and then "
             "`python date_conversion.py --extra generated --out results_generated`.")
    st.stop()
max_len = meta["data"]["max_src_len"]

with st.sidebar:
    st.header("BiGRU + Attention")
    res = meta["results"]
    st.metric("Lecturer's test set (exact match)", f"{res['exact_match']:.2%}")
    st.metric("Generated test set (exact match)", f"{res['generated_test']['exact_match']:.2%}")
    st.caption(f"{res['params']:,} parameters · running on **{device.type.upper()}**")
    st.divider()
    show_attn = st.toggle("Show attention map", value=True)
    with st.expander("Formats seen in training"):
        st.caption(f"d = day, m = month number, y = year digit; years {YEAR_RANGE[0]}–{YEAR_RANGE[1]}. "
                   "Slash dates are read month first (US).")
        fmts = sorted({f.lower() for f, _ in meta["data"]["formats"]}) + ["mm/dd/yyyy", "m/d/yyyy", "yyyy-mm-dd"]
        st.code("\n".join(fmts), language=None)

st.title("📅 Date Conversion: real-time demo")
st.write("Type a date. The model converts it to `YYYYMMDD` as you type.")

if "text" not in st.session_state:
    st.session_state.text = "27 august 1814"


def set_text(t):
    st.session_state.text = t


def example_buttons(title, examples):
    st.caption(title)
    for col, ex in zip(st.columns(4), examples):
        col.button(ex, on_click=set_text, args=(ex,), width="stretch")


c1, c2 = st.columns(2)
with c1:
    example_buttons("Dates written in words", WORD_EXAMPLES)
    example_buttons("Numeric dates", NUMERIC_EXAMPLES)
with c2:
    example_buttons("Cleaned automatically (weekday / ordinal suffix removed)", CLEANED)
    example_buttons("Not supported (the app flags these as unreliable)", OUT_DIST)

tab_single, tab_batch = st.tabs(["Single date", "Batch"])

with tab_single:
    text = st.text_input("Date", key="text", placeholder="e.g. Nov 06, 1700")
    if not text.strip():
        st.info("Enter a date to convert.")
    else:
        x, norm, unknown, truncated = encode(text, src_vocab, max_len)
        st.caption(f"Model input after normalisation: `{norm}`")
        if normalize(text) != normalize_basic(text):
            st.info(f"🧹 Cleaned before the model: `{normalize_basic(text)}` → `{normalize(text)}` "
                    "(weekday names and ordinal suffixes such as *3rd* carry no date information and "
                    "never occur in the training data).")

        o = convert(model, x, tgt_vocab, device)
        p = o["pred"]
        issues = find_issues(o, norm, unknown, truncated, max_len)
        if issues:
            st.error("**⚠️ Not reliable.** The answer below may be wrong:\n\n" + "\n".join(f"- {i}" for i in issues))
        else:
            st.success("**✅ Reliable.** The input matches a training format and the model is confident.")

        left, right = st.columns([2, 3])
        with left.container(border=True):
            st.markdown(f"<div style='font-size:2.2rem;font-family:monospace;letter-spacing:.08em'>"
                        f"{p[:4]}<span style='opacity:.45'>·</span>{p[4:6]}"
                        f"<span style='opacity:.45'>·</span>{p[6:]}</div>", unsafe_allow_html=True)
            st.markdown(("⚠️ " if issues else "✅ ") + readable(p)[1])
            conf = min(o["digit_conf"])
            st.progress(conf, text=f"Confidence (lowest digit): {conf:.1%}")
            st.caption(f"{o['ms']:.1f} ms")
            with st.expander("Per-digit confidence"):
                st.dataframe(pd.DataFrame({
                    "Digit": list(p),
                    "Field": ["year"] * 4 + ["month"] * 2 + ["day"] * 2,
                    "Confidence": [f"{c:.1%}" for c in o["digit_conf"]]}),
                    hide_index=True, width="stretch")
        if show_attn:
            with right:
                st.markdown("**Where the model looks**")
                st.caption("Each row is one output digit; brighter cells are the input characters it attended to.")
                fig = attention_figure(o["attn"], norm, p)
                st.pyplot(fig, width="content")
                plt.close(fig)

with tab_batch:
    st.write("One date per line. Optionally add the expected answer after `#`, as in the data file "
             "(`27 august 1814 # 18140827`), to score the model.")
    batch = st.text_area("Dates", height=200,
                         value="27 august 1814 # 18140827\nNov 06, 1700 # 17001106\n"
                               "feb 17, 613 # 06130217\n2020-12-25 # 20201225\n25.12.2020 # 20201225")
    if st.button("Convert all", type="primary"):
        rows, hits = [], []
        for line in batch.splitlines():
            src, _, gold = (part.strip() for part in line.partition("#"))
            if not src:
                continue
            x, norm, unknown, truncated = encode(src, src_vocab, max_len)
            o = convert(model, x, tgt_vocab, device)
            row = {"Input": src, "Prediction": o["pred"]}
            if gold:
                hits.append(o["pred"] == gold)
                row.update({"Expected": gold, "Correct": "✅" if hits[-1] else "❌"})
            row["Check"] = "⚠️ unreliable" if find_issues(o, norm, unknown, truncated, max_len) else "reliable"
            rows.append(row)
        if rows:
            st.dataframe(pd.DataFrame(rows).fillna(""), hide_index=True, width="stretch")
        if hits:
            st.write(f"**Accuracy on these lines:** {sum(hits)} of {len(hits)} ({sum(hits) / len(hits):.0%})")
