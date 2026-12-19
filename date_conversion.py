"""
Date Conversion with a Sequence Model
=====================================
Translate human-written dates (e.g. "27 august 1814", "Nov 06, 1700") into the
canonical machine format YYYYMMDD (e.g. "18140827") using a character-level
sequence-to-sequence model: a bidirectional GRU encoder and a GRU decoder with
Bahdanau (additive) attention.

Usage:
    python date_conversion.py                                          # lecturer's data only
    python date_conversion.py --extra generated --out results_generated  # + generated data
"""
import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from datetime import date

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Data preparation
# ---------------------------------------------------------------------------
PAD, UNK, SOS = "<pad>", "<unk>", "<sos>"
TGT_LEN = 8  # YYYYMMDD is always 8 characters -> no EOS token needed

MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]


WEEKDAY_RE = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                        r"mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\b\.?,?")
ORDINAL_RE = re.compile(r"\b(\d{1,2})(st|nd|rd|th)\b")
OF_RE = re.compile(r"\b(\d{1,2}) of\b")


def normalize(text: str) -> str:
    """Lowercase, trim and collapse whitespace; drop text that carries no date information.

    The two cleaning steps (weekday names, ordinal suffixes such as "3rd" / "21 of")
    never match anything in date_data.txt, so the training data is unchanged. They only
    help hand-typed inputs such as "Saturday May 9 2018" or "March 3rd 2001" reach a
    format the model has learned.
    """
    s = text.strip().lower()
    s = WEEKDAY_RE.sub(" ", s)          # "saturday may 9 2018" -> "may 9 2018"
    s = ORDINAL_RE.sub(r"\1", s)        # "march 3rd 2001"      -> "march 3 2001"
    s = OF_RE.sub(r"\1", s)             # "21 of august 2016"   -> "21 august 2016"
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(" ,")


def normalize_basic(text: str) -> str:
    """The original normalisation (lower-case, trim, collapse spaces), kept for comparison."""
    return re.sub(r"\s+", " ", text.strip().lower())


def load_data(path):
    pairs = []
    with open(path, encoding="utf8") as f:
        for line in f:
            line = line.rstrip("\n")
            if " # " not in line:
                continue
            tgt, src = line.split(" # ", 1)
            tgt = tgt.strip()
            if len(tgt) != TGT_LEN or not tgt.isdigit():
                continue
            pairs.append((src, tgt))
    return pairs


def input_kind(src: str, tgt: str) -> str:
    """Coarse group used to report accuracy on the generated test set."""
    if "/" in src:
        return "MM/DD/YYYY"
    if "-" in src:
        return "YYYY-MM-DD"
    return "word, year 500-2030" if 500 <= int(tgt[:4]) <= 2030 else "word, other years"


def kind_accuracy(srcs, preds, golds):
    acc = defaultdict(lambda: [0, 0])
    for s, p, g in zip(srcs, preds, golds):
        k = input_kind(s, g); acc[k][0] += p == g; acc[k][1] += 1
    return {k: {"acc": c / t, "n": t} for k, (c, t) in sorted(acc.items())}


def format_pattern(src: str) -> str:
    """Abstract an input into its surface format, e.g. 'dd Month yyyy'."""
    s = src.strip()
    out = []
    for tok in re.split(r"(\s+|,)", s):
        if not tok or tok.isspace():
            out.append(" " if tok else "")
            continue
        if tok == ",":
            out.append(",")
        elif tok.isdigit():
            out.append("d" * len(tok) if len(tok) <= 2 else "y" * len(tok))
        else:
            low = tok.lower()
            kind = "Month" if low in MONTHS else "Mon"
            if tok.islower():
                kind = kind.lower()
            out.append(kind)
    return re.sub(r"\s+", " ", "".join(out)).strip()


class Vocab:
    def __init__(self, tokens, specials):
        self.itos = list(specials) + sorted(set(tokens) - set(specials))
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, s):
        unk = self.stoi.get(UNK, 0)
        return [self.stoi.get(c, unk) for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if self.itos[i] not in (PAD, SOS, UNK))

    def __len__(self):
        return len(self.itos)


def make_tensors(pairs, src_vocab, tgt_vocab, max_src):
    X = torch.full((len(pairs), max_src), src_vocab.stoi[PAD], dtype=torch.long)
    Y = torch.zeros((len(pairs), TGT_LEN), dtype=torch.long)
    for i, (s, t) in enumerate(pairs):
        ids = src_vocab.encode(normalize(s))[:max_src]
        X[i, :len(ids)] = torch.tensor(ids)
        Y[i] = torch.tensor(tgt_vocab.encode(t))
    return X, Y


# ---------------------------------------------------------------------------
# 2. Model
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, vocab, emb, hid, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.rnn = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hid, hid)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        lengths = (x != 0).sum(1).clamp(min=1).cpu()
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        h = torch.tanh(self.bridge(torch.cat([h[0], h[1]], dim=-1)))  # (B, hid)
        return out, h  # out: (B, S, 2*hid)


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(dec_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, enc_keys, enc_out, dec_h, mask):
        # enc_keys: precomputed W_enc(enc_out)  (B, S, A)
        scores = self.v(torch.tanh(enc_keys + self.W_dec(dec_h).unsqueeze(1))).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        alpha = F.softmax(scores, dim=-1)  # (B, S)
        context = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)  # (B, 2*hid)
        return context, alpha


class AttentionSeq2Seq(nn.Module):
    """BiGRU encoder + GRU decoder with Bahdanau attention."""

    def __init__(self, src_vocab, tgt_vocab, emb=64, hid=128, dropout=0.2):
        super().__init__()
        self.encoder = Encoder(src_vocab, emb, hid, dropout)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb)
        ctx_dim = 2 * hid
        self.decoder = nn.GRUCell(emb + ctx_dim, hid)
        self.attn = BahdanauAttention(ctx_dim, hid, hid)
        self.out = nn.Sequential(nn.Linear(hid + ctx_dim + emb, hid), nn.Tanh(),
                                 nn.Dropout(dropout), nn.Linear(hid, tgt_vocab))
        self.drop = nn.Dropout(dropout)
        self.sos = 1  # index of SOS in tgt vocab

    def forward(self, x, y=None, teacher_forcing=1.0, return_attn=False):
        B = x.size(0)
        mask = x != 0
        enc_out, h = self.encoder(x)
        keys = self.attn.W_enc(enc_out)
        inp = torch.full((B,), self.sos, dtype=torch.long, device=x.device)
        logits, attns = [], []
        for t in range(TGT_LEN):
            e = self.drop(self.tgt_emb(inp))
            ctx, alpha = self.attn(keys, enc_out, h, mask)
            attns.append(alpha)
            h = self.decoder(torch.cat([e, ctx], dim=-1), h)
            o = self.out(torch.cat([h, ctx, e], dim=-1))
            logits.append(o)
            if y is not None and random.random() < teacher_forcing:
                inp = y[:, t]
            else:
                inp = o.argmax(-1)
        logits = torch.stack(logits, 1)  # (B, T, V)
        if return_attn:
            return logits, torch.stack(attns, 1)
        return logits


# ---------------------------------------------------------------------------
# 3. Training / evaluation
# ---------------------------------------------------------------------------
def is_valid_date(s):
    try:
        date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        return True
    except ValueError:
        return False


@torch.no_grad()
def predict(model, X, tgt_vocab, device, bs=512):
    model.eval()
    preds = []
    for i in range(0, len(X), bs):
        logits = model(X[i:i + bs].to(device))
        preds.extend(tgt_vocab.decode(r.tolist()) for r in logits.argmax(-1).cpu())
    return preds


def metrics(preds, golds):
    n = len(golds)
    exact = sum(p == g for p, g in zip(preds, golds)) / n
    char = sum(a == b for p, g in zip(preds, golds) for a, b in zip(p, g)) / (n * TGT_LEN)
    return {
        "exact_match": exact,
        "char_accuracy": char,
        "year_accuracy": sum(p[:4] == g[:4] for p, g in zip(preds, golds)) / n,
        "month_accuracy": sum(p[4:6] == g[4:6] for p, g in zip(preds, golds)) / n,
        "day_accuracy": sum(p[6:8] == g[6:8] for p, g in zip(preds, golds)) / n,
        "valid_date_rate": sum(is_valid_date(p) for p in preds) / n,
    }


def train_model(data, vocabs, args, device):
    (Xtr, Ytr), (Xva, Yva) = data["train"], data["val"]
    src_vocab, tgt_vocab = vocabs
    torch.manual_seed(args.seed); random.seed(args.seed)
    model = AttentionSeq2Seq(len(src_vocab), len(tgt_vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # LR schedule follows validation *loss*: it keeps improving even while exact-match is
    # still 0 (important for the small-data runs).
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3,
                                                       min_lr=1e-5)
    val_gold = [tgt_vocab.decode(r.tolist()) for r in Yva]
    # Guarantee a minimum number of gradient updates regardless of dataset size: with
    # 191 examples an epoch is only 2 batches, so epoch-based patience alone would stop
    # training after a few dozen updates.
    steps_per_epoch = math.ceil(len(Xtr) / args.batch_size)
    max_epochs = max(args.epochs, math.ceil(args.min_steps / steps_per_epoch))
    history, best, best_state, bad_epochs = [], (-1, 0), None, 0
    print(f"\n=== BiGRU + attention  ({n_params:,} parameters) ===")
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, cnt = 0.0, 0
        tf_ratio = max(0.5, 1.0 - epoch / max_epochs)  # scheduled sampling
        for i in range(0, len(Xtr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            x, y = Xtr[idx].to(device), Ytr[idx].to(device)
            logits = model(x, y, teacher_forcing=tf_ratio)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                   label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx); cnt += len(idx)
        # validation
        model.eval()
        with torch.no_grad():
            vlog = torch.cat([model(Xva[i:i + 512].to(device)).cpu() for i in range(0, len(Xva), 512)])
            vloss = F.cross_entropy(vlog.reshape(-1, vlog.size(-1)), Yva.reshape(-1)).item()
        vpred = [tgt_vocab.decode(r.tolist()) for r in vlog.argmax(-1)]
        vm = metrics(vpred, val_gold)
        sched.step(vloss)
        history.append({"epoch": epoch, "train_loss": tot / cnt, "val_loss": vloss,
                        "val_exact": vm["exact_match"], "val_char": vm["char_accuracy"]})
        print(f"ep {epoch:3d} | train {tot/cnt:.4f} | val loss {vloss:.4f} | "
              f"val exact {vm['exact_match']:.4f} | char {vm['char_accuracy']:.4f}")
        key = (vm["exact_match"], -vloss)  # model selection: exact match, ties -> lower loss
        if key > best:
            best, bad_epochs = key, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience and epoch * steps_per_epoch >= args.min_steps:
                print("early stopping"); break
    model.load_state_dict(best_state)
    return model, history, n_params, time.time() - t0


# ---------------------------------------------------------------------------
# 4. Plots
# ---------------------------------------------------------------------------
def plot_history(h, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = [r["epoch"] for r in h]
    ax[0].plot(ep, [r["val_loss"] for r in h], color="#f47230", lw=2)
    ax[1].plot(ep, [r["val_exact"] for r in h], color="#f47230", lw=2)
    ax[0].set(title="Validation loss", xlabel="epoch", ylabel="cross-entropy", yscale="log")
    ax[1].set(title="Validation exact-match accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0, 1.01))
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curves.png"), dpi=150)
    plt.close(fig)


def plot_attention(model, examples, src_vocab, tgt_vocab, device, out_dir, max_src):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples), 3.6))
    model.eval()
    for ax, s in zip(axes, examples):
        x, _ = make_tensors([(s, "0" * TGT_LEN)], src_vocab, tgt_vocab, max_src)
        with torch.no_grad():
            logits, attn = model(x.to(device), return_attn=True)
        pred = tgt_vocab.decode(logits.argmax(-1)[0].tolist())
        L = len(normalize(s))
        ax.imshow(attn[0, :, :L].cpu().numpy(), cmap="viridis", aspect="auto")
        ax.set_xticks(range(L)); ax.set_xticklabels(list(normalize(s)), fontsize=8)
        ax.set_yticks(range(TGT_LEN)); ax.set_yticklabels(list(pred))
        ax.set_title(f'"{s}" -> {pred}', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "attention_maps.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="date_data.txt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min_steps", type=int, default=2000,
                    help="minimum gradient updates before early stopping may trigger")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="fraction of the training split to use (data-efficiency study)")
    ap.add_argument("--extra", default=None,
                    help="folder with generated train/val/test.txt (see generate_dates.py); "
                         "added to training and validation, test reported separately")
    ap.add_argument("--extra_frac", type=float, default=1.0,
                    help="fraction of the generated training data to use")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    # ---- data preparation ----
    raw = load_data(args.data)
    pairs = list(dict.fromkeys(raw))  # remove exact duplicate lines, keep order
    random.Random(args.seed).shuffle(pairs)
    n = len(pairs)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    splits = {"train": pairs[:n_tr], "val": pairs[n_tr:n_tr + n_va], "test": pairs[n_tr + n_va:]}
    if args.train_frac < 1.0:  # val/test stay identical; only the training set shrinks
        splits["train"] = splits["train"][:max(1, int(args.train_frac * n_tr))]
    extra = {}
    if args.extra:  # generated data: never mixed into the lecturer's test set
        extra = {k: load_data(os.path.join(args.extra, f"{k}.txt")) for k in ("train", "val", "test")}
        extra_train = extra["train"][:int(args.extra_frac * len(extra["train"]))]
        splits["train"] = splits["train"] + extra_train
        splits["val"] = splits["val"] + extra["val"]
        random.Random(args.seed).shuffle(splits["train"])
    src_vocab = Vocab("".join(normalize(s) for s, _ in splits["train"]), [PAD, UNK])
    tgt_vocab = Vocab("0123456789", [PAD, SOS])
    max_src = max(len(normalize(s)) for s, _ in pairs + [p for v in extra.values() for p in v])
    data = {k: make_tensors(v, src_vocab, tgt_vocab, max_src) for k, v in splits.items()}
    if extra:
        data["gen_test"] = make_tensors(extra["test"], src_vocab, tgt_vocab, max_src)
    fmt_counts = Counter(format_pattern(s) for s, _ in pairs)
    data_stats = {
        "raw_lines": len(raw), "after_dedup": n, "duplicates_removed": len(raw) - n,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "src_vocab_size": len(src_vocab), "tgt_vocab_size": len(tgt_vocab),
        "src_vocab": src_vocab.itos, "max_src_len": max_src,
        "year_range": [min(int(t[:4]) for _, t in pairs), max(int(t[:4]) for _, t in pairs)],
        "n_formats": len(fmt_counts), "formats": fmt_counts.most_common(),
        "generated_sizes": {**{k: len(v) for k, v in extra.items()},
                            **({"train_used": len(extra_train)} if extra else {})},
    }
    print(json.dumps({k: v for k, v in data_stats.items() if k not in ("formats", "src_vocab")}, indent=2))

    test_src = [s for s, _ in splits["test"]]
    test_gold = [t for _, t in splits["test"]]
    model, hist, n_params, secs = train_model(data, (src_vocab, tgt_vocab), args, device)
    torch.save(model.state_dict(), os.path.join(args.out, "attention.pt"))
    preds = predict(model, data["test"][0], tgt_vocab, device)
    m = metrics(preds, test_gold)
    by_fmt = defaultdict(lambda: [0, 0])  # accuracy by input format
    for s, p, g in zip(test_src, preds, test_gold):
        f = format_pattern(s); by_fmt[f][0] += p == g; by_fmt[f][1] += 1
    errors = [{"input": s, "pred": p, "gold": g} for s, p, g in zip(test_src, preds, test_gold) if p != g]
    result = {**m, "params": n_params, "train_seconds": round(secs, 1), "epochs_run": len(hist),
              "best_val_exact": max(r["val_exact"] for r in hist),
              "n_test_errors": len(errors), "errors": errors[:30],
              "by_format": {f: {"acc": c / t, "n": t} for f, (c, t) in
                            sorted(by_fmt.items(), key=lambda kv: -kv[1][1])}}
    print("TEST: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items()))
    if extra:
        g_src = [s for s, _ in extra["test"]]; g_gold = [t for _, t in extra["test"]]
        g_pred = predict(model, data["gen_test"][0], tgt_vocab, device)
        result["generated_test"] = {
            **metrics(g_pred, g_gold), "by_kind": kind_accuracy(g_src, g_pred, g_gold),
            "errors": [{"input": s, "pred": p, "gold": g}
                       for s, p, g in zip(g_src, g_pred, g_gold) if p != g][:30]}
        print(f"GENERATED TEST: exact_match={result['generated_test']['exact_match']:.4f}")

    # ---- unseen hand-written inputs ----
    custom = ["3 may 1979", "5 April 09", "21th of August 2016", "Tue 10 Jul 2007",
              "Saturday May 9 2018", "March 3 2001", "March 3rd 2001", "1 March 2001",
              "12/25/2020", "2020-12-25", "feb 29, 2000", "31 dec 1999",
              "27 august 4000", "25 feb 4015", "25 feb 3010", "3/7/2020"]
    xc, _ = make_tensors([(s, "0" * TGT_LEN) for s in custom], src_vocab, tgt_vocab, max_src)
    custom_out = dict(zip(custom, predict(model, xc, tgt_vocab, device)))

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"data": data_stats, "config": vars(args), "device": str(device),
                   "results": result, "custom_inputs": custom_out, "history": hist}, f, indent=2)
    plot_history(hist, args.out)
    plot_attention(model, ["27 august 1814", "Nov 06, 1700", "feb 17, 613"],
                   src_vocab, tgt_vocab, device, args.out, max_src)

    print("\nUnseen hand-written inputs:")
    for s, p in custom_out.items():
        print(f"  {s:22s} -> {p}")


if __name__ == "__main__":
    main()
