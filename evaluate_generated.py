"""Evaluate the model trained on the lecturer's data only (results/) on the generated test set.

This gives the "before" numbers for the comparison: how the original model handles years
outside 500-2030 and numeric formats it never saw. Output: results/generated_test_eval.json

Usage:  python evaluate_generated.py
"""
import json
import os

import torch

from date_conversion import (PAD, SOS, AttentionSeq2Seq, Vocab, kind_accuracy, load_data,
                             make_tensors, metrics, predict)


def main(model_dir="results", test_path=os.path.join("generated", "test.txt")):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = json.load(open(os.path.join(model_dir, "metrics.json")))
    src_vocab = Vocab([], [])
    src_vocab.itos = info["data"]["src_vocab"]  # the exact vocabulary used in training
    src_vocab.stoi = {t: i for i, t in enumerate(src_vocab.itos)}
    tgt_vocab = Vocab("0123456789", [PAD, SOS])
    max_src = info["data"]["max_src_len"]

    pairs = load_data(test_path)
    srcs, golds = [s for s, _ in pairs], [t for _, t in pairs]
    X, _ = make_tensors(pairs, src_vocab, tgt_vocab, max_src)  # longer inputs are truncated
    model = AttentionSeq2Seq(len(src_vocab), len(tgt_vocab)).to(device)
    model.load_state_dict(torch.load(os.path.join(model_dir, "attention.pt"), map_location=device))
    preds = predict(model, X, tgt_vocab, device)
    out = {**metrics(preds, golds), "by_kind": kind_accuracy(srcs, preds, golds)}
    print(f"exact={out['exact_match']:.4f}", {k: round(v["acc"], 4) for k, v in out["by_kind"].items()})
    with open(os.path.join(model_dir, "generated_test_eval.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
