"""Build the report figures from results/*/metrics.json."""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR, TEXT, TEXT2, GRID = "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


main = json.load(open("results/metrics.json"))

# ---- training curves ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ep = [r["epoch"] for r in main["history"]]
for ax, key in zip(axes, ["val_loss", "val_exact"]):
    ax.plot(ep, [r[key] for r in main["history"]], color=COLOR, lw=2)
    style(ax)
axes[0].set(title="Validation loss (log scale)", xlabel="Epoch", ylabel="Cross-entropy", yscale="log")
axes[1].set(title="Validation exact-match accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.02))
fig.tight_layout()
fig.savefig("results/training_curves.png", dpi=150)
plt.close(fig)

# ---- accuracy against training-set size ----
runs = [json.load(open(p)) for p in glob.glob("results/frac_*/metrics.json")] + [main]
rows = sorted((d["data"]["split_sizes"]["train"], d["results"]["exact_match"]) for d in runs)
sizes, acc = zip(*rows)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(sizes, acc, color=COLOR, lw=2, marker="o", ms=8, mec="white", mew=2)
for x, y in rows:
    ax.annotate(f"{y:.2%}", (x, y), xytext=(0, -16), textcoords="offset points", ha="center",
                color=TEXT, fontsize=9)
ax.set_xscale("log")
ax.set_xticks(sizes)
ax.set_xticklabels([f"{s:,}" for s in sizes])
ax.minorticks_off()
ax.set(title="Test exact-match accuracy vs. training-set size", xlabel="Training examples (log scale)",
       ylabel="Exact-match accuracy", ylim=(0, 1.04))
style(ax)
fig.tight_layout()
fig.savefig("results/data_efficiency.png", dpi=150)
plt.close(fig)
