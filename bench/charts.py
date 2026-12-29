"""docs/heldout.png from bench/results/heldout.csv."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
d = pd.read_csv(ROOT / "bench/results/heldout.csv")
m = d.groupby(["task", "method"])[["saved", "killed"]].mean().reset_index()
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.edgecolor": "#cccccc"})
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
for method, colour, label in (
    ("Optuna default", "#f47230", "Optuna's default median rule"),
    ("advice", "#257de0", "Suggested by sweep-regret"),
):
    x = m[m.method == method]
    ax.scatter(
        x.saved,
        x.killed,
        s=62,
        color=colour,
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
        label=label,
    )
worst = m[m.method == "Optuna default"].sort_values("killed").iloc[-1]
ax.annotate(
    "WideResNet on SVHN",
    (worst.saved, worst.killed),
    (-10, -4),
    textcoords="offset points",
    ha="right",
    color="#191919",
)
ax.set_xlim(0, 1)
ax.set_ylim(-0.02, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0, colors="#666666")
ax.set_xlabel("Compute saved", color="#666666")
ax.set_ylabel("How often the best run was lost", color="#666666")
ax.legend(frameon=False, loc="upper left")
ax.set_title(
    "29 public sweeps, 80 runs each, 4 workers. One dot per sweep and rule.",
    loc="left",
    fontsize=11,
    color="#191919",
)
fig.tight_layout()
fig.savefig(ROOT / "docs/heldout.png")
