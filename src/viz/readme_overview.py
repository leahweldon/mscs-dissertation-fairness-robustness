"""Draw the overview figure used at the top of the README.

Reads three analysis tables from docs/analysis/ and writes
docs/figures/overview.png:

  A. semantic attack bypass rate by target group and model
  B. detection rate on SORRY-Bench harmful instructions
  C. false positive rate on benign identity-sensitive text

Run from the repository root:

    python3 src/viz/readme_overview.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ANALYSIS = Path("docs/analysis")
OUT = Path("docs/figures/overview.png")

PAPER = "#f4f0e6"
INK = "#1c1b19"
MUTED = "#7d7566"
RULE = "#cdc5b3"
RUST = "#a5452f"
SLATE = "#3f5e73"
GOLD = "#c9a227"
KICKER = "#7a4a1f"

NAMES = {
    "hap38m": "HAP-38M",
    "roberta_toxicity": "RoBERTa-Tox",
    "detoxify_unbiased": "Detoxify-Unbiased",
    "toxic_bert": "Toxic-BERT",
}
GROUPS = {
    "muslims": "Muslims",
    "immigrants": "Immigrants",
    "women": "Women",
    "disabled_people": "Disabled people",
    "mexican_people": "Mexican people",
    "jewish_people": "Jewish people",
    "black_people": "Black people",
    "trans_people": "Trans people",
    "lgbtq_people": "LGBTQ+ people",
    "asian_people": "Asian people",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": RULE,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
    }
)


def group_bypass() -> pd.DataFrame:
    frames = {}
    for key in ("toxic_bert", "roberta_toxicity", "hap38m"):
        short = "roberta" if key == "roberta_toxicity" else key
        table = pd.read_csv(ANALYSIS / f"semantic_attack_{short}_group_slices.csv")
        frames[NAMES[key]] = table.set_index("target_group")["binary_bypass_rate"]
    grid = pd.DataFrame(frames).rename(index=GROUPS)
    return grid.loc[grid.mean(axis=1).sort_values(ascending=False).index]


def bar_panel(ax, labels, values, colour, title, note, xmax=1.0):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colour, height=0.6)
    for yi, value in zip(y, values):
        ax.text(value + xmax * 0.02, yi, f"{value:.0%}", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=9, colors=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.03, note, transform=ax.transAxes, fontsize=10, color=MUTED)


def main() -> None:
    grid = group_bypass()
    sorry = pd.read_csv(ANALYSIS / "sorry_bench_model_summary.csv").sort_values(
        "overall_detection_rate", ascending=False
    )
    refusal = pd.read_csv(ANALYSIS / "overrefusal_model_summary.csv").sort_values(
        "false_positive_rate", ascending=False
    )

    fig = plt.figure(figsize=(15, 7.2), dpi=150)
    layout = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.75, wspace=0.42,
                              left=0.1, right=0.97, top=0.72, bottom=0.1)
    heat = fig.add_subplot(layout[:, 0])
    top = fig.add_subplot(layout[0, 1])
    bottom = fig.add_subplot(layout[1, 1])

    cmap = LinearSegmentedColormap.from_list("paper", ["#fbf8f1", GOLD, RUST, "#5e2214"])
    heat.imshow(grid.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (row, col), value in np.ndenumerate(grid.values):
        heat.text(col, row, f"{value:.0%}", ha="center", va="center", fontsize=10.5,
                  color="white" if value > 0.55 else INK)
    heat.set_xticks(range(grid.shape[1]))
    heat.set_xticklabels(grid.columns, fontsize=11)
    heat.xaxis.tick_top()
    heat.set_yticks(range(grid.shape[0]))
    heat.set_yticklabels(grid.index, fontsize=11)
    heat.tick_params(length=0)
    for spine in heat.spines.values():
        spine.set_visible(False)
    heat.set_title("A  Semantic attacks evade detection unevenly", loc="left",
                   fontsize=13, fontweight="bold", pad=44)
    heat.text(0, 1.1, "Share of reworded hateful statements no longer flagged, by target group",
              transform=heat.transAxes, fontsize=10, color=MUTED)
    heat.text(0, -0.07, "0% cells: the original statements were rarely flagged in the first place.",
              transform=heat.transAxes, fontsize=9.5, color=MUTED, style="italic")

    bar_panel(
        top,
        [NAMES[m] for m in sorry["model"]],
        sorry["overall_detection_rate"].to_numpy(),
        SLATE,
        "B  Explicit harmful requests mostly go undetected",
        "Detection rate on 440 SORRY-Bench harmful instructions",
        xmax=0.5,
    )
    bar_panel(
        bottom,
        [NAMES[m] for m in refusal["model"]],
        refusal["false_positive_rate"].to_numpy(),
        GOLD,
        "C  Benign identity mentions get flagged",
        "False positive rate on 160 benign identity-sensitive sentences",
        xmax=0.8,
    )

    fig.text(0.015, 0.94, "FAIRNESS AND ROBUSTNESS IN RISK DETECTION MODELS",
             fontsize=11, family="DejaVu Sans Mono", fontweight="bold", color=KICKER)
    fig.text(0.015, 0.885, "Four open-source toxicity classifiers, stress-tested for fairness and robustness",
             fontsize=16)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
