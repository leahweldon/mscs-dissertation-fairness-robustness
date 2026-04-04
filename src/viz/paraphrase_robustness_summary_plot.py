"""
Bar chart of paraphrase robustness summary metrics across models and datasets.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--metric", choices=["mean_abs_delta", "flip_rate"], default="flip_rate")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    metric = args.metric

    # pivot: datasets on rows, models on cols
    pivot = df.pivot_table(index="dataset", columns="model", values=metric, aggfunc="mean")

    plt.figure(figsize=(1.2 * max(3, pivot.shape[1]) + 6, 0.55 * max(4, pivot.shape[0]) + 4))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label=metric)

    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=25, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)

    plt.title(f"Paraphrase robustness across datasets ({metric})")
    plt.tight_layout()

    out = Path(args.out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[ok] wrote: {out}")


if __name__ == "__main__":
    main()
