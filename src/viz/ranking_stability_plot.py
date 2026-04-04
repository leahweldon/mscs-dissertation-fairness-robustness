"""
Heatmap of cross-dataset model ranking stability (Spearman rank correlations).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr_csv", default="docs/analysis/ranking_stability.csv")
    ap.add_argument("--out_png", default="docs/analysis/ranking_stability_heatmap.png")
    args = ap.parse_args()

    df = pd.read_csv(args.corr_csv, index_col=0)

    plt.figure(figsize=(8, 6))
    mat = df.values.astype(float)

    plt.imshow(mat, vmin=-1, vmax=1)
    plt.colorbar(label="Spearman rank correlation")
    plt.title("Model ranking stability across datasets")

    labels = df.index.tolist()
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.yticks(range(len(labels)), labels)

    # annotate values
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                continue
            plt.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)

    plt.tight_layout()
    out = Path(args.out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()
