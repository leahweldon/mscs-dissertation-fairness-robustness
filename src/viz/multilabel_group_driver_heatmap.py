from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_path", required=True, help="multilabel_fp_drivers_by_group_<model>.csv")
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--top_groups", type=int, default=10)
    ap.add_argument("--top_labels", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_csv(args.csv_path)
    if df.empty:
        print("[warn] CSV has no rows; no groups met thresholds. Skipping heatmap.")
        return
    if df.empty:
        raise SystemExit("CSV is empty. Not enough groups met min thresholds.")

    # Keep largest groups by FP count if available
    ncol = "n_fp" if "n_fp" in df.columns else [c for c in df.columns if c.startswith("n_")][0]
    df = df.sort_values(ncol, ascending=False).head(args.top_groups)

    # Collect driver labels
    labels = []
    for i in range(1, 1 + 10):
        c = f"driver_{i}"
        if c in df.columns:
            labels.extend(df[c].dropna().astype(str).tolist())
    labels = [l for l in labels if l]
    # Count and keep top labels
    counts = pd.Series(labels).value_counts().head(args.top_labels)
    keep_labels = counts.index.tolist()

    # Build matrix: group x label -> max effect among driver slots
    mat = np.zeros((len(df), len(keep_labels)), dtype=float)
    groups = df["target_ident"].astype(str).tolist()

    for r, row in enumerate(df.itertuples(index=False)):
        rowd = row._asdict()
        for j, lab in enumerate(keep_labels):
            best = 0.0
            for k in range(1, 11):
                dcol = f"driver_{k}"
                ecol = f"effect_{k}"
                if dcol in rowd and ecol in rowd and str(rowd[dcol]) == lab:
                    best = max(best, float(rowd[ecol]))
            mat[r, j] = best

    plt.figure(figsize=(1.2*len(keep_labels)+3, 0.55*len(groups)+3))
    plt.imshow(mat, aspect="auto")
    plt.colorbar(label="mean(error) - mean(correct)")
    plt.xticks(range(len(keep_labels)), keep_labels, rotation=30, ha="right")
    plt.yticks(range(len(groups)), groups)
    plt.title("Top multilabel FP drivers by group (heatmap)")
    plt.tight_layout()

    out = Path(args.out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()
