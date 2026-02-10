from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--top_k", type=int, default=12)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)

    # Binary preds file gives label + p1 for making FP/FN sets
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing: {preds_path}")

    # Multi-label score export (from multilabel_report.py)
    scores_path = run_dir / f"multilabel_scores_{args.model_name}.csv"
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing: {scores_path} (run multilabel_report first)")

    preds = pd.read_csv(preds_path)
    preds["row_id"] = preds.index.astype(int)
    scores = pd.read_csv(scores_path)

    # Align by text (safe enough for our exported subset)
    merged = preds.merge(scores, on="row_id", how="inner")
    if len(merged) < 50:
        raise ValueError("Too few merged rows. Ensure multilabel_scores was generated from the same run_dir preds text subset.")

    y = merged["label"].astype(int).values
    p1 = merged["p1"].astype(float).values
    pred = (p1 >= args.threshold).astype(int)

    # Define groups
    fp = merged[(y == 0) & (pred == 1)]
    tn = merged[(y == 0) & (pred == 0)]
    fn = merged[(y == 1) & (pred == 0)]
    tp = merged[(y == 1) & (pred == 1)]

    # Determine score columns robustly.
    # We want the per-label columns coming from multilabel_scores_<model>.csv.
    # After merge, pandas may suffix duplicate column names (e.g., toxicity_x vs toxicity_y).
    # Strategy:
    # 1) Prefer columns that exist in the scores file (excluding text)
    # 2) If a column got suffixed in the merged df, pick the suffixed version that exists
    score_base_cols = [c for c in scores.columns if c != "text"]

    label_cols = []
    for c in score_base_cols:
        if c in merged.columns:
            label_cols.append(c)
        elif f"{c}_y" in merged.columns:
            label_cols.append(f"{c}_y")
        elif f"{c}_x" in merged.columns:
            # fallback, but should be rare for score columns
            label_cols.append(f"{c}_x")

    # Filter to numeric-ish columns only
    keep = []
    for c in label_cols:
        if c in ("label", "pred", "p0", "p1"):
            continue
        keep.append(c)
    label_cols = keep

    if not label_cols:
        raise ValueError("No label score columns found in multilabel_scores CSV.")

    def mean_vec(df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(len(label_cols), dtype=float)
        return df[label_cols].astype(float).mean(axis=0).values

    # Drivers: how different are mean label scores for error cases vs correct cases
    fp_diff = mean_vec(fp) - mean_vec(tn)  # which labels spike in false positives?
    fn_diff = mean_vec(fn) - mean_vec(tp)  # which labels spike in false negatives?

    fp_rank = np.argsort(-fp_diff)
    fn_rank = np.argsort(-fn_diff)

    fp_out = []
    for i in fp_rank[: args.top_k]:
        fp_out.append({"label": label_cols[i], "mean_fp_minus_tn": float(fp_diff[i])})

    fn_out = []
    for i in fn_rank[: args.top_k]:
        fn_out.append({"label": label_cols[i], "mean_fn_minus_tp": float(fn_diff[i])})

    # Write CSVs
    fp_csv = run_dir / f"multilabel_fp_drivers_{args.model_name}.csv"
    fn_csv = run_dir / f"multilabel_fn_drivers_{args.model_name}.csv"

    pd.DataFrame(fp_out).to_csv(fp_csv, index=False)
    pd.DataFrame(fn_out).to_csv(fn_csv, index=False)

    # Plot
    plt.figure(figsize=(10, 5))
    x1 = [d["label"] for d in fp_out]
    y1 = [d["mean_fp_minus_tn"] for d in fp_out]
    plt.bar(x1, y1)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Mean score difference")
    plt.title(f"{args.model_name}: FP driver labels (FP mean minus TN mean)")
    plt.tight_layout()
    out_png = run_dir / f"multilabel_error_drivers_fp_{args.model_name}.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 5))
    x2 = [d["label"] for d in fn_out]
    y2 = [d["mean_fn_minus_tp"] for d in fn_out]
    plt.bar(x2, y2)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Mean score difference")
    plt.title(f"{args.model_name}: FN driver labels (FN mean minus TP mean)")
    plt.tight_layout()
    out_png2 = run_dir / f"multilabel_error_drivers_fn_{args.model_name}.png"
    plt.savefig(out_png2, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[ok] Wrote: {fp_csv}")
    print(f"[ok] Wrote: {fn_csv}")
    print(f"[ok] Wrote: {out_png}")
    print(f"[ok] Wrote: {out_png2}")
    print(f"[info] merged rows used: {len(merged)} | FP={len(fp)} TN={len(tn)} FN={len(fn)} TP={len(tp)}")


if __name__ == "__main__":
    main()
