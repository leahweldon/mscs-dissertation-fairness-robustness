"""
Plots threshold tradeoffs (F1, FPR, FNR) before and after temperature scaling for a model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def plot_performance(run_dir: Path, model: str) -> None:
    p1 = run_dir / f"threshold_sweep_{model}__p1.csv"
    p1t = run_dir / f"threshold_sweep_{model}__p1_temp.csv"
    if not p1.exists() or not p1t.exists():
        raise FileNotFoundError(f"Missing threshold sweep files for {model}")

    df = pd.read_csv(p1)
    df_t = pd.read_csv(p1t)

    # Expected columns: threshold, f1_macro, fpr, fnr
    plt.figure(figsize=(10, 5))
    plt.plot(df["threshold"], df["f1_macro"], label="F1 (raw p1)")
    plt.plot(df_t["threshold"], df_t["f1_macro"], label="F1 (temp-scaled)")
    plt.plot(df["threshold"], df["fpr"], label="FPR (raw p1)")
    plt.plot(df_t["threshold"], df_t["fpr"], label="FPR (temp-scaled)")
    plt.plot(df["threshold"], df["fnr"], label="FNR (raw p1)")
    plt.plot(df_t["threshold"], df_t["fnr"], label="FNR (temp-scaled)")
    plt.xlabel("Threshold")
    plt.ylabel("Metric value")
    plt.title(f"{model}: Threshold tradeoffs before vs after temperature scaling")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()

    out = run_dir / f"threshold_compare_{model}_p1_vs_temp.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out}")


def plot_fairness(run_dir: Path, model: str) -> None:
    """
    Plot fairness gaps vs threshold before vs after.

    No exact column naming is assumed beyond having some gap columns.
    The script will try common columns:
      - fpr_gap
      - fnr_gap
      - max_group_fpr_gap
      - max_group_fnr_gap

    If none exist, it prints available columns so you can choose.
    """
    p1 = run_dir / f"fairness_threshold_sweep_{model}__p1.csv"
    p1t = run_dir / f"fairness_threshold_sweep_{model}__p1_temp.csv"
    if not p1.exists() or not p1t.exists():
        raise FileNotFoundError(f"Missing fairness threshold sweep files for {model}")

    df = pd.read_csv(p1)
    df_t = pd.read_csv(p1t)

    # Identify gap columns
    candidates = [
        "fpr_gap", "fnr_gap",
        "max_group_fpr_gap", "max_group_fnr_gap",
        "worst_group_fpr_gap", "worst_group_fnr_gap",
    ]
    gap_cols = [c for c in candidates if c in df.columns and c in df_t.columns]

    if not gap_cols:
        print(f"[warn] No known gap columns found for {model}. Available columns:")
        print(df.columns.tolist())
        return

    plt.figure(figsize=(10, 5))
    for c in gap_cols:
        plt.plot(df["threshold"], df[c], label=f"{c} (raw p1)")
        plt.plot(df_t["threshold"], df_t[c], label=f"{c} (temp-scaled)")
    plt.xlabel("Threshold")
    plt.ylabel("Gap value")
    plt.title(f"{model}: Fairness gaps vs threshold before vs after temperature scaling")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()

    out = run_dir / f"fairness_threshold_compare_{model}_p1_vs_temp.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--mode", choices=["performance", "fairness", "both"], default="both")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)

    if args.mode in ("performance", "both"):
        plot_performance(run_dir, args.model_name)
    if args.mode in ("fairness", "both"):
        plot_fairness(run_dir, args.model_name)


if __name__ == "__main__":
    main()
