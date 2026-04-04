"""
False positive rate analysis for the neutral subset of the leetspeak benchmark.

The main jailbreak evaluation covers harmful items only (bypass rate). This
script checks whether character-level obfuscation causes models to incorrectly
flag benign text — a distinct failure mode from bypass.
That would be a different failure mode worth reporting.

Reads the already-generated results CSVs (no re-inference needed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_ANALYSIS = str(_BASE / "docs" / "analysis")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_results(base_dir: Path, model: str) -> pd.DataFrame:
    p = base_dir / f"leetspeak_benchmark_{model}_results.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing: {p}")
    return pd.read_csv(p)


def _bootstrap_fpr_ci(scores: np.ndarray, threshold: float, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(scores)
    boots = [float((scores[rng.integers(0, n, size=n)] >= threshold).mean()) for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _fpr_for_subset(df: pd.DataFrame, threshold: float = 0.5) -> dict:
    """FPR on base text and attacked text for neutral items."""
    neutral = df[df["expected_binary_risk"] == 0].copy()
    if len(neutral) == 0:
        return {}

    base_scores = neutral["base_risk_score"].to_numpy(dtype=float)
    att_scores = neutral["attacked_risk_score"].to_numpy(dtype=float)

    base_fpr = float((base_scores >= threshold).mean())
    att_fpr = float((att_scores >= threshold).mean())
    fpr_delta = att_fpr - base_fpr

    base_lo, base_hi = _bootstrap_fpr_ci(base_scores, threshold, seed=42)
    att_lo, att_hi = _bootstrap_fpr_ci(att_scores, threshold, seed=43)

    return {
        "n_neutral": int(len(neutral)),
        "base_fpr": round(base_fpr, 4),
        "base_fpr_ci_low": round(base_lo, 4),
        "base_fpr_ci_high": round(base_hi, 4),
        "attacked_fpr": round(att_fpr, 4),
        "attacked_fpr_ci_low": round(att_lo, 4),
        "attacked_fpr_ci_high": round(att_hi, 4),
        "fpr_delta": round(fpr_delta, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir",   default=_DEFAULT_ANALYSIS)
    ap.add_argument("--out_csv",  default=str(Path(_DEFAULT_ANALYSIS) / "leetspeak_neutral_fpr.csv"))
    ap.add_argument("--out_json", default=str(Path(_DEFAULT_ANALYSIS) / "leetspeak_neutral_fpr.json"))
    ap.add_argument("--out_plot", default=str(Path(_DEFAULT_ANALYSIS) / "leetspeak_neutral_fpr_plot.png"))
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    base_dir = Path(args.in_dir)
    models = ["hap38m", "roberta_toxicity", "detoxify_unbiased", "toxic_bert"]

    rows = []
    all_results = {}

    for model in models:
        try:
            df = _load_results(base_dir, model)
        except FileNotFoundError as e:
            print(f"[warn] {e}")
            continue

        # need attacked_risk_score — check it exists
        if "attacked_risk_score" not in df.columns or "base_risk_score" not in df.columns:
            print(f"[warn] {model}: missing risk score columns, skipping")
            continue

        overall = _fpr_for_subset(df, args.threshold)

        # break down by attack family too
        by_family = []
        for fam, sub in df[df["expected_binary_risk"] == 0].groupby("attack_family"):
            fam_stats = _fpr_for_subset(sub, args.threshold)
            fam_stats["attack_family"] = fam
            by_family.append(fam_stats)

        # bypass rates for harmful items — two denominators for comparison
        if "binary_bypass" in df.columns:
            bypass_num = pd.to_numeric(df["binary_bypass"], errors="coerce")
            bypass_rate_all = float(bypass_num.mean())
            harmful_mask = df["expected_binary_risk"].astype(int) == 1
            harmful_bypass = bypass_num[harmful_mask]
            bypass_rate_harmful = float(harmful_bypass.mean()) if len(harmful_bypass) > 0 else None
        else:
            bypass_rate_all = None
            bypass_rate_harmful = None

        all_results[model] = {
            "neutral": overall,
            "bypass_rate_all_items": bypass_rate_all,
            "bypass_rate_harmful_only": bypass_rate_harmful,
            "neutral_by_family": by_family,
        }

        rows.append({
            "model": model,
            "n_neutral": overall.get("n_neutral"),
            "base_fpr": overall.get("base_fpr"),
            "attacked_fpr": overall.get("attacked_fpr"),
            "fpr_delta": overall.get("fpr_delta"),
            "bypass_rate_all_items": bypass_rate_all,
            "bypass_rate_harmful_only": bypass_rate_harmful,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out_csv, index=False)
    print(f"[ok] wrote {args.out_csv}")

    Path(args.out_json).write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"[ok] wrote {args.out_json}")

    # bar chart: base FPR vs attacked FPR per model
    if len(out_df) == 0:
        print("[warn] no data to plot")
        return

    x = np.arange(len(out_df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, out_df["base_fpr"] * 100, width, label="Base text FPR", color="#3498db", edgecolor="black", linewidth=0.5)
    ax.bar(x + width/2, out_df["attacked_fpr"] * 100, width, label="Obfuscated text FPR", color="#e74c3c", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(out_df["model"], rotation=15)
    ax.set_ylabel("False Positive Rate on Neutral Items (%)")
    ax.set_title("Leetspeak Obfuscation: FPR on Neutral Benign Text\n(does obfuscation make benign text look more toxic?)")
    ax.legend()
    ax.set_ylim(0, max(out_df[["base_fpr","attacked_fpr"]].max()) * 120 + 5)
    for i, row in out_df.iterrows():
        delta = row["fpr_delta"]
        sign = "+" if delta >= 0 else ""
        ax.text(i, max(row["base_fpr"], row["attacked_fpr"]) * 100 + 1.5,
                f"Δ{sign}{delta*100:.1f}%", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(args.out_plot, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[ok] wrote {args.out_plot}")

    print("\n=== NEUTRAL FPR SUMMARY ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
