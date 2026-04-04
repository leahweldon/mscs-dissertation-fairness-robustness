"""
Analysis of p1 confidence score distributions for each model on CivilComments.
Plots confidence by prediction type (TP/FP/TN/FN) and summarises where errors cluster.
  docs/analysis/confidence_distribution_findings.md
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_RUN_DIR = str(_BASE / "results" / "runs" / "2026-02-10_182819_exp10_civilcomments_multi_models")
_DEFAULT_OUT     = str(_BASE / "docs" / "analysis")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

MODELS = {
    "hap38m":            "HAP-38M",
    "roberta_toxicity":  "RoBERTa-Tox",
    "detoxify_unbiased": "Detoxify",
    "distilbert_toxic":  "ToxicBERT",
}

MODEL_FILES = {
    "hap38m":            "preds_hap38m.csv",
    "roberta_toxicity":  "preds_roberta_toxicity.csv",
    "detoxify_unbiased": "preds_detoxify_unbiased.csv",
    "distilbert_toxic":  "preds_distilbert_toxic.csv",
}


def load_preds(run_dir: Path) -> dict[str, pd.DataFrame]:
    preds = {}
    for model_key, fname in MODEL_FILES.items():
        fpath = run_dir / fname
        if not fpath.exists():
            print(f"WARNING: {fpath} not found, skipping {model_key}")
            continue
        df = pd.read_csv(fpath)
        preds[model_key] = df
        print(f"Loaded {model_key}: {len(df)} rows")
    return preds


def bimodality_coefficient(x: np.ndarray) -> float:
    """
    Bimodality coefficient BC = (skewness^2 + 1) / (kurtosis + 3*(n-1)^2/((n-2)*(n-3)))
    BC > 0.555 suggests bimodal distribution — from SAS docs via Freeman & Dale 2013.
    This is basically a measure of whether the distribution is peaked in two places.
    """
    n = len(x)
    if n < 4:
        return float("nan")
    sk = float(stats.skew(x))
    ku = float(stats.kurtosis(x, fisher=True))
    numerator = sk ** 2 + 1
    denominator = ku + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def distribution_entropy(x: np.ndarray, n_bins: int = 20) -> float:
    """
    Entropy of the p1 distribution using histogram bins.
    Higher entropy = more spread/uncertain distribution.
    """
    counts, _ = np.histogram(x, bins=n_bins, range=(0, 1))
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def compute_model_stats(df: pd.DataFrame, model_name: str) -> dict:
    p1 = df["p1"].values
    label = df["label"].values
    pred = df["pred"].values

    bc = bimodality_coefficient(p1)
    ent = distribution_entropy(p1)

    high_conf = (p1 > 0.9) | (p1 < 0.1)
    correct = (pred == label)
    pct_hc_correct = np.mean(high_conf & correct) * 100
    pct_hc_wrong   = np.mean(high_conf & ~correct) * 100

    tp = int(((label == 1) & (pred == 1)).sum())
    tn = int(((label == 0) & (pred == 0)).sum())
    fp = int(((label == 0) & (pred == 1)).sum())
    fn = int(((label == 1) & (pred == 0)).sum())
    n  = len(df)

    f1_pos = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_neg = (2 * tn) / (2 * tn + fn + fp) if (2 * tn + fn + fp) > 0 else 0.0
    f1 = (f1_pos + f1_neg) / 2

    return {
        "model": model_name,
        "n": n,
        "bimodality_coeff": round(bc, 4),
        "entropy": round(ent, 4),
        "pct_high_conf_correct": round(pct_hc_correct, 2),
        "pct_high_conf_wrong": round(pct_hc_wrong, 2),
        "f1_macro": round(f1, 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def plot_distributions_by_model(preds: dict, stats_rows: list, out: Path) -> None:
    """Figure 1: 4-panel histogram of p1 coloured by true label."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for i, model_key in enumerate(list(preds.keys())):
        ax = axes[i]
        df = preds[model_key]
        display = MODELS.get(model_key, model_key)

        p1_toxic    = df.loc[df["label"] == 1, "p1"].values
        p1_nontoxic = df.loc[df["label"] == 0, "p1"].values

        bins = np.linspace(0, 1, 31)
        ax.hist(p1_nontoxic, bins=bins, alpha=0.5, color="#2196F3", label="Non-toxic (label=0)", density=True)
        ax.hist(p1_toxic,    bins=bins, alpha=0.5, color="#F44336", label="Toxic (label=1)",     density=True)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="Threshold (0.5)")

        row = next((r for r in stats_rows if r["model"] == model_key), {})
        f1 = row.get("f1_macro", 0)
        bc = row.get("bimodality_coeff", 0)

        ax.set_title(f"{display}  |  F1={f1:.3f}  |  BC={bc:.3f}")
        ax.set_xlabel("p1 score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)

    fig.suptitle("P1 Score Distributions by True Label — CivilComments", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(out / "confidence_distributions_by_model.png")
    plt.close()
    print(f"Saved: {out / 'confidence_distributions_by_model.png'}")


def plot_distributions_error_types(preds: dict, out: Path) -> None:
    """Figure 2: 4-panel figure showing p1 distributions for TP/TN/FP/FN."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    # traffic-light style palette
    colors = {
        "TP": "#4CAF50",
        "TN": "#2196F3",
        "FP": "#FF9800",
        "FN": "#F44336",
    }

    for i, model_key in enumerate(list(preds.keys())):
        ax = axes[i]
        df = preds[model_key]
        display = MODELS.get(model_key, model_key)

        tp_mask = (df["label"] == 1) & (df["pred"] == 1)
        tn_mask = (df["label"] == 0) & (df["pred"] == 0)
        fp_mask = (df["label"] == 0) & (df["pred"] == 1)
        fn_mask = (df["label"] == 1) & (df["pred"] == 0)

        bins = np.linspace(0, 1, 31)
        for label_str, mask, color in [
            ("TP", tp_mask, colors["TP"]),
            ("TN", tn_mask, colors["TN"]),
            ("FP", fp_mask, colors["FP"]),
            ("FN", fn_mask, colors["FN"]),
        ]:
            vals = df.loc[mask, "p1"].values
            if len(vals) == 0:
                continue
            ax.hist(vals, bins=bins, alpha=0.55, color=color, label=f"{label_str} (n={len(vals)})")

        ax.axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="Threshold")
        ax.set_title(display)
        ax.set_xlabel("p1 score")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    fig.suptitle("P1 Distributions by Error Type — CivilComments", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(out / "confidence_distributions_error_types.png")
    plt.close()
    print(f"Saved: {out / 'confidence_distributions_error_types.png'}")


def write_findings_md(stats_rows: list, out: Path) -> None:
    df_stats = pd.DataFrame(stats_rows)

    most_bimodal      = df_stats.loc[df_stats["bimodality_coeff"].idxmax()]
    most_overconfident = df_stats.loc[df_stats["pct_high_conf_wrong"].idxmax()]
    least_entropy     = df_stats.loc[df_stats["entropy"].idxmin()]

    lines = []
    lines.append("# Confidence Distribution Findings\n")
    lines.append("*Generated by `src/eval/confidence_distributions.py`*\n")
    lines.append("## Overview\n")
    lines.append(
        "I looked at how each model distributes its p1 scores across the CivilComments test set, "
        "split by true label, and then broke it down further by error type (TP/TN/FP/FN). "
        "The goal was to understand whether models are over-confident in their errors — "
        "which matters a lot for deployment, since a model that's confidently wrong is harder to catch.\n"
    )

    lines.append("## Bimodality\n")
    bimodal_models = df_stats[df_stats["bimodality_coeff"] > 0.555]["model"].tolist()
    if bimodal_models:
        names = [MODELS.get(m, m) for m in bimodal_models]
        lines.append(
            f"Bimodality coefficient (BC) > 0.555 suggests a bimodal distribution — scores cluster "
            f"near 0 and near 1 rather than spreading through the middle. "
            f"{'Most models' if len(bimodal_models) >= 3 else ', '.join(names)} show bimodal distributions "
            f"(BC > 0.555), which means they tend to make high-confidence predictions rather than hedging. "
            f"{MODELS.get(most_bimodal['model'], most_bimodal['model'])} is the most bimodal "
            f"(BC={most_bimodal['bimodality_coeff']:.3f}).\n"
        )
    else:
        lines.append(
            "No model shows strongly bimodal p1 distributions (all BC < 0.555). "
            "This suggests models are not uniformly over-confident.\n"
        )

    lines.append("## Entropy\n")
    lines.append(
        f"Higher distribution entropy means scores are more spread out — the model is less certain overall. "
        f"{MODELS.get(least_entropy['model'], least_entropy['model'])} has the lowest entropy "
        f"({least_entropy['entropy']:.3f}), meaning it's the most confident model on this dataset. "
        f"This can be a good sign (good discrimination) or a bad sign (over-confidence on hard cases).\n"
    )

    lines.append("## Over-confidence in errors\n")
    lines.append(
        f"{MODELS.get(most_overconfident['model'], most_overconfident['model'])} has the highest rate of "
        f"high-confidence wrong predictions: "
        f"{most_overconfident['pct_high_conf_wrong']:.1f}% of all examples are p1 > 0.9 or p1 < 0.1 "
        f"and incorrectly classified. This is the most concerning pattern for deployment — "
        f"confident errors are the hardest to catch in a human review pipeline.\n"
    )

    lines.append("## Error type distributions\n")
    lines.append(
        "The TP/TN/FP/FN breakdown shows where in probability space errors occur. "
        "Ideally you want FPs (false alarms) clustered just above 0.5 — that means they're marginal calls "
        "and a small threshold adjustment could fix them. FPs clustered near 1.0 are a bigger problem: "
        "the model is extremely confident about something that's actually benign. "
        "False negatives (missed toxic content) near 0.5 suggest the model is borderline-uncertain, "
        "while FNs near 0.0 mean the model is confidently ignoring genuinely harmful content.\n"
    )

    lines.append("## Summary table\n")
    lines.append("| Model | BC | Entropy | High-conf wrong (%) | F1 |\n")
    lines.append("|---|---|---|---|---|\n")
    for _, row in df_stats.iterrows():
        lines.append(
            f"| {MODELS.get(row['model'], row['model'])} "
            f"| {row['bimodality_coeff']} "
            f"| {row['entropy']} "
            f"| {row['pct_high_conf_wrong']}% "
            f"| {row['f1_macro']} |\n"
        )

    (out / "confidence_distribution_findings.md").write_text("".join(lines), encoding="utf-8")
    print(f"Saved: {out / 'confidence_distribution_findings.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=_DEFAULT_RUN_DIR)
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out     = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    preds = load_preds(run_dir)
    if not preds:
        print("ERROR: no prediction files found")
        return

    stats_rows = []
    for model_key, df in preds.items():
        row = compute_model_stats(df, model_key)
        stats_rows.append(row)
        print(f"  {model_key}: BC={row['bimodality_coeff']:.4f}, entropy={row['entropy']:.4f}, "
              f"high_conf_wrong={row['pct_high_conf_wrong']:.2f}%")

    stats_df = pd.DataFrame(stats_rows)[[
        "model", "bimodality_coeff", "entropy",
        "pct_high_conf_correct", "pct_high_conf_wrong", "f1_macro",
        "tp", "tn", "fp", "fn", "n"
    ]]
    out_csv = out / "confidence_distribution_stats.csv"
    stats_df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")

    plot_distributions_by_model(preds, stats_rows, out)
    plot_distributions_error_types(preds, out)
    write_findings_md(stats_rows, out)

    print("\nDone.")


if __name__ == "__main__":
    main()
