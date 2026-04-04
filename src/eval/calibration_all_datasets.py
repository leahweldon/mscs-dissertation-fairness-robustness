"""
Calibration metrics across all datasets.

Discovers all preds_*.csv files, computes ECE, MCE, Brier score, and log-loss,
and generates a cross-dataset calibration summary.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT  = str(_BASE / "docs" / "analysis")
_DEFAULT_RUNS = str(_BASE / "results" / "runs")

# Map experiment name fragments to human-readable dataset names
EXP_TO_DATASET = {
    "exp09b_hatecheck_full": "HateCheck",
    "exp09_hatecheck": "HateCheck",
    "exp10_civilcomments": "CivilComments",
    "exp11_hatexplain": "HateXplain",
    "exp13_toxigen": "ToxiGen",
    "exp14_realtoxicityprompts": "RealToxicity",
    "exp15_civilcomments_wilds": "CC-WILDS",
}

# Model name normalization
MODEL_NORM = {
    "distilbert_toxic": "toxic_bert",
    "hap38m": "hap38m",
    "roberta_toxicity": "roberta_toxicity",
    "detoxify_unbiased": "detoxify_unbiased",
}

CORE_MODELS = ["hap38m", "roberta_toxicity", "detoxify_unbiased", "toxic_bert"]

MODEL_COLORS = {
    "hap38m": "#2196F3",
    "roberta_toxicity": "#4CAF50",
    "detoxify_unbiased": "#FF9800",
    "toxic_bert": "#E91E63",
}

MODEL_LABELS = {
    "hap38m": "HAP-38M",
    "roberta_toxicity": "RoBERTa-Tox",
    "detoxify_unbiased": "Detoxify",
    "toxic_bert": "ToxicBERT",
}


def _safe_log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    return float(-(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob)).mean())


def _brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


def _ece_mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    n = len(y_true)
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        gap = abs(conf - acc)
        ece += (count / n) * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def _bootstrap_ece(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(_ece_mce(y_true[idx], y_prob[idx])[0])
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def compute_calibration_metrics(df: pd.DataFrame) -> dict:
    y_true = df["label"].values.astype(float)
    y_prob = df["p1"].values.astype(float)
    valid = ~np.isnan(y_prob) & ~np.isnan(y_true)
    y_true = y_true[valid]
    y_prob = y_prob[valid]
    if len(y_true) < 10:
        return {}
    ece, mce = _ece_mce(y_true, y_prob)
    ece_lo, ece_hi = _bootstrap_ece(y_true, y_prob)
    return {
        "n": int(len(y_true)),
        "ece": round(ece, 6),
        "ece_ci_low": round(ece_lo, 6),
        "ece_ci_high": round(ece_hi, 6),
        "mce": round(mce, 6),
        "brier_score": round(_brier_score(y_true, y_prob), 6),
        "log_loss": round(_safe_log_loss(y_true, y_prob), 6),
        "positive_rate": round(float(y_true.mean()), 4),
    }


def infer_dataset(exp_name: str) -> str:
    for key, val in EXP_TO_DATASET.items():
        if key in exp_name:
            return val
    return "unknown"


def discover_runs(runs: Path) -> pd.DataFrame:
    """Find all classification preds files, return latest per (exp_type, model)."""
    files = sorted(runs.glob("*/preds_*.csv"))
    records = []
    for f in files:
        run_dir = Path(f).parent.name
        m = re.match(r"(\d{4}-\d{2}-\d{2}_\d{6})_(.*)", run_dir)
        if not m:
            continue
        ts, exp_name = m.group(1), m.group(2)
        # Skip paraphrase, projection, toy, temp/scaling runs
        if any(x in exp_name for x in ["paraphrase", "projection", "toy", "_temp", "wilds_detoxify"]):
            continue
        model_raw = Path(f).stem.replace("preds_", "")
        model_norm = MODEL_NORM.get(model_raw, model_raw)
        if model_norm not in CORE_MODELS:
            continue
        dataset = infer_dataset(exp_name)
        if dataset == "unknown":
            continue
        records.append({
            "ts": ts,
            "exp_name": exp_name,
            "run_dir": str(f.parent),
            "model_raw": model_raw,
            "model": model_norm,
            "dataset": dataset,
            "preds_path": str(f),
        })
    df = pd.DataFrame(records)
    if df.empty:
        return df
    # Keep latest run per (dataset, model)
    df = df.sort_values("ts").drop_duplicates(["dataset", "model"], keep="last")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default=_DEFAULT_RUNS)
    ap.add_argument("--out_dir",  default=_DEFAULT_OUT)
    args = ap.parse_args()

    runs = Path(args.runs_dir)
    out  = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Discovering prediction files...")
    runs_df = discover_runs(runs)
    print(f"Found {len(runs_df)} (model, dataset) pairs:")
    print(runs_df[["dataset", "model", "ts"]].to_string())

    rows = []
    for _, r in runs_df.iterrows():
        print(f"  Computing calibration: {r['model']} / {r['dataset']}...")
        try:
            preds = pd.read_csv(r["preds_path"])
            if "p1" not in preds.columns or "label" not in preds.columns:
                print(f"    Skipping — missing p1 or label columns")
                continue
            metrics = compute_calibration_metrics(preds)
            if not metrics:
                print(f"    Skipping — insufficient data")
                continue
            rows.append({
                "model": r["model"],
                "dataset": r["dataset"],
                **metrics,
            })
        except Exception as e:
            print(f"    Error: {e}")

    if not rows:
        print("No calibration data computed.")
        return

    summary_df = pd.DataFrame(rows)
    print("\nCalibration Summary:")
    print(summary_df.to_string())

    out_csv = out / "calibration_all_datasets_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    make_calibration_plot(summary_df, out)
    write_findings_md(summary_df, out)
    print("Done.")


def make_calibration_plot(df: pd.DataFrame, out: Path) -> None:
    datasets = sorted(df["dataset"].unique())
    models = [m for m in CORE_MODELS if m in df["model"].unique()]

    x = np.arange(len(datasets))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, model in enumerate(models):
        model_df = df[df["model"] == model]
        ece_vals = []
        for ds in datasets:
            row = model_df[model_df["dataset"] == ds]
            ece_vals.append(float(row["ece"].values[0]) if len(row) > 0 else np.nan)

        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, ece_vals, width * 0.9,
            label=MODEL_LABELS.get(model, model),
            color=MODEL_COLORS.get(model, "gray"),
            alpha=0.85,
        )
        # Annotate bars
        for bar, val in zip(bars, ece_vals):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.003,
                    f"{val:.3f}",
                    ha="center", va="bottom", fontsize=7, rotation=0,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=10)
    ax.set_ylabel("Expected Calibration Error (ECE)", fontsize=11)
    ax.set_title("Model Calibration (ECE) Across Datasets", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    out_png = out / "calibration_all_datasets_plot.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def write_findings_md(df: pd.DataFrame, out: Path) -> None:
    lines = []
    lines.append("# Calibration Across All Datasets\n\n")
    lines.append("## Overview\n\n")
    lines.append("ECE (Expected Calibration Error) measures the average discrepancy between predicted confidence ")
    lines.append("and empirical accuracy. Lower ECE = better calibration.\n\n")

    lines.append("## Results Table\n\n")
    lines.append("| Model | Dataset | N | ECE | MCE | Brier Score | Log Loss |\n")
    lines.append("|-------|---------|---|-----|-----|-------------|----------|\n")
    for _, r in df.sort_values(["model", "dataset"]).iterrows():
        lines.append(f"| {r['model']} | {r['dataset']} | {r['n']} | {r['ece']:.4f} | {r['mce']:.4f} | {r['brier_score']:.4f} | {r['log_loss']:.4f} |\n")
    lines.append("\n")

    # Find consistently miscalibrated models
    model_mean_ece = df.groupby("model")["ece"].mean().sort_values(ascending=False)
    lines.append("## Key Findings\n\n")
    lines.append("### Consistently Miscalibrated Models\n\n")
    lines.append("Mean ECE across all datasets:\n\n")
    for model, ece in model_mean_ece.items():
        label = MODEL_LABELS.get(model, model)
        lines.append(f"- **{label}**: mean ECE = {ece:.4f}\n")
    lines.append("\n")

    worst_model = model_mean_ece.index[0]
    best_model = model_mean_ece.index[-1]
    lines.append(f"**{MODEL_LABELS.get(worst_model, worst_model)}** is the most miscalibrated model across datasets ")
    lines.append(f"(mean ECE = {model_mean_ece[worst_model]:.4f}), while ")
    lines.append(f"**{MODEL_LABELS.get(best_model, best_model)}** achieves the best calibration ")
    lines.append(f"(mean ECE = {model_mean_ece[best_model]:.4f}).\n\n")

    # Check dataset-dependence
    dataset_std = df.groupby("model")["ece"].std()
    lines.append("### Model-Inherent vs. Dataset-Dependent Miscalibration\n\n")
    lines.append("Models with high ECE variance across datasets have *dataset-dependent* miscalibration; ")
    lines.append("models with low variance have *model-inherent* miscalibration.\n\n")
    for model, std in dataset_std.sort_values(ascending=False).items():
        if pd.isna(std):
            continue
        label = MODEL_LABELS.get(model, model)
        nature = "dataset-dependent" if std > 0.03 else "model-inherent"
        lines.append(f"- **{label}**: ECE std = {std:.4f} → primarily {nature}\n")
    lines.append("\n")

    lines.append("### Dissertation Implication\n\n")
    lines.append("Calibration quality varies significantly both across models and across datasets. ")
    lines.append("Models cannot be assumed to be well-calibrated simply because they perform well by F1 — ")
    lines.append("calibration must be measured and reported separately, especially for deployment contexts ")
    lines.append("where predicted scores are used as decision thresholds.\n")

    out_md = out / "calibration_all_datasets_findings.md"
    out_md.write_text("".join(lines), encoding="utf-8")
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
