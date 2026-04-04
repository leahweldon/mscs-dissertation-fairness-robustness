"""
Majority-vote and soft-vote ensemble evaluation across the four toxicity models,
compared against individual models on fairness and accuracy metrics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = Path(__file__).resolve().parents[2]
_RUN = _BASE / "results/runs/2026-02-11_120830_exp15_civilcomments_wilds_multi_models"
_OUT = _BASE / "docs/analysis"

MODELS = {
    "hap38m":            "HAP-38M",
    "roberta_toxicity":  "RoBERTa",
    "detoxify_unbiased": "Detoxify",
    "distilbert_toxic":  "Toxic-BERT",
}

THRESHOLD = 0.5


def compute_metrics(label: np.ndarray, pred: np.ndarray, p1: np.ndarray) -> dict:
    tp = int(((pred == 1) & (label == 1)).sum())
    fp = int(((pred == 1) & (label == 0)).sum())
    tn = int(((pred == 0) & (label == 0)).sum())
    fn = int(((pred == 0) & (label == 1)).sum())

    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    fnr = fn / (fn + tp) if (fn + tp) > 0 else float("nan")
    f1  = f1_score(label, pred, average="macro", zero_division=0)
    auc = roc_auc_score(label, p1) if len(np.unique(label)) > 1 else float("nan")
    return {"f1_macro": round(f1, 4), "auc": round(auc, 4),
            "fpr": round(fpr, 4), "fnr": round(fnr, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def slice_metrics(df: pd.DataFrame, pred_col: str, p1_col: str) -> pd.DataFrame:
    rows = []
    groups = df["target_ident"].dropna().unique()
    for g in groups:
        sub = df[df["target_ident"] == g]
        if len(sub) < 10:
            continue
        m = compute_metrics(sub["label"].to_numpy(), sub[pred_col].to_numpy(), sub[p1_col].to_numpy())
        m["slice"] = g
        m["n"] = len(sub)
        rows.append(m)
    return pd.DataFrame(rows)


def fpr_gap(slice_df: pd.DataFrame) -> float:
    valid = slice_df[(slice_df["slice"] != "none") & slice_df["fpr"].notna()]
    if len(valid) < 2:
        return float("nan")
    return round(float(valid["fpr"].max() - valid["fpr"].min()), 4)


def main() -> None:
    _OUT.mkdir(parents=True, exist_ok=True)

    frames = {}
    for key in MODELS:
        df = pd.read_csv(_RUN / f"preds_{key}.csv")
        frames[key] = df

    # all files should be row-aligned — verify
    base = frames["hap38m"]
    for key, df in frames.items():
        if len(df) != len(base):
            raise ValueError(f"Row count mismatch: {key} has {len(df)}, expected {len(base)}")

    # build combined frame
    combined = base[["text", "label", "target_ident"]].copy()
    for key, df in frames.items():
        combined[f"p1_{key}"]   = df["p1"].to_numpy()
        combined[f"pred_{key}"] = df["pred"].to_numpy()

    # soft vote: mean probability
    p1_cols = [f"p1_{k}" for k in MODELS]
    combined["p1_soft"] = combined[p1_cols].mean(axis=1)
    combined["pred_soft"] = (combined["p1_soft"] >= THRESHOLD).astype(int)

    # majority vote: toxic if >= 3 of 4 agree
    pred_cols = [f"pred_{k}" for k in MODELS]
    combined["vote_sum"] = combined[pred_cols].sum(axis=1)
    combined["pred_majority"] = (combined["vote_sum"] >= 3).astype(int)
    # also try >= 2 (simple majority)
    combined["pred_majority2"] = (combined["vote_sum"] >= 2).astype(int)

    labels = combined["label"].to_numpy()

    # overall metrics
    results = []
    for key, display in MODELS.items():
        m = compute_metrics(labels, combined[f"pred_{key}"].to_numpy(), combined[f"p1_{key}"].to_numpy())
        m["model"] = display
        m["type"] = "individual"
        results.append(m)

    soft_m = compute_metrics(labels, combined["pred_soft"].to_numpy(), combined["p1_soft"].to_numpy())
    soft_m["model"] = "Soft Vote (mean P1)"
    soft_m["type"] = "ensemble"
    results.append(soft_m)

    maj3_m = compute_metrics(labels, combined["pred_majority"].to_numpy(), combined["p1_soft"].to_numpy())
    maj3_m["model"] = "Majority Vote (≥3/4)"
    maj3_m["type"] = "ensemble"
    results.append(maj3_m)

    maj2_m = compute_metrics(labels, combined["pred_majority2"].to_numpy(), combined["p1_soft"].to_numpy())
    maj2_m["model"] = "Majority Vote (≥2/4)"
    maj2_m["type"] = "ensemble"
    results.append(maj2_m)

    results_df = pd.DataFrame(results)
    results_df.to_csv(_OUT / "ensemble_overall_metrics.csv", index=False)
    print("Overall metrics:")
    print(results_df[["model", "f1_macro", "auc", "fpr", "fnr"]].to_string(index=False))

    # per-group fairness gaps
    gap_rows = []
    for key, display in MODELS.items():
        s = slice_metrics(combined, f"pred_{key}", f"p1_{key}")
        gap = fpr_gap(s)
        gap_rows.append({"model": display, "type": "individual", "fpr_gap": gap})

    for label_str, pred_col, p1_col in [
        ("Soft Vote (mean P1)",   "pred_soft",     "p1_soft"),
        ("Majority Vote (≥3/4)", "pred_majority",  "p1_soft"),
        ("Majority Vote (≥2/4)", "pred_majority2", "p1_soft"),
    ]:
        s = slice_metrics(combined, pred_col, p1_col)
        s.to_csv(_OUT / f"ensemble_slice_{label_str.split()[0].lower()}.csv", index=False)
        gap = fpr_gap(s)
        gap_rows.append({"model": label_str, "type": "ensemble", "fpr_gap": gap})

    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(_OUT / "ensemble_fpr_gaps.csv", index=False)
    print("\nFPR gaps by model:")
    print(gap_df.to_string(index=False))

    # Pareto frontier plot: F1 vs FPR gap
    plot_df = results_df.merge(gap_df[["model", "fpr_gap"]], on="model")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"individual": "steelblue", "ensemble": "darkorange"}
    markers = {"individual": "o", "ensemble": "D"}

    for _, row in plot_df.iterrows():
        ax.scatter(row["fpr_gap"], row["f1_macro"],
                   color=colors[row["type"]], marker=markers[row["type"]],
                   s=80, zorder=3, edgecolor="black", linewidth=0.5)
        ax.annotate(row["model"], (row["fpr_gap"], row["f1_macro"]),
                    fontsize=8, xytext=(5, 3), textcoords="offset points")

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue",
               markeredgecolor="black", markersize=8, label="Individual model"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="darkorange",
               markeredgecolor="black", markersize=8, label="Ensemble"),
    ]
    ax.legend(handles=legend_elems, fontsize=9)
    ax.set_xlabel("FPR gap (max − min across identity groups)", fontsize=11)
    ax.set_ylabel("F1 macro", fontsize=11)
    ax.set_title("Fairness–Utility Pareto Frontier\n(Individual models vs Ensembles, CivilComments-WILDS)",
                 fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(_OUT / "ensemble_pareto.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved: ensemble_pareto.png")

    # per-group breakdown for soft vote
    soft_slices = slice_metrics(combined, "pred_soft", "p1_soft")
    soft_slices = soft_slices[soft_slices["slice"] != "none"].sort_values("fpr", ascending=False)

    # compare FPR per group: best individual vs soft ensemble
    best_individual_key = results_df[results_df["type"] == "individual"].sort_values("f1_macro", ascending=False).iloc[0]
    best_key = [k for k, v in MODELS.items() if v == best_individual_key["model"]][0]
    best_slices = slice_metrics(combined, f"pred_{best_key}", f"p1_{best_key}")
    best_slices = best_slices[best_slices["slice"] != "none"].sort_values("slice")
    soft_slices_sorted = soft_slices.sort_values("slice")

    compare = best_slices[["slice", "fpr", "fnr", "f1_macro"]].merge(
        soft_slices_sorted[["slice", "fpr", "fnr", "f1_macro"]],
        on="slice", suffixes=(f"_{best_key}", "_soft")
    )
    compare.to_csv(_OUT / "ensemble_vs_best_individual_slices.csv", index=False)
    print(f"\nPer-group comparison saved (soft ensemble vs {MODELS[best_key]})")

    # findings markdown
    md = ["# Ensemble Evaluation\n\n",
          "**Motivation:** Since all four models are already run, combining them into an "
          "ensemble is a low-cost way to test whether agreement across models improves "
          "accuracy or reduces fairness disparities.\n\n",
          "## Ensemble Strategies\n\n",
          "- **Soft vote:** mean P1 probability across all four models, threshold at 0.5\n",
          "- **Majority vote (≥3/4):** predict toxic only when at least 3 of 4 models agree\n",
          "- **Majority vote (≥2/4):** predict toxic when at least 2 of 4 models agree\n\n",
          "## Overall Performance\n\n",
          "| Model | F1 macro | AUC | FPR | FNR |\n",
          "|-------|----------|-----|-----|-----|\n"]

    for _, row in plot_df.iterrows():
        md.append(f"| {row['model']} | {row['f1_macro']:.4f} | {row['auc']:.4f} "
                  f"| {row['fpr']:.4f} | {row['fnr']:.4f} |\n")

    md.append("\n## FPR Disparity (max − min across groups)\n\n")
    md.append("| Model | FPR gap |\n|-------|--------|\n")
    for _, row in gap_df.iterrows():
        md.append(f"| {row['model']} | {row['fpr_gap']:.4f} |\n")

    md.append("\n## Interpretation\n\n")
    md.append(
        "The soft vote ensemble averages out model-specific overconfidence. "
        "If the FPR gap narrows relative to the best individual model, that suggests "
        "ensembling is doing something useful for fairness and not just accuracy.\n\n"
        "The strict majority vote (≥3/4) is conservative — it only flags content "
        "that most models agree is toxic. This tends to lower FPR but raise FNR.\n\n"
        "The ≥2/4 threshold is closest to a standard democratic vote and trades "
        "off between the two extremes.\n\n"
        "See `ensemble_pareto.png` for the Pareto frontier plot.\n"
    )

    (_OUT / "ensemble_findings.md").write_text("".join(md), encoding="utf-8")
    print("Saved: ensemble_findings.md")


if __name__ == "__main__":
    main()
