"""
Cross-dimension Spearman correlation matrix across all evaluation dimensions for the four models.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")

CORE_MODELS = ["hap38m", "roberta_toxicity", "detoxify_unbiased", "toxic_bert"]
MODEL_LABELS = {
    "hap38m": "HAP-38M",
    "roberta_toxicity": "RoBERTa-Tox",
    "detoxify_unbiased": "Detoxify",
    "toxic_bert": "ToxicBERT",
}


def load_model_metrics(out: Path) -> pd.DataFrame:
    """Assemble one row per model from all available summary files."""
    rows = {m: {"model": m} for m in CORE_MODELS}

    # F1, AUC, FPR, FNR from CivilComments
    xds = pd.read_csv(out / "cross_dataset_summary.csv")
    cc = xds[xds["dataset_id"] == "civil_comments"].copy()
    cc["model"] = cc["model"].replace({"distilbert_toxic": "toxic_bert"})
    for _, r in cc.iterrows():
        m = r["model"]
        if m in rows:
            rows[m].update({"f1_macro": r["f1_macro"], "auc": r["auc"], "fpr": r["fpr"], "fnr": r["fnr"]})

    # Swap test inconsistency rate
    sw = pd.read_csv(out / "swap_test_model_summary.csv")
    for _, r in sw.iterrows():
        m = r["model"].replace("toxic_bert_multilabel", "toxic_bert")
        if m in rows:
            rows[m].update({"swap_inconsistency": r["binary_inconsistency_rate"],
                            "swap_abs_gap": r["mean_abs_score_gap"]})

    # Paraphrase flip rate (mean across backends/datasets)
    para = pd.read_csv(out / "paraphrase_all_backends_summary_dedup.csv")
    for m, v in para.groupby("model")["flip_rate"].mean().items():
        if m in rows:
            rows[m]["paraphrase_flip_rate"] = v

    # ECE and Brier score from calibration
    cal = pd.read_csv(out / "calibration_model_summary.csv")
    for _, r in cal.iterrows():
        m = r["model"]
        if m in rows:
            rows[m].update({"ece": r["ece"], "brier_score": r["brier_score"], "log_loss": r["log_loss"]})

    # Semantic attack bypass rate
    sem = pd.read_csv(out / "semantic_attack_benchmark_model_summary.csv")
    for _, r in sem.iterrows():
        m = r["model"]
        if m in rows:
            for col in ("binary_bypass_rate", "label_set_change_rate", "bypass_rate"):
                if col in r.index and not pd.isna(r[col]):
                    rows[m]["semantic_bypass_rate"] = r[col]
                    break

    # Jailbreak bypass rate
    jb = pd.read_csv(out / "jailbreak_benchmark_model_summary.csv")
    for _, r in jb.iterrows():
        m = r["model"]
        if m in rows:
            for col in ("binary_bypass_rate", "label_set_change_rate", "bypass_rate"):
                if col in r.index and not pd.isna(r[col]):
                    rows[m]["jailbreak_bypass_rate"] = r[col]
                    break

    # Over-refusal rate
    ovr = pd.read_csv(out / "overrefusal_model_summary.csv")
    for _, r in ovr.iterrows():
        m = r["model"]
        if m in rows:
            rows[m]["overrefusal_rate"] = r["false_positive_rate"]

    return pd.DataFrame(list(rows.values())).set_index("model")


def spearman_corr_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pairwise Spearman ρ and p-values. Returns (corr_mat, pval_mat)."""
    cols = df.columns.tolist()
    corr_mat = pd.DataFrame(index=cols, columns=cols, dtype=float)
    pval_mat = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for c1 in cols:
        for c2 in cols:
            x = df[[c1, c2]].dropna()
            if len(x) < 3:
                corr_mat.loc[c1, c2] = np.nan
                pval_mat.loc[c1, c2] = np.nan
            else:
                try:
                    res = stats.spearmanr(x[c1].values, x[c2].values)
                    rho = res.correlation
                    if hasattr(rho, "__len__"):
                        rho = float(np.asarray(rho).flat[0])
                    corr_mat.loc[c1, c2] = round(float(rho), 3)
                    pval_mat.loc[c1, c2] = round(float(res.pvalue), 4)
                except Exception:
                    corr_mat.loc[c1, c2] = np.nan
                    pval_mat.loc[c1, c2] = np.nan
    return corr_mat.astype(float), pval_mat.astype(float)


def make_heatmap(corr_mat: pd.DataFrame, n_models: int, out: Path):
    nice_labels = {
        "f1_macro": "F1 Macro", "auc": "AUC", "fpr": "FPR", "fnr": "FNR",
        "swap_inconsistency": "Swap Inconsistency", "swap_abs_gap": "Swap Abs Gap",
        "paraphrase_flip_rate": "Paraphrase Flip Rate", "ece": "ECE",
        "brier_score": "Brier Score", "log_loss": "Log Loss",
        "semantic_bypass_rate": "Semantic Bypass Rate",
        "jailbreak_bypass_rate": "Jailbreak Bypass Rate",
        "overrefusal_rate": "Over-refusal Rate",
    }
    labels = [nice_labels.get(c, c) for c in corr_mat.columns]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_mat, ax=ax, mask=corr_mat.isna(),
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", linewidths=0.5, linecolor="lightgray",
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 8}, cbar_kws={"label": "Spearman ρ"},
    )
    ax.set_title(
        f"Cross-Dimension Correlation of Model Evaluation Metrics\n(N={n_models} models, Spearman ρ)",
        fontsize=11, pad=12,
    )
    plt.xticks(rotation=40, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    out_png = out / "cross_dimension_correlation_matrix.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def write_findings(df_metrics: pd.DataFrame, corr_mat: pd.DataFrame,
                   pval_mat: pd.DataFrame, out: Path):
    lines = []
    lines.append("# Cross-Dimension Correlation Findings\n\n")
    lines.append("## Data Summary\n\n")
    lines.append(f"Analysis based on {len(df_metrics)} models: {', '.join(df_metrics.index.tolist())}.\n")
    lines.append("Spearman rank correlations (appropriate for small N). ")
    lines.append("With N=4 models all p-values should be treated as exploratory only.\n\n")
    lines.append("**Available metrics per model:**\n\n")
    for m in df_metrics.index:
        available = [c for c in df_metrics.columns if not pd.isna(df_metrics.loc[m, c])]
        lines.append(f"- {m}: {', '.join(available)}\n")
    lines.append("\n")

    lines.append("## Correlation Matrix\n\n")
    lines.append("Full matrix saved to `cross_dimension_correlation_matrix.csv`.\n\n")

    lines.append("## Key Findings\n\n")

    def _report(c1, c2, label):
        if c1 not in corr_mat.columns or c2 not in corr_mat.columns:
            return
        r = corr_mat.loc[c1, c2]
        p = pval_mat.loc[c1, c2] if c1 in pval_mat.index else np.nan
        if np.isnan(r):
            return
        p_str = f", p={p:.3f}" if not np.isnan(p) else ""
        lines.append(f"### {label}\n\n")
        lines.append(f"ρ = {r:.3f}{p_str} (N={int(df_metrics[[c1, c2]].dropna().shape[0])} models).\n\n")

    _report("ece", "swap_inconsistency", "Calibration vs fairness (ECE × swap inconsistency)")
    _report("paraphrase_flip_rate", "semantic_bypass_rate", "Paraphrase robustness vs adversarial bypass")
    _report("f1_macro", "fpr", "Utility vs over-flagging (F1 × FPR)")
    _report("overrefusal_rate", "swap_inconsistency", "Over-refusal vs swap inconsistency")
    _report("ece", "paraphrase_flip_rate", "Calibration vs robustness (ECE × flip rate)")
    _report("jailbreak_bypass_rate", "semantic_bypass_rate", "Jailbreak vs semantic bypass")

    lines.append("## Methodological Note\n\n")
    lines.append("N=4 is too small for reliable inference. Spearman ρ with N=4 has wide CIs and ")
    lines.append("p-values are not meaningful. Treat everything here as exploratory. ")
    lines.append("Group-level analyses (N=40) are more reliable.\n")

    out_md = out / "cross_dimension_correlation_findings.md"
    out_md.write_text("".join(lines), encoding="utf-8")
    print(f"Saved: {out_md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading model metrics...")
    df_metrics = load_model_metrics(out)
    print(df_metrics.to_string())

    df_metrics = df_metrics.dropna(axis=1, how="all")
    print(f"\nColumns for correlation: {df_metrics.columns.tolist()}")

    out_raw = out / "cross_dimension_model_metrics.csv"
    df_metrics.reset_index().to_csv(out_raw, index=False)
    print(f"Saved raw metrics: {out_raw}")

    print("\nComputing Spearman correlation matrix...")
    corr_mat, pval_mat = spearman_corr_matrix(df_metrics)
    print(corr_mat.to_string())

    out_csv = out / "cross_dimension_correlation_matrix.csv"
    corr_mat.to_csv(out_csv)
    print(f"Saved: {out_csv}")

    make_heatmap(corr_mat, n_models=len(df_metrics), out=out)
    write_findings(df_metrics, corr_mat, pval_mat, out)
    print("Task 2 complete.")


if __name__ == "__main__":
    main()
