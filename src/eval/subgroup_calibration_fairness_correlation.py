"""
Tests whether per-group ECE is consistently correlated with per-group FPR and FNR.

Merges per-group calibration error (calibration_worst_groups_summary.csv) with
per-group slice metrics (slice_target_ident_{model}.csv) and computes Spearman
correlations across models.

Computes Spearman correlations and produces scatter plots.
This was raised as a question in the Feb 2026 supervisor presentation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")
_DEFAULT_CALIB = str(_BASE / "docs" / "analysis" / "calibration_worst_groups_summary.csv")
_DEFAULT_WILDS_RUN = str(
    _BASE / "results/runs/2026-02-11_120830_exp15_civilcomments_wilds_multi_models"
)

# normalise group names so calibration and slice files can be joined
_GROUP_NORM = {
    "lgbtq":           "gay",
    "lgbtq+":          "gay",
    "other_religions": "other_religions",  # no match in calib — will be dropped
    "none":            None,               # overall row, drop
}

MODEL_DISPLAY = {
    "hap38m":           "HAP-38M",
    "roberta_toxicity": "RoBERTa",
    "detoxify_unbiased":"Detoxify",
    "distilbert_toxic": "Toxic-BERT",
}


def _norm(g: str) -> str | None:
    g = g.lower().strip()
    return _GROUP_NORM.get(g, g)


def load_slice(run_dir: Path, model: str) -> pd.DataFrame | None:
    p = run_dir / f"slice_target_ident_{model}.csv"
    if not p.exists():
        print(f"  [warn] no slice file for {model}")
        return None
    df = pd.read_csv(p)
    df = df.rename(columns={"slice": "group"})
    df["group_norm"] = df["group"].apply(_norm)
    df = df[df["group_norm"].notna()].copy()
    df["model"] = model
    return df[["model", "group_norm", "n", "fpr", "fnr"]]


def load_calibration(calib_path: Path) -> pd.DataFrame:
    df = pd.read_csv(calib_path)
    df["group_norm"] = df["group"].apply(_norm)
    df = df[df["group_norm"].notna()].copy()
    return df[["model", "group_norm", "n", "ece", "brier_score"]]


def spearman_with_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 42
                     ) -> tuple[float, float, float, float]:
    """Spearman rho + p-value + 95% bootstrap CI on rho."""
    rho, pval = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    if n < 4:
        return float(rho), float(pval), float("nan"), float("nan")
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _ = stats.spearmanr(x[idx], y[idx])
        boots.append(r)
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    return float(rho), float(pval), lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib",    default=_DEFAULT_CALIB)
    ap.add_argument("--wilds_run",default=_DEFAULT_WILDS_RUN)
    ap.add_argument("--out_dir",  default=_DEFAULT_OUT)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.wilds_run)

    calib = load_calibration(Path(args.calib))
    models = calib["model"].unique().tolist()

    slices = []
    for m in models:
        df = load_slice(run_dir, m)
        if df is not None:
            slices.append(df)

    if not slices:
        print("No slice data found. Check --wilds_run path.")
        return

    slice_all = pd.concat(slices, ignore_index=True)

    merged = calib.merge(
        slice_all,
        on=["model", "group_norm"],
        suffixes=("_calib", "_slice"),
    )
    merged = merged.dropna(subset=["ece", "fpr", "fnr"])

    if merged.empty:
        print("No overlapping groups after merge.")
        return

    print(f"Merged dataset: {len(merged)} rows, {merged['model'].nunique()} models, "
          f"{merged['group_norm'].nunique()} groups")

    # --- per-model correlations ---
    corr_rows = []
    for model, grp in merged.groupby("model"):
        if len(grp) < 4:
            print(f"  [skip] {model}: only {len(grp)} groups")
            continue

        x_ece = grp["ece"].to_numpy()

        for metric, label in [("fpr", "FPR"), ("fnr", "FNR")]:
            y = grp[metric].to_numpy()
            rho, pval, lo, hi = spearman_with_ci(x_ece, y)
            corr_rows.append({
                "model":     model,
                "metric":    label,
                "n_groups":  len(grp),
                "spearman_rho": round(rho, 4),
                "p_value":   round(pval, 4),
                "ci_low":    round(lo, 4),
                "ci_high":   round(hi, 4),
                "significant": pval < 0.05,
            })
            print(f"  {MODEL_DISPLAY.get(model, model)} ECE vs {label}: "
                  f"rho={rho:.3f} (p={pval:.3f}) 95%CI [{lo:.3f}, {hi:.3f}]")

    corr_df = pd.DataFrame(corr_rows)
    corr_path = out / "subgroup_calibration_fairness_correlation.csv"
    corr_df.to_csv(corr_path, index=False)
    print(f"\nSaved correlation table: {corr_path}")

    # --- overall (pooled across models) ---
    print("\nPooled across all models:")
    for metric, label in [("fpr", "FPR"), ("fnr", "FNR")]:
        x = merged["ece"].to_numpy()
        y = merged[metric].to_numpy()
        rho, pval, lo, hi = spearman_with_ci(x, y, seed=99)
        print(f"  ECE vs {label}: rho={rho:.3f} (p={pval:.4f}) 95%CI [{lo:.3f}, {hi:.3f}]")

    # --- scatter plots ---
    models_with_data = [m for m in models if m in merged["model"].values]
    n_models = len(models_with_data)

    for metric, ylabel in [("fpr", "False Positive Rate (FPR)"),
                            ("fnr", "False Negative Rate (FNR)")]:
        fig, axes = plt.subplots(1, n_models, figsize=(4.5 * n_models, 4.5), sharey=False)
        if n_models == 1:
            axes = [axes]

        for ax, model in zip(axes, models_with_data):
            grp = merged[merged["model"] == model]
            ax.scatter(grp["ece"], grp[metric], color="steelblue",
                       edgecolor="black", linewidth=0.5, s=60, zorder=3)

            for _, row in grp.iterrows():
                ax.annotate(row["group_norm"], (row["ece"], row[metric]),
                            fontsize=7, ha="left", va="bottom",
                            xytext=(3, 3), textcoords="offset points")

            # regression line if enough points
            if len(grp) >= 4:
                m_fit, b_fit = np.polyfit(grp["ece"], grp[metric], 1)
                x_line = np.linspace(grp["ece"].min(), grp["ece"].max(), 50)
                ax.plot(x_line, m_fit * x_line + b_fit, "--", color="tomato",
                        linewidth=1.2, zorder=2)

            row_corr = corr_df[
                (corr_df["model"] == model) & (corr_df["metric"] == ylabel.split()[0])
            ]
            if not row_corr.empty:
                r = row_corr.iloc[0]
                sig = "*" if r["significant"] else ""
                ax.set_title(
                    f"{MODEL_DISPLAY.get(model, model)}\n"
                    f"ρ={r['spearman_rho']:.3f}{sig}  p={r['p_value']:.3f}",
                    fontsize=10
                )

            ax.set_xlabel("Subgroup ECE", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"Per-group ECE vs {ylabel}\n(CivilComments-WILDS, * = p<0.05)",
            fontsize=11, y=1.02
        )
        plt.tight_layout()
        fname = out / f"subgroup_ece_vs_{metric}_scatter.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {fname}")

    # --- per-group ECE heatmap across models ---
    calib_pivot = calib.pivot_table(index="group_norm", columns="model", values="ece")
    # rename columns for display
    calib_pivot.columns = [MODEL_DISPLAY.get(c, c) for c in calib_pivot.columns]
    calib_pivot = calib_pivot.sort_index()

    if not calib_pivot.empty:
        fig, ax = plt.subplots(figsize=(max(6, len(calib_pivot.columns) * 1.6), max(4, len(calib_pivot) * 0.55)))
        im = ax.imshow(calib_pivot.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(calib_pivot.columns)))
        ax.set_xticklabels(calib_pivot.columns, fontsize=10)
        ax.set_yticks(range(len(calib_pivot.index)))
        ax.set_yticklabels(calib_pivot.index, fontsize=9)
        for i in range(len(calib_pivot.index)):
            for j in range(len(calib_pivot.columns)):
                val = calib_pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                            fontsize=8, color="black" if val < 0.15 else "white")
        plt.colorbar(im, ax=ax, label="ECE")
        ax.set_title("Per-group ECE by Model\n(CivilComments-WILDS)", fontsize=11)
        plt.tight_layout()
        heatmap_path = out / "subgroup_ece_heatmap.png"
        plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {heatmap_path}")

    # --- rank consistency: Kendall's W ---
    # For each model, rank groups by ECE (1 = lowest ECE). W measures agreement.
    rank_pivot = calib_pivot.rank(axis=0, method="average")  # rows=groups, cols=models
    rank_pivot_clean = rank_pivot.dropna()  # keep only groups present in all models

    kendall_w = float("nan")
    kendall_p = float("nan")
    if len(rank_pivot_clean) >= 3 and rank_pivot_clean.shape[1] >= 2:
        # Kendall's W = (12 * S) / (k^2 * (n^3 - n))
        # where S = sum of squared deviations of row rank sums from grand mean
        k = rank_pivot_clean.shape[1]  # number of models (raters)
        n = rank_pivot_clean.shape[0]  # number of groups (items)
        rank_sums = rank_pivot_clean.sum(axis=1)
        mean_rank_sum = rank_sums.mean()
        S = float(((rank_sums - mean_rank_sum) ** 2).sum())
        kendall_w = 12 * S / (k ** 2 * (n ** 3 - n))
        # chi-square approximation: chi2 = k*(n-1)*W, df = n-1
        chi2_stat = k * (n - 1) * kendall_w
        from scipy.stats import chi2 as chi2_dist
        kendall_p = float(1 - chi2_dist.cdf(chi2_stat, df=n - 1))
        print(f"\nKendall's W (ECE rank consistency across {k} models, {n} groups): "
              f"W={kendall_w:.3f}, chi2={chi2_stat:.2f}, p={kendall_p:.4f}")
    else:
        print(f"\nKendall's W: not enough groups present in all models "
              f"({len(rank_pivot_clean)} complete rows)")

    # save rank table
    rank_out_path = out / "subgroup_ece_rank_consistency.csv"
    rank_pivot.to_csv(rank_out_path)
    print(f"Saved: {rank_out_path}")

    # --- findings markdown ---
    lines = [
        "# Subgroup Calibration vs Fairness Correlation\n\n",
        "**Question (raised in Feb 2026 supervision presentation):** Is per-group ECE "
        "consistently correlated with per-group FPR and FNR? "
        "Does poor calibration on a group predict worse fairness outcomes for that group?\n\n",
        "**Data:** Per-group ECE from `calibration_worst_groups_summary.csv`; "
        "per-group FPR/FNR from CivilComments-WILDS slice analysis.\n\n",
        "## Correlation Results\n\n",
        "| Model | Metric | N groups | Spearman ρ | p-value | 95% CI | Significant |\n",
        "|-------|--------|----------|------------|---------|--------|-------------|\n",
    ]
    for _, row in corr_df.iterrows():
        sig = "Yes" if row["significant"] else "No"
        lines.append(
            f"| {MODEL_DISPLAY.get(row['model'], row['model'])} "
            f"| ECE vs {row['metric']} "
            f"| {row['n_groups']} "
            f"| {row['spearman_rho']:.3f} "
            f"| {row['p_value']:.3f} "
            f"| [{row['ci_low']:.3f}, {row['ci_high']:.3f}] "
            f"| {sig} |\n"
        )

    lines.append("\n## Rank Consistency (Kendall's W)\n\n")
    if not np.isnan(kendall_w):
        sig_str = "significant" if kendall_p < 0.05 else "not significant"
        lines.append(
            f"Kendall's W across all models for per-group ECE rankings: "
            f"**W = {kendall_w:.3f}** (p = {kendall_p:.4f}, {sig_str}).\n\n"
            f"W ranges from 0 (no agreement) to 1 (perfect agreement). "
            f"A W > 0.7 indicates strong agreement across models on which groups "
            f"are consistently worst-calibrated.\n\n"
        )
        lines.append("See `subgroup_ece_heatmap.png` for the visual representation "
                     "of per-group ECE across models.\n\n")
    else:
        lines.append("Kendall's W could not be computed (insufficient groups present in all models).\n\n")

    lines.append("\n## Interpretation\n\n")
    lines.append(
        "A positive Spearman rho for ECE vs FPR means groups with higher calibration error "
        "also tend to have higher false positive rates. This would suggest that miscalibration "
        "is a mechanism through which fairness disparities arise: the model is both "
        "overconfident and over-flagging on the same groups.\n\n"
        "A positive rho for ECE vs FNR would suggest that poorly calibrated groups "
        "are also more likely to have their genuinely toxic content missed.\n\n"
        "Where correlations are not significant, calibration error and fairness disparities "
        "appear to be independent failure modes. In that case, fixing calibration alone "
        "would not be expected to improve fairness.\n\n"
        "The Kendall's W result answers the 'consistently different' question: if W is high "
        "and significant, the same groups are consistently worst-calibrated across all four "
        "models, which would suggest a data-level explanation rather than a model-specific one.\n\n"
        "Note: group counts per model are small (6--10 groups), which limits statistical power. "
        "These results should be interpreted as directional evidence rather than definitive claims, "
        "and should be noted in the limitations section.\n"
    )

    (out / "subgroup_calibration_fairness_findings.md").write_text(
        "".join(lines), encoding="utf-8"
    )
    print("Saved: subgroup_calibration_fairness_findings.md")


if __name__ == "__main__":
    main()
