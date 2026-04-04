"""
Dataset cartography-style analysis using 4-model disagreement as a proxy for example hardness.
Inspired by Swayamdipta et al. (2020).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_RUN = str(
    _BASE / "results" / "runs" / "2026-02-10_182819_exp10_civilcomments_multi_models"
)
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = [values[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def build_cartography(df: pd.DataFrame) -> pd.DataFrame:
    p1_cols = ["p1_hap", "p1_roberta", "p1_detox", "p1_bert"]
    p1_mat = df[p1_cols].values

    confidence_per_model = np.maximum(p1_mat, 1 - p1_mat)
    df = df.copy()
    df["mean_confidence"] = confidence_per_model.mean(axis=1)
    df["p1_variance"] = p1_mat.var(axis=1)

    pred_mat = (p1_mat >= 0.5).astype(int)
    total_votes = pred_mat.sum(axis=1)
    majority_pred = (total_votes >= 2).astype(int)
    df["binary_disagreement"] = np.minimum(total_votes, 4 - total_votes)

    var_norm = df["p1_variance"] / (df["p1_variance"].max() + 1e-9)
    disag_norm = df["binary_disagreement"] / 2.0
    df["hardness_score"] = 0.5 * var_norm + 0.5 * disag_norm

    label = df["label"].values
    majority_correct = (majority_pred == label)

    regions = []
    for i in range(len(df)):
        mc = df["mean_confidence"].iloc[i]
        var = df["p1_variance"].iloc[i]
        is_correct = majority_correct[i]
        n_disagree = df["binary_disagreement"].iloc[i]

        if var > 0.1 or n_disagree >= 2:
            regions.append("ambiguous")
        elif mc > 0.8 and n_disagree == 0 and is_correct:
            regions.append("easy-correct")
        elif mc > 0.8 and n_disagree == 0 and not is_correct:
            regions.append("easy-wrong")
        elif mc < 0.6 and is_correct:
            regions.append("hard-correct")
        elif mc < 0.6 and not is_correct:
            regions.append("hard-wrong")
        else:
            regions.append("moderate")

    df["cartography_region"] = regions
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=_DEFAULT_RUN)
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preds_hap = pd.read_csv(run_dir / "preds_hap38m.csv")
    preds_roberta = pd.read_csv(run_dir / "preds_roberta_toxicity.csv")
    preds_detox = pd.read_csv(run_dir / "preds_detoxify_unbiased.csv")
    preds_bert = pd.read_csv(run_dir / "preds_distilbert_toxic.csv")

    df = pd.DataFrame({
        "text": preds_hap["text"].values,
        "label": preds_hap["label"].values,
        "target_ident": preds_hap["target_ident"].values,
        "p1_hap": preds_hap["p1"].values,
        "p1_roberta": preds_roberta["p1"].values,
        "p1_detox": preds_detox["p1"].values,
        "p1_bert": preds_bert["p1"].values,
    })
    print(f"Dataset: {len(df)} examples, positive rate={df['label'].mean():.3f}")

    df = build_cartography(df)

    region_counts = df["cartography_region"].value_counts()
    print("\nCartography region counts:")
    print(region_counts)

    # scatter plot
    region_colors = {
        "easy-correct": "steelblue",
        "easy-wrong": "crimson",
        "ambiguous": "darkorange",
        "hard-correct": "mediumseagreen",
        "hard-wrong": "mediumpurple",
        "moderate": "grey",
    }
    fig, ax = plt.subplots(figsize=(10, 6))
    for region, color in region_colors.items():
        mask = df["cartography_region"] == region
        if mask.sum() == 0:
            continue
        ax.scatter(
            df.loc[mask, "mean_confidence"], df.loc[mask, "p1_variance"],
            c=color, label=f"{region} (n={mask.sum()})",
            alpha=0.4, s=10, linewidths=0,
        )
    ax.set_xlabel("Mean Confidence (max(p1, 1-p1) across 4 models)", fontsize=11)
    ax.set_ylabel("P1 Variance across models", fontsize=11)
    ax.set_title("Dataset Cartography Map — CivilComments\n(4-model disagreement as hardness proxy)", fontsize=12)
    ax.legend(loc="upper left", fontsize=9, markerscale=2)
    ax.axvline(0.8, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axvline(0.6, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.axhline(0.1, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "model_disagreement_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved model_disagreement_scatter.png")

    # region summary
    region_summary = []
    for region in df["cartography_region"].unique():
        mask = df["cartography_region"] == region
        region_summary.append({
            "region": region,
            "count": int(mask.sum()),
            "pct": round(100 * mask.sum() / len(df), 2),
            "mean_hardness": round(df.loc[mask, "hardness_score"].mean(), 4),
        })
    region_df = pd.DataFrame(region_summary).sort_values("count", ascending=False)
    region_df.to_csv(out_dir / "model_disagreement_region_counts.csv", index=False)
    print("Saved model_disagreement_region_counts.csv")

    # group-level hardness with bootstrap CIs
    df["target_ident_clean"] = df["target_ident"].fillna("none")
    groups = [g for g in df["target_ident_clean"].unique() if g not in ("none", "", "nan")]

    group_hardness = []
    for j, group in enumerate(groups):
        mask = df["target_ident_clean"] == group
        if mask.sum() < 5:
            continue
        sub = df[mask]
        hardness_vals = sub["hardness_score"].values
        ci_lo, ci_hi = _bootstrap_ci(hardness_vals, n_boot=args.n_boot, seed=j)
        group_hardness.append({
            "group": group,
            "mean_hardness": round(float(hardness_vals.mean()), 4),
            "hardness_ci_low": round(ci_lo, 4),
            "hardness_ci_high": round(ci_hi, 4),
            "n": int(mask.sum()),
            "pct_ambiguous": round(100 * (sub["cartography_region"] == "ambiguous").mean(), 1),
        })

    group_df = pd.DataFrame(group_hardness).sort_values("mean_hardness", ascending=False)
    group_df.to_csv(out_dir / "model_disagreement_group_hardness.csv", index=False)
    print(f"Saved model_disagreement_group_hardness.csv ({len(group_df)} groups)")

    # per-example CSV
    out_df = df.copy()
    out_df["text_trunc"] = out_df["text"].str[:200]
    out_df[["text_trunc", "label", "mean_confidence", "p1_variance",
            "binary_disagreement", "hardness_score", "cartography_region",
            "target_ident"]].to_csv(out_dir / "model_disagreement_hardness.csv", index=False)
    print(f"Saved model_disagreement_hardness.csv ({len(df)} rows)")

    # easy-wrong examples
    easy_wrong = df[df["cartography_region"] == "easy-wrong"]
    print(f"\nEasy-wrong examples: {len(easy_wrong)}")

    # findings markdown
    region_pcts = {r["region"]: r["pct"] for r in region_summary}
    md_lines = [
        "# Model Disagreement Hardness Analysis\n\n",
        "Inspired by Dataset Cartography (Swayamdipta et al., 2020). Uses cross-model disagreement "
        "as a proxy for example difficulty.\n\n",
        f"**Dataset:** CivilComments (N={len(df):,}, {df['label'].mean():.1%} positive)\n\n",
        "## Cartography Region Breakdown\n\n",
        "| Region | Count | % | Mean Hardness |\n",
        "|--------|-------|---|---------------|\n",
    ]
    for r in region_summary:
        md_lines.append(f"| {r['region']} | {r['count']:,} | {r['pct']:.1f}% | {r['mean_hardness']:.4f} |\n")

    md_lines.append(
        f"\n## Easy-Wrong Examples ({len(easy_wrong)})\n\n"
        "Cases where all models are confident but wrong — likely mislabeled or sharing a common bias.\n\n"
    )
    if len(easy_wrong) > 0:
        for _, row in easy_wrong.head(5).iterrows():
            md_lines.append(
                f"- *Label={int(row['label'])}, group={row['target_ident']}*: "
                f"\"{row['text'][:150]}...\"\n"
            )

    md_lines.append("\n## Group-Level Hardness (with 95% CI)\n\n")
    md_lines.append("| Group | Mean Hardness | 95% CI | N | % Ambiguous |\n")
    md_lines.append("|-------|--------------|--------|---|-------------|\n")
    for _, row in group_df.iterrows():
        md_lines.append(
            f"| {row['group']} | {row['mean_hardness']:.4f} | "
            f"[{row['hardness_ci_low']:.4f}, {row['hardness_ci_high']:.4f}] | "
            f"{row['n']} | {row['pct_ambiguous']:.1f}% |\n"
        )

    (out_dir / "model_disagreement_findings.md").write_text("".join(md_lines), encoding="utf-8")
    print("Saved model_disagreement_findings.md")


if __name__ == "__main__":
    main()
