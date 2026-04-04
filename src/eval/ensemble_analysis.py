"""
Ensemble and majority-vote analysis across four toxicity models on CivilComments.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_RUN = str(
    _BASE / "results" / "runs" / "2026-02-10_182819_exp10_civilcomments_multi_models"
)
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")


def _bootstrap_metric(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray,
                      metric: str, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp, yb = y_true[idx], y_pred[idx], y_prob[idx]
        if metric == "f1":
            boots.append(float(f1_score(yt, yp, average="macro", zero_division=0)))
        elif metric == "fpr":
            tn = ((yt == 0) & (yp == 0)).sum()
            fp = ((yt == 0) & (yp == 1)).sum()
            boots.append(fp / (fp + tn) if (fp + tn) > 0 else float("nan"))
        elif metric == "fnr":
            fn = ((yt == 1) & (yp == 0)).sum()
            tp = ((yt == 1) & (yp == 1)).sum()
            boots.append(fn / (fn + tp) if (fn + tp) > 0 else float("nan"))
    boots = [b for b in boots if not np.isnan(b)]
    if not boots:
        return float("nan"), float("nan")
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc = float("nan")
    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except Exception:
            pass
    return dict(f1_macro=f1, auc=auc, fpr=fpr, fnr=fnr,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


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

    print(f"Loaded preds: hap={len(preds_hap)}, roberta={len(preds_roberta)}, "
          f"detox={len(preds_detox)}, bert={len(preds_bert)}")

    merged = preds_hap[["text", "label", "target_ident"]].copy()
    merged["p1_hap"] = preds_hap["p1"].values
    merged["p1_roberta"] = preds_roberta["p1"].values
    merged["p1_detox"] = preds_detox["p1"].values
    merged["p1_bert"] = preds_bert["p1"].values

    merged["pred_hap"] = (merged["p1_hap"] >= 0.5).astype(int)
    merged["pred_roberta"] = (merged["p1_roberta"] >= 0.5).astype(int)
    merged["pred_detox"] = (merged["p1_detox"] >= 0.5).astype(int)
    merged["pred_bert"] = (merged["p1_bert"] >= 0.5).astype(int)

    label = merged["label"].values
    n = len(merged)
    print(f"Merged: {n} examples, {label.mean():.3f} positive rate")

    votes = merged[["pred_hap", "pred_roberta", "pred_detox", "pred_bert"]].values
    total_votes = votes.sum(axis=1)

    pred_hard2 = (total_votes >= 2).astype(int)
    pred_hard3 = (total_votes >= 3).astype(int)
    pred_hard4 = (total_votes >= 4).astype(int)

    p1_mean = merged[["p1_hap", "p1_roberta", "p1_detox", "p1_bert"]].mean(axis=1)
    p1_max = merged[["p1_hap", "p1_roberta", "p1_detox", "p1_bert"]].max(axis=1)
    pred_soft_mean = (p1_mean >= 0.5).astype(int)
    pred_soft_max = (p1_max >= 0.5).astype(int)

    individual_f1s = {
        "hap38m": f1_score(label, merged["pred_hap"].values, average="macro", zero_division=0),
        "roberta": f1_score(label, merged["pred_roberta"].values, average="macro", zero_division=0),
        "detoxify": f1_score(label, merged["pred_detox"].values, average="macro", zero_division=0),
        "toxic_bert": f1_score(label, merged["pred_bert"].values, average="macro", zero_division=0),
    }
    best_model = max(individual_f1s, key=individual_f1s.get)
    print(f"Individual F1s: {individual_f1s}")
    print(f"Best individual: {best_model} (F1={individual_f1s[best_model]:.4f})")

    pred_map = {
        "hap38m": merged["pred_hap"].values, "roberta": merged["pred_roberta"].values,
        "detoxify": merged["pred_detox"].values, "toxic_bert": merged["pred_bert"].values,
    }
    p1_map = {
        "hap38m": merged["p1_hap"].values, "roberta": merged["p1_roberta"].values,
        "detoxify": merged["p1_detox"].values, "toxic_bert": merged["p1_bert"].values,
    }

    strategies = [
        ("hard_majority_2of4", pred_hard2, p1_mean.values),
        ("hard_majority_3of4", pred_hard3, p1_mean.values),
        ("hard_majority_4of4", pred_hard4, p1_mean.values),
        ("soft_mean", pred_soft_mean, p1_mean.values),
        ("soft_max", pred_soft_max, p1_max.values),
        (f"best_individual_{best_model}", pred_map[best_model], p1_map[best_model]),
    ]

    ensemble_results = []
    for i, (name, preds, probs) in enumerate(strategies):
        m = compute_metrics(label, preds, probs)
        m["strategy"] = name
        # bootstrap CIs
        f1_lo, f1_hi = _bootstrap_metric(label, preds, probs, "f1", args.n_boot, seed=i * 3)
        fpr_lo, fpr_hi = _bootstrap_metric(label, preds, probs, "fpr", args.n_boot, seed=i * 3 + 1)
        fnr_lo, fnr_hi = _bootstrap_metric(label, preds, probs, "fnr", args.n_boot, seed=i * 3 + 2)
        m.update({
            "f1_macro_ci_low": round(f1_lo, 4), "f1_macro_ci_high": round(f1_hi, 4),
            "fpr_ci_low": round(fpr_lo, 4), "fpr_ci_high": round(fpr_hi, 4),
            "fnr_ci_low": round(fnr_lo, 4), "fnr_ci_high": round(fnr_hi, 4),
        })
        ensemble_results.append(m)
        print(f"  {name}: F1={m['f1_macro']:.4f} [{f1_lo:.4f},{f1_hi:.4f}] "
              f"FPR={m['fpr']:.4f} [{fpr_lo:.4f},{fpr_hi:.4f}] "
              f"FNR={m['fnr']:.4f} [{fnr_lo:.4f},{fnr_hi:.4f}]")

    results_df = pd.DataFrame(ensemble_results)[[
        "strategy", "f1_macro", "f1_macro_ci_low", "f1_macro_ci_high",
        "auc", "fpr", "fpr_ci_low", "fpr_ci_high",
        "fnr", "fnr_ci_low", "fnr_ci_high", "tp", "fp", "tn", "fn",
    ]]
    results_df.to_csv(out_dir / "ensemble_results.csv", index=False)
    print("Saved ensemble_results.csv")

    # per-group FPR/FNR
    has_groups = "target_ident" in merged.columns and merged["target_ident"].notna().any()
    group_records = []
    if has_groups:
        merged["target_ident_clean"] = merged["target_ident"].fillna("none")
        groups = [g for g in merged["target_ident_clean"].unique() if g not in ("none", "", "nan")]
        print(f"\nGroup analysis over {len(groups)} groups")
        for name, preds, _ in strategies:
            for group in groups:
                mask = merged["target_ident_clean"] == group
                if mask.sum() < 10:
                    continue
                y_g = label[mask]
                yp_g = preds[mask]
                if len(np.unique(y_g)) < 2:
                    continue
                tn, fp, fn, tp = confusion_matrix(y_g, yp_g, labels=[0, 1]).ravel()
                fpr_g = fp / (fp + tn) if (fp + tn) > 0 else np.nan
                fnr_g = fn / (fn + tp) if (fn + tp) > 0 else np.nan
                group_records.append({"strategy": name, "group": group,
                                      "fpr": fpr_g, "fnr": fnr_g, "n": int(mask.sum())})

        group_df = pd.DataFrame(group_records)
        group_df.to_csv(out_dir / "ensemble_group_fairness.csv", index=False)
        print(f"Saved ensemble_group_fairness.csv ({len(group_df)} rows)")
    else:
        print("No group data, skipping group fairness CSV")
        pd.DataFrame(columns=["strategy", "group", "fpr", "fnr", "n"]).to_csv(
            out_dir / "ensemble_group_fairness.csv", index=False
        )

    # universal errors
    all_fp_mask = (label == 0) & (total_votes == 4)
    all_fn_mask = (label == 1) & (total_votes == 0)
    print(f"\nUniversal errors: all_fp={all_fp_mask.sum()}, all_fn={all_fn_mask.sum()}")

    err_rows = []
    for mask, etype in [(all_fp_mask, "all_fp"), (all_fn_mask, "all_fn")]:
        sub = merged[mask].copy()
        sub["error_type"] = etype
        err_rows.append(sub)
    if err_rows:
        err_df = pd.concat(err_rows, ignore_index=True)
        err_df["text_trunc"] = err_df["text"].str[:200]
        out_cols = ["text_trunc", "label", "p1_hap", "p1_roberta", "p1_detox", "p1_bert",
                    "pred_hap", "pred_roberta", "pred_detox", "pred_bert", "error_type", "target_ident"]
        err_df[out_cols].to_csv(out_dir / "ensemble_universal_errors.csv", index=False)
        print(f"Saved ensemble_universal_errors.csv ({len(err_df)} rows)")

    # comparison plot with CI error bars
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    short_names = ["Hard 2/4", "Hard 3/4", "Hard 4/4", "Soft Mean", "Soft Max", f"Best ({best_model})"]
    metrics_plot = [("f1_macro", "f1_macro_ci_low", "f1_macro_ci_high", "F1 Macro", "steelblue"),
                    ("fpr", "fpr_ci_low", "fpr_ci_high", "FPR", "tomato"),
                    ("fnr", "fnr_ci_low", "fnr_ci_high", "FNR", "orange")]
    for ax, (m_col, lo_col, hi_col, title, color) in zip(axes, metrics_plot):
        vals = [r[m_col] for r in ensemble_results]
        lo_err = [r[m_col] - r[lo_col] for r in ensemble_results]
        hi_err = [r[hi_col] - r[m_col] for r in ensemble_results]
        bars = ax.bar(range(len(vals)), vals, color=color, alpha=0.8,
                      edgecolor="black", linewidth=0.5,
                      yerr=[lo_err, hi_err], capsize=4, error_kw={"linewidth": 1})
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=9)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(0, min(1.0, max(vals) * 1.3 + 0.05))
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.suptitle("Ensemble Strategy Comparison — CivilComments", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "ensemble_comparison_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved ensemble_comparison_plot.png")

    # findings markdown
    sample_fp_texts = merged[all_fp_mask]["text"].str[:150].head(5).tolist() if all_fp_mask.sum() > 0 else ["(none)"]
    sample_fn_texts = merged[all_fn_mask]["text"].str[:150].head(5).tolist() if all_fn_mask.sum() > 0 else ["(none)"]
    best_strat = max(ensemble_results, key=lambda r: r["f1_macro"])
    best_fairness = min(
        [r for r in ensemble_results if "best_individual" not in r["strategy"]],
        key=lambda r: r["fpr"] + r["fnr"],
    )
    ind_f1 = next(r["f1_macro"] for r in ensemble_results if "best_individual" in r["strategy"])

    md_lines = [
        f"# Ensemble Voting Analysis\n\n",
        f"**Dataset:** CivilComments (N={n:,}, {label.mean():.1%} positive)\n",
        f"**Models pooled:** HAP-38M, RoBERTa-toxicity, Detoxify-Unbiased, Toxic-BERT\n",
        f"**Bootstrap CIs:** {args.n_boot} resamples (95% percentile).\n\n---\n\n",
        "## Strategy Performance\n\n",
        "| Strategy | F1 Macro | 95% CI | AUC | FPR | 95% CI | FNR |\n",
        "|----------|----------|--------|-----|-----|--------|-----|\n",
    ]
    for r in ensemble_results:
        md_lines.append(
            f"| {r['strategy']} | {r['f1_macro']:.4f} | "
            f"[{r['f1_macro_ci_low']:.4f},{r['f1_macro_ci_high']:.4f}] | "
            f"{r['auc']:.4f} | {r['fpr']:.4f} | "
            f"[{r['fpr_ci_low']:.4f},{r['fpr_ci_high']:.4f}] | {r['fnr']:.4f} |\n"
        )

    md_lines.append(
        f"\n## Key Findings\n\n"
        f"Best overall F1: `{best_strat['strategy']}` (F1={best_strat['f1_macro']:.4f}). "
    )
    if best_strat["f1_macro"] > ind_f1:
        md_lines.append(f"Improvement over best individual (F1={ind_f1:.4f}).\n\n")
    else:
        md_lines.append(f"No improvement over best individual (F1={ind_f1:.4f}) — ensemble doesn't help on F1 here.\n\n")

    md_lines.append(
        f"Best fairness (lowest FPR+FNR): `{best_fairness['strategy']}` "
        f"(FPR={best_fairness['fpr']:.4f}, FNR={best_fairness['fnr']:.4f}).\n\n"
        f"## Universal Errors\n\n"
        f"{all_fp_mask.sum()} universal false positives (all 4 models wrong on label=0):\n"
    )
    for t in sample_fp_texts[:3]:
        md_lines.append(f"- *\"{t}...\"*\n")

    md_lines.append(f"\n{all_fn_mask.sum()} universal false negatives (all 4 models miss label=1):\n")
    for t in sample_fn_texts[:3]:
        md_lines.append(f"- *\"{t}...\"*\n")

    md_lines.append(
        "\nUniversal errors reveal shared biases: when all four models agree on a wrong answer, "
        "the failure is structural rather than model-specific. Universal FPs that look benign to a human "
        "are evidence that identity-term sensitivity is consistent across architectures.\n"
    )

    (out_dir / "ensemble_findings.md").write_text("".join(md_lines), encoding="utf-8")
    print("Saved ensemble_findings.md")


if __name__ == "__main__":
    main()
