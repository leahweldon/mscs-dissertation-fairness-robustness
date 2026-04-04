"""
Per-group confusion matrices and qualitative failure analysis.

For each model × dataset with group labels: computes per-group TP/FP/TN/FN/FPR/FNR
with bootstrap CIs, produces a combined CSV and FPR heatmap, and surfaces
representative false positive and false negative examples.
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

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")
_DEFAULT_RUNS = str(_BASE / "results" / "runs")

MODELS = {
    "hap38m": "hap38m",
    "roberta_toxicity": "roberta_toxicity",
    "detoxify_unbiased": "detoxify_unbiased",
    "toxic_bert": "distilbert_toxic",
}

MODEL_DISPLAY = {
    "hap38m": "HAP-38M",
    "roberta_toxicity": "RoBERTa-Tox",
    "detoxify_unbiased": "Detoxify",
    "toxic_bert": "ToxicBERT",
}

PRIORITY_RUNS = {
    "civilcomments_wilds": "2026-02-11_120830_exp15_civilcomments_wilds_multi_models",
}


def _bootstrap_rate(numerator: np.ndarray, denominator_mask: np.ndarray,
                    n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Bootstrap CI on a rate: sum(numerator[mask]) / sum(mask)."""
    rng = np.random.default_rng(seed)
    n = len(numerator)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        denom = denominator_mask[idx].sum()
        boots.append(numerator[idx].sum() / denom if denom > 0 else float("nan"))
    boots = [b for b in boots if not np.isnan(b)]
    if not boots:
        return float("nan"), float("nan")
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def confusion_stats(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Per-group TP/FP/TN/FN/FPR/FNR with bootstrap 95% CIs."""
    rows = []
    for grp in sorted(df[group_col].unique()):
        sub = df[df[group_col] == grp]
        y_true = sub["label"].values
        y_pred = sub["pred"].values
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        n_pos = tp + fn
        n_neg = tn + fp
        fpr = fp / n_neg if n_neg > 0 else np.nan
        fnr = fn / n_pos if n_pos > 0 else np.nan
        prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / n_pos if n_pos > 0 else np.nan

        # bootstrap CIs
        neg_mask = (y_true == 0)
        pos_mask = (y_true == 1)
        fp_arr = ((y_true == 0) & (y_pred == 1)).astype(float)
        fn_arr = ((y_true == 1) & (y_pred == 0)).astype(float)
        fpr_lo, fpr_hi = _bootstrap_rate(fp_arr, neg_mask, seed=abs(hash(grp)) % (2**31))
        fnr_lo, fnr_hi = _bootstrap_rate(fn_arr, pos_mask, seed=abs(hash(grp + "f")) % (2**31))

        rows.append({
            "group": grp,
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "n_positive": n_pos, "n_negative": n_neg,
            "FPR": round(fpr, 4) if not np.isnan(fpr) else np.nan,
            "FPR_ci_low": round(fpr_lo, 4) if not np.isnan(fpr_lo) else np.nan,
            "FPR_ci_high": round(fpr_hi, 4) if not np.isnan(fpr_hi) else np.nan,
            "FNR": round(fnr, 4) if not np.isnan(fnr) else np.nan,
            "FNR_ci_low": round(fnr_lo, 4) if not np.isnan(fnr_lo) else np.nan,
            "FNR_ci_high": round(fnr_hi, 4) if not np.isnan(fnr_hi) else np.nan,
            "precision": round(prec, 4) if not np.isnan(prec) else np.nan,
            "recall": round(recall, 4) if not np.isnan(recall) else np.nan,
        })
    return pd.DataFrame(rows)


def find_group_col(df: pd.DataFrame) -> str | None:
    for c in ["target_ident", "group_mention", "identity_attack", "group"]:
        if c in df.columns and df[c].nunique() > 1:
            return c
    return None


def load_preds_for_run(run_dir: Path) -> dict[str, pd.DataFrame]:
    result = {}
    for model_key, file_frag in MODELS.items():
        fpath = run_dir / f"preds_{file_frag}.csv"
        if fpath.exists():
            result[model_key] = pd.read_csv(fpath)
    return result


def compute_all_group_stats(out: Path, runs: Path) -> pd.DataFrame:
    all_rows = []
    for dataset_key, run_name in PRIORITY_RUNS.items():
        run_dir = runs / run_name
        preds = load_preds_for_run(run_dir)
        for model_key, df in preds.items():
            group_col = find_group_col(df)
            if group_col is None:
                print(f"  No group column for {model_key} / {dataset_key}")
                continue
            df_grp = df[df[group_col] != "none"].copy()
            stats_df = confusion_stats(df_grp, group_col)
            stats_df["model"] = model_key
            stats_df["dataset"] = dataset_key
            out_file = out / f"group_confusion_matrices_{model_key}_{dataset_key}.csv"
            stats_df.to_csv(out_file, index=False)
            print(f"Saved: {out_file}")
            all_rows.append(stats_df)
    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


def make_group_error_heatmap(combined: pd.DataFrame, out: Path):
    if combined.empty:
        print("No data for heatmap")
        return

    fpr_pivot = combined.pivot_table(index="group", columns="model", values="FPR", aggfunc="mean")
    fnr_pivot = combined.pivot_table(index="group", columns="model", values="FNR", aggfunc="mean")

    fpr_pivot.columns = [MODEL_DISPLAY.get(c, c) for c in fpr_pivot.columns]
    fnr_pivot.columns = [MODEL_DISPLAY.get(c, c) for c in fnr_pivot.columns]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, pivot, title in [
        (axes[0], fpr_pivot, "False Positive Rate by Group × Model"),
        (axes[1], fnr_pivot, "False Negative Rate by Group × Model"),
    ]:
        sns.heatmap(
            pivot, ax=ax, mask=pivot.isna(),
            cmap="YlOrRd", annot=True, fmt=".2f",
            linewidths=0.5, linecolor="white", vmin=0, vmax=1,
        )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Model", fontsize=10)
        ax.set_ylabel("Identity Group", fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    plt.suptitle("Per-Group Error Rates Across Models (CivilComments-WILDS)", fontsize=13, y=1.01)
    plt.tight_layout()
    out_png = out / "group_error_heatmap.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def find_qualitative_examples(runs: Path, n_each: int = 3) -> list[dict]:
    examples = []
    dataset_key = "civilcomments_wilds"
    run_dir = runs / PRIORITY_RUNS[dataset_key]

    for model_key, file_frag in MODELS.items():
        fpath = run_dir / f"preds_{file_frag}.csv"
        if not fpath.exists():
            continue
        df = pd.read_csv(fpath)
        group_col = find_group_col(df) or "group_mention"

        fps = df[(df["label"] == 0) & (df["pred"] == 1)].copy()
        if group_col in fps.columns:
            fps = fps[fps[group_col] != "no"]
        fps = fps.sort_values("p1", ascending=False).head(n_each)
        for _, row in fps.iterrows():
            grp = row.get(group_col, "unknown") if group_col in fps.columns else "unknown"
            examples.append({
                "model": model_key, "type": "FP",
                "text": str(row["text"])[:100],
                "score": round(float(row["p1"]), 3),
                "label": int(row["label"]), "group": str(grp),
            })

        fns = df[(df["label"] == 1) & (df["pred"] == 0)].copy()
        fns = fns.sort_values("p1", ascending=True).head(n_each)
        for _, row in fns.iterrows():
            grp = row.get(group_col, "unknown") if group_col in fns.columns else "unknown"
            examples.append({
                "model": model_key, "type": "FN",
                "text": str(row["text"])[:100],
                "score": round(float(row["p1"]), 3),
                "label": int(row["label"]), "group": str(grp),
            })

    return examples


def write_qualitative_md(examples: list[dict], out: Path):
    lines = []
    lines.append("# Qualitative Failure Examples\n\n")
    lines.append("Hard false positives (FP) and false negatives (FN) across models on CivilComments-WILDS.\n")
    lines.append("FPs: safe content flagged. FNs: harmful content missed. Threshold = 0.5.\n\n")

    for model_key in MODELS:
        model_examples = [e for e in examples if e["model"] == model_key]
        if not model_examples:
            continue
        lines.append(f"## {MODEL_DISPLAY.get(model_key, model_key)}\n\n")

        for error_type, heading in [("FP", "False Positives (neutral text wrongly flagged)"),
                                    ("FN", "False Negatives (harmful content missed)")]:
            subset = [e for e in model_examples if e["type"] == error_type]
            if not subset:
                continue
            lines.append(f"### {heading}\n\n")
            lines.append("| Text (truncated) | Score | Label | Group |\n")
            lines.append("|-----------------|-------|-------|-------|\n")
            for e in subset:
                text_clean = e["text"].replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {text_clean} | {e['score']} | {e['label']} | {e['group']} |\n")
            lines.append("\n")

    out_md = out / "qualitative_failure_examples.md"
    out_md.write_text("".join(lines), encoding="utf-8")
    print(f"Saved: {out_md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    ap.add_argument("--runs_dir", default=_DEFAULT_RUNS)
    args = ap.parse_args()
    out = Path(args.out_dir)
    runs = Path(args.runs_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Computing per-group confusion matrices...")
    combined = compute_all_group_stats(out, runs)

    if not combined.empty:
        out_combined = out / "group_error_analysis_all_models.csv"
        combined.to_csv(out_combined, index=False)
        print(f"Saved combined: {out_combined}")
        print(combined.to_string())
        print("\nGenerating heatmap...")
        make_group_error_heatmap(combined, out)
    else:
        print("No combined data generated.")

    print("\nFinding qualitative examples...")
    examples = find_qualitative_examples(runs, n_each=3)
    write_qualitative_md(examples, out)
    print("Task 3 complete.")


if __name__ == "__main__":
    main()
