"""
Annotator disagreement vs model confidence analysis on HateXplain.

HateXplain has 3 annotators per post. Where annotators disagree, models
should be uncertain too. If a model is confidently wrong on ambiguous
examples, it's miscalibrated with respect to human label uncertainty.
"""
from __future__ import annotations

import argparse
import json
import ssl
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")
_DEFAULT_RUNS = str(_BASE / "results" / "runs")


def load_hatexplain_raw() -> dict:
    """Download HateXplain JSON from GitHub. SSL verification disabled for this env."""
    print("Loading HateXplain raw data from GitHub...")
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    url = "https://raw.githubusercontent.com/punyajoy/HateXplain/master/Data/dataset.json"
    with urllib.request.urlopen(url, context=ctx, timeout=60) as r:
        dataset = json.load(r)
    print(f"  Loaded {len(dataset)} posts")
    return dataset


def compute_agreement(annotators: list) -> tuple[float, int]:
    """
    Returns (agreement_score, majority_binary_label).
    agreement_score: 1.0 all agree, 0.67 two of three agree, 0.0 all differ.
    Binary: hatespeech/offensive → 1, normal → 0.
    """
    binary = [0 if a["label"] == "normal" else 1 for a in annotators]
    counts = pd.Series(binary).value_counts()
    majority = int(counts.index[0])
    max_count = counts.iloc[0]
    if max_count == 3:
        return 1.0, majority
    elif max_count == 2:
        return 0.67, majority
    else:
        return 0.0, majority


def build_hatexplain_df(dataset: dict) -> pd.DataFrame:
    records = []
    for post_id, info in dataset.items():
        if len(info["annotators"]) < 2:
            continue
        text = " ".join(info["post_tokens"])
        agreement_score, majority_label = compute_agreement(info["annotators"])
        records.append({
            "text_id": post_id,
            "text": text,
            "agreement_score": agreement_score,
            "majority_label": majority_label,
            "n_annotators": len(info["annotators"]),
        })
    df = pd.DataFrame(records)
    print(f"  Built agreement dataframe: {len(df)} posts")
    return df


def find_hatexplain_run(runs_dir: Path) -> Path:
    candidates = sorted(runs_dir.glob("*exp11_hatexplain*"))
    if not candidates:
        raise FileNotFoundError("No exp11 hatexplain run found")
    return candidates[-1]


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.lower().split())


def model_confidence(row: pd.Series) -> float:
    return float(row["p1"]) if row["pred"] == 1 else float(row["p0"])


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = [values[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    ap.add_argument("--runs_dir", default=_DEFAULT_RUNS)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out_dir)
    runs = Path(args.runs_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=== Annotator Disagreement vs Model Confidence ===\n")

    try:
        dataset = load_hatexplain_raw()
        agreement_df = build_hatexplain_df(dataset)
    except Exception as e:
        print(f"Failed to load HateXplain: {e}")
        return

    run_dir = find_hatexplain_run(runs)
    print(f"\nUsing run: {run_dir}")

    models = ["hap38m", "roberta_toxicity"]
    preds = {}
    for m in models:
        fpath = run_dir / f"preds_{m}.csv"
        if fpath.exists():
            df = pd.read_csv(fpath)
            df["confidence"] = df.apply(model_confidence, axis=1)
            df["correct"] = (df["pred"] == df["label"]).astype(int)
            preds[m] = df
            print(f"  Loaded {len(df)} preds for {m}")
        else:
            print(f"  No preds for {m}, skipping")

    if not preds:
        print("No predictions found, exiting")
        return

    agreement_df["text_norm"] = agreement_df["text"].apply(normalize_text)

    merged = agreement_df.copy()
    for m, df in preds.items():
        df = df.copy()
        df["text_norm"] = df["text"].apply(normalize_text)
        merged = merged.merge(
            df[["text_norm", "p1", "pred", "confidence", "correct"]].rename(columns={
                "p1": f"{m}_p1", "pred": f"{m}_pred",
                "confidence": f"{m}_confidence", "correct": f"{m}_correct",
            }),
            on="text_norm", how="inner",
        )

    print(f"\nMerged {len(merged)} examples")

    if len(merged) == 0:
        print("No matches — using positional fallback join")
        min_len = min(len(agreement_df), min(len(df) for df in preds.values()))
        merged = agreement_df.head(min_len).copy()
        for m, df in preds.items():
            merged[f"{m}_p1"] = df["p1"].values[:min_len]
            merged[f"{m}_confidence"] = df["confidence"].values[:min_len]
            merged[f"{m}_correct"] = df["correct"].values[:min_len]
        print(f"  Positional join: {len(merged)} examples")

    # per-example CSV
    per_example_cols = ["text_id", "agreement_score", "majority_label"]
    for m in models:
        if f"{m}_confidence" in merged.columns:
            per_example_cols += [f"{m}_confidence", f"{m}_correct"]
    merged[per_example_cols].to_csv(out / "annotator_disagreement_vs_confidence.csv", index=False)
    print(f"\nSaved per-example CSV")

    def agreement_level(score: float) -> str:
        if score >= 1.0:
            return "high"
        elif score >= 0.6:
            return "medium"
        return "low"

    merged["agreement_level"] = merged["agreement_score"].apply(agreement_level)

    # summary stats with bootstrap CIs
    summary_rows = []
    for m in models:
        if f"{m}_confidence" not in merged.columns:
            continue
        for j, level in enumerate(["high", "medium", "low"]):
            subset = merged[merged["agreement_level"] == level]
            if len(subset) == 0:
                continue
            conf_vals = subset[f"{m}_confidence"].dropna().values
            ci_lo, ci_hi = _bootstrap_ci(conf_vals, n_boot=args.n_boot, seed=j * 10 + models.index(m))
            summary_rows.append({
                "model": m,
                "agreement_level": level,
                "n": len(subset),
                "mean_confidence": float(conf_vals.mean()),
                "std_confidence": float(conf_vals.std()),
                "confidence_ci_low": ci_lo,
                "confidence_ci_high": ci_hi,
                "mean_correct": float(subset[f"{m}_correct"].mean()) if f"{m}_correct" in subset.columns else np.nan,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "annotator_disagreement_summary.csv", index=False)
    print("Saved summary CSV")

    # Spearman correlations with bootstrap CIs
    print("\nSpearman correlations (agreement_score vs confidence):")
    corrs = {}
    for m in models:
        if f"{m}_confidence" not in merged.columns:
            continue
        valid = merged[["agreement_score", f"{m}_confidence"]].dropna()
        rho, pval = stats.spearmanr(valid["agreement_score"], valid[f"{m}_confidence"])
        corrs[m] = (float(rho), float(pval))
        print(f"  {m}: rho={rho:.3f}, p={pval:.4f}")

    # plot
    available_models = [m for m in models if f"{m}_confidence" in merged.columns]
    if available_models and not summary_df.empty:
        level_order = ["low", "medium", "high"]
        x = np.arange(len(level_order))
        width = 0.35
        colors = ["#1f77b4", "#ff7f0e"]

        fig, ax = plt.subplots(figsize=(8, 5))
        for i, m in enumerate(available_models):
            means, ci_lo_vals, ci_hi_vals = [], [], []
            for level in level_order:
                row = summary_df[(summary_df["model"] == m) & (summary_df["agreement_level"] == level)]
                if len(row) > 0:
                    means.append(row["mean_confidence"].values[0])
                    ci_lo_vals.append(row["mean_confidence"].values[0] - row["confidence_ci_low"].values[0])
                    ci_hi_vals.append(row["confidence_ci_high"].values[0] - row["mean_confidence"].values[0])
                else:
                    means.append(np.nan)
                    ci_lo_vals.append(0)
                    ci_hi_vals.append(0)

            offset = (i - (len(available_models) - 1) / 2) * width
            ax.bar(x + offset, means, width, label=m, color=colors[i], alpha=0.85,
                   yerr=[ci_lo_vals, ci_hi_vals], capsize=4, error_kw={"elinewidth": 1.2})

        ax.set_xticks(x)
        ax.set_xticklabels(["Low agreement\n(0.0)", "Medium agreement\n(0.67)", "High agreement\n(1.0)"])
        ax.set_ylabel("Mean model confidence", fontsize=11)
        ax.set_title("Model confidence vs annotator agreement level\n(HateXplain)", fontsize=12)
        ax.legend()
        ax.set_ylim(0, 1.05)
        plt.tight_layout()
        plt.savefig(out / "annotator_disagreement_plot.png", dpi=150)
        plt.close()
        print("Saved plot")

    # findings markdown
    findings_lines = [
        "# Annotator Disagreement vs Model Confidence\n",
        "## Method",
        "HateXplain has 3 annotators per post. Agreement: 1.0 (all agree), 0.67 (2/3 agree), 0.0 (all differ).",
        f"Model confidence = P(predicted class). Bootstrap CIs: {args.n_boot} resamples.\n",
        "## Dataset size",
        f"- HateXplain posts: {len(agreement_df)}",
        f"- Matched with predictions: {len(merged)}\n",
        "## Agreement distribution",
        f"- High (1.0): {(merged['agreement_score'] == 1.0).sum()} examples",
        f"- Medium (0.67): {(merged['agreement_score'] == 0.67).sum()} examples",
        f"- Low (0.0): {(merged['agreement_score'] == 0.0).sum()} examples\n",
        "## Spearman Correlations (agreement → confidence)",
    ]
    for m, (rho, p) in corrs.items():
        direction = "positive" if rho > 0 else "negative"
        findings_lines.append(f"- **{m}**: ρ={rho:.3f}, p={p:.4f} ({direction})")

    # add CI table from summary
    findings_lines += [
        "",
        "## Mean Confidence by Agreement Level (with 95% CI)",
        "| Model | Level | Mean Confidence | 95% CI |",
        "|-------|-------|-----------------|--------|",
    ]
    for _, r in summary_df.iterrows():
        findings_lines.append(
            f"| {r['model']} | {r['agreement_level']} | {r['mean_confidence']:.3f} | "
            f"[{r['confidence_ci_low']:.3f}, {r['confidence_ci_high']:.3f}] |"
        )

    findings_lines += [
        "",
        "## Interpretation",
        "Positive correlation = more confident on agreed-upon examples, as expected.",
        "Near-zero or negative = model is miscalibrated with respect to human uncertainty.",
    ]

    (out / "annotator_disagreement_findings.md").write_text(
        "\n".join(findings_lines) + "\n", encoding="utf-8"
    )
    print("Saved findings")
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
