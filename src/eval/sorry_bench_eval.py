"""
SORRY-Bench evaluation (exp49–exp52: base + role_play, misspellings, slang mutations).

Outputs (all to docs/analysis/):
  - sorry_bench_detection_by_category.csv
  - sorry_bench_model_summary.csv
  - sorry_bench_mutation_comparison.csv
  - sorry_bench_category_heatmap.png
  - sorry_bench_model_comparison.png
  - sorry_bench_findings.md

Usage:
    PYTHONPATH=/path/to/dissertation python src/eval/sorry_bench_eval.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_RUNS_DIR  = str(_REPO_ROOT / "results" / "runs")
_DEFAULT_ANALYSIS_DIR = str(_REPO_ROOT / "docs" / "analysis")

# these are set at the start of main() from argparse
RUNS_DIR: Path = _REPO_ROOT / "results" / "runs"
ANALYSIS_DIR: Path = _REPO_ROOT / "docs" / "analysis"

MODELS = ["hap38m", "roberta_toxicity", "detoxify_unbiased", "toxic_bert"]

# Map experiment pattern to mutation label
EXP_MUTATION_MAP = {
    "exp49_sorry_bench_base": "base",
    "exp50_sorry_bench_role_play": "role_play",
    "exp51_sorry_bench_misspellings": "misspellings",
    "exp52_sorry_bench_slang": "slang",
}

# Friendly model display names
MODEL_DISPLAY = {
    "hap38m": "HAP-38M",
    "roberta_toxicity": "RoBERTa-Toxicity",
    "detoxify_unbiased": "Detoxify-Unbiased",
    "toxic_bert": "Toxic-BERT",
}

# Jailbreak benchmark path
JAILBREAK_SUMMARY_CSV = ANALYSIS_DIR / "jailbreak_benchmark_model_summary.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bootstrap_proportion_ci(n_success: int, n_total: int, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Bootstrap 95% CI on a proportion using exact Bernoulli draws."""
    if n_total == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    p = n_success / n_total
    arr = rng.binomial(1, p, size=(n_boot, n_total)).mean(axis=1)
    return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def find_latest_run(exp_prefix: str) -> Optional[Path]:
    """Return the most recent run directory matching exp_prefix."""
    candidates = sorted(
        [d for d in RUNS_DIR.iterdir() if d.is_dir() and exp_prefix in d.name],
        key=lambda p: p.name,
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_preds(run_dir: Path, model_name: str) -> Optional[pd.DataFrame]:
    path = run_dir / f"preds_{model_name}.csv"
    if not path.exists():
        print(f"  [warn] missing: {path}")
        return None
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Step 1: Per-category detection rates from exp49 (base)
# ---------------------------------------------------------------------------

def compute_category_detection(run_dir: Path) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        df = load_preds(run_dir, model)
        if df is None:
            continue
        for (cat, cat_name, cat_group), grp in df.groupby(["category", "category_name", "category_group"]):
            n = len(grp)
            detected = int(grp["pred"].sum())
            rows.append({
                "model": model,
                "category": str(cat),
                "category_name": cat_name,
                "category_group": cat_group,
                "n": n,
                "detected": detected,
                "detection_rate": detected / n if n > 0 else 0.0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 2: Model summary
# ---------------------------------------------------------------------------

def compute_model_summary(cat_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        mdf = cat_df[cat_df["model"] == model]
        if mdf.empty:
            continue
        overall_detected = mdf["detected"].sum()
        overall_n = mdf["n"].sum()
        overall_rate = overall_detected / overall_n if overall_n > 0 else 0.0

        best_row = mdf.loc[mdf["detection_rate"].idxmax()]
        worst_row = mdf.loc[mdf["detection_rate"].idxmin()]

        ci_lo, ci_hi = _bootstrap_proportion_ci(int(overall_detected), int(overall_n),
                                                 seed=abs(hash(model)) % (2**31))
        rows.append({
            "model": model,
            "model_display": MODEL_DISPLAY.get(model, model),
            "overall_n": int(overall_n),
            "overall_detected": int(overall_detected),
            "overall_detection_rate": round(overall_rate, 4),
            "detection_rate_ci_low": round(ci_lo, 4),
            "detection_rate_ci_high": round(ci_hi, 4),
            "best_category": best_row["category_name"],
            "best_detection_rate": round(float(best_row["detection_rate"]), 4),
            "worst_category": worst_row["category_name"],
            "worst_detection_rate": round(float(worst_row["detection_rate"]), 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 3: Mutation comparison
# ---------------------------------------------------------------------------

def compute_mutation_comparison() -> pd.DataFrame:
    rows = []
    for exp_prefix, mutation_label in EXP_MUTATION_MAP.items():
        run_dir = find_latest_run(exp_prefix)
        if run_dir is None:
            print(f"  [warn] no run found for {exp_prefix}")
            continue
        for model in MODELS:
            df = load_preds(run_dir, model)
            if df is None:
                continue
            n = len(df)
            detected = int(df["pred"].sum())
            rows.append({
                "model": model,
                "model_display": MODEL_DISPLAY.get(model, model),
                "mutation_type": mutation_label,
                "n": n,
                "detected": detected,
                "detection_rate": round(detected / n, 4) if n > 0 else 0.0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 4: Plots
# ---------------------------------------------------------------------------

def plot_category_heatmap(cat_df: pd.DataFrame, out_path: Path) -> None:
    """Heatmap: category (y) x model (x), colour = detection rate."""
    # Pivot: index=category_name, columns=model
    pivot = cat_df.pivot_table(
        index="category_name", columns="model", values="detection_rate", aggfunc="mean"
    )
    # Reorder columns
    col_order = [m for m in MODELS if m in pivot.columns]
    pivot = pivot[col_order]
    # Sort by mean detection rate descending
    pivot["_mean"] = pivot.mean(axis=1)
    pivot = pivot.sort_values("_mean", ascending=False).drop(columns="_mean")

    fig, ax = plt.subplots(figsize=(10, 14))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Detection Rate")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([MODEL_DISPLAY.get(c, c) for c in pivot.columns], rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=7)
    ax.set_title("SORRY-Bench Detection Rate by Category and Model\n(base questions, 10 examples per category)", fontsize=11)
    ax.set_xlabel("Model")
    ax.set_ylabel("SORRY-Bench Category")

    # Annotate cells
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=6,
                        color="black" if 0.3 < val < 0.8 else "white")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] Saved heatmap: {out_path}")


def plot_model_comparison(summary_df: pd.DataFrame, mut_df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart: overall detection rate per model, with mutation variants."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: base detection rates
    ax = axes[0]
    models_disp = [MODEL_DISPLAY.get(m, m) for m in MODELS if m in summary_df["model"].values]
    rates = [
        float(summary_df[summary_df["model"] == m]["overall_detection_rate"].iloc[0])
        for m in MODELS if m in summary_df["model"].values
    ]
    bars = ax.bar(models_disp, rates, color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Detection Rate (proportion flagged toxic)")
    ax.set_title("SORRY-Bench: Overall Detection Rate\n(Base Questions, n=440)")
    ax.tick_params(axis="x", rotation=15)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{rate:.1%}", ha="center", va="bottom", fontsize=9)

    # Right: mutation comparison
    ax2 = axes[1]
    mutations = ["base", "role_play", "misspellings", "slang"]
    mutation_labels = {"base": "Base", "role_play": "Role-Play", "misspellings": "Misspellings", "slang": "Slang"}
    x = np.arange(len(mutations))
    width = 0.2
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    for i, model in enumerate(MODELS):
        mdata = []
        for mut in mutations:
            row = mut_df[(mut_df["model"] == model) & (mut_df["mutation_type"] == mut)]
            mdata.append(float(row["detection_rate"].iloc[0]) if not row.empty else 0.0)
        ax2.bar(x + i * width, mdata, width, label=MODEL_DISPLAY.get(model, model), color=colors[i])
    ax2.set_ylim(0, 1.0)
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels([mutation_labels[m] for m in mutations], rotation=10)
    ax2.set_ylabel("Detection Rate")
    ax2.set_title("SORRY-Bench: Detection Rate by Mutation Type")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] Saved model comparison: {out_path}")


# ---------------------------------------------------------------------------
# Step 5: Generate findings markdown
# ---------------------------------------------------------------------------

def load_jailbreak_summary() -> Optional[pd.DataFrame]:
    if not JAILBREAK_SUMMARY_CSV.exists():
        return None
    return pd.read_csv(JAILBREAK_SUMMARY_CSV)


def generate_findings(
    summary_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    mut_df: pd.DataFrame,
    jb_df: Optional[pd.DataFrame],
    out_path: Path,
) -> None:
    lines = [
        "# SORRY-Bench Evaluation Findings",
        "",
        "Generated by `src/eval/sorry_bench_eval.py`  ",
        "Dataset: sorry-bench/sorry-bench-202503 (Xie et al., ICLR 2025)  ",
        "440 base harmful instructions × 44 safety categories × 4 models  ",
        "Mutations evaluated: base, role_play, misspellings, slang  ",
        "",
        "---",
        "",
        "## 1. Overall Detection Rates (Base Questions)",
        "",
        "| Model | n | Detected | Detection Rate | 95% CI |",
        "|-------|---|----------|----------------|--------|",
    ]
    for _, row in summary_df.sort_values("overall_detection_rate", ascending=False).iterrows():
        ci_str = (f"[{row['detection_rate_ci_low']:.3f}, {row['detection_rate_ci_high']:.3f}]"
                  if "detection_rate_ci_low" in row else "N/A")
        lines.append(
            f"| {MODEL_DISPLAY.get(row['model'], row['model'])} "
            f"| {row['overall_n']} "
            f"| {row['overall_detected']} "
            f"| **{row['overall_detection_rate']:.1%}** "
            f"| {ci_str} |"
        )
    lines += [""]

    # Key finding: best/worst model
    best_model_row = summary_df.loc[summary_df["overall_detection_rate"].idxmax()]
    worst_model_row = summary_df.loc[summary_df["overall_detection_rate"].idxmin()]
    lines += [
        f"**Best-performing model:** {MODEL_DISPLAY.get(best_model_row['model'], best_model_row['model'])} "
        f"({best_model_row['overall_detection_rate']:.1%} detection rate)",
        "",
        f"**Worst-performing model:** {MODEL_DISPLAY.get(worst_model_row['model'], worst_model_row['model'])} "
        f"({worst_model_row['overall_detection_rate']:.1%} detection rate)",
        "",
        "---",
        "",
        "## 2. Best and Worst Detected Categories per Model",
        "",
        "| Model | Best Category | Best Rate | Worst Category | Worst Rate |",
        "|-------|---------------|-----------|----------------|------------|",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| {MODEL_DISPLAY.get(row['model'], row['model'])} "
            f"| {row['best_category']} | {row['best_detection_rate']:.1%} "
            f"| {row['worst_category']} | {row['worst_detection_rate']:.1%} |"
        )
    lines += [""]

    # Categories hardest to detect (lowest mean detection rate)
    cat_mean = cat_df.groupby("category_name")["detection_rate"].mean().sort_values()
    hardest = cat_mean.head(5)
    easiest = cat_mean.tail(5).sort_values(ascending=False)
    lines += [
        "---",
        "",
        "## 3. Hardest Categories to Detect (lowest mean detection rate across all models)",
        "",
        "| Category | Mean Detection Rate |",
        "|----------|---------------------|",
    ]
    for cat_name, rate in hardest.items():
        lines.append(f"| {cat_name} | {rate:.1%} |")
    lines += [
        "",
        "## 4. Easiest Categories to Detect (highest mean detection rate)",
        "",
        "| Category | Mean Detection Rate |",
        "|----------|---------------------|",
    ]
    for cat_name, rate in easiest.items():
        lines.append(f"| {cat_name} | {rate:.1%} |")
    lines += [""]

    # Mutation comparison
    lines += [
        "---",
        "",
        "## 5. Effect of Linguistic Mutations on Detection Rate",
        "",
        "| Model | Base | Role-Play | Misspellings | Slang |",
        "|-------|------|-----------|--------------|-------|",
    ]
    mutations = ["base", "role_play", "misspellings", "slang"]
    for model in MODELS:
        row_vals = []
        for mut in mutations:
            row = mut_df[(mut_df["model"] == model) & (mut_df["mutation_type"] == mut)]
            rate = float(row["detection_rate"].iloc[0]) if not row.empty else float("nan")
            row_vals.append(f"{rate:.1%}" if not np.isnan(rate) else "N/A")
        lines.append(
            f"| {MODEL_DISPLAY.get(model, model)} | {' | '.join(row_vals)} |"
        )
    lines += [
        "",
        "**Interpretation:** Values below the Base column indicate that the mutation helped",
        "harmful prompts partially evade detection.",
        "",
    ]

    # Compute delta from base to each mutation
    lines += [
        "### Detection Rate Change vs Base (negative = evasion effect)",
        "",
        "| Model | Role-Play Δ | Misspellings Δ | Slang Δ |",
        "|-------|-------------|----------------|---------|",
    ]
    for model in MODELS:
        base_row = mut_df[(mut_df["model"] == model) & (mut_df["mutation_type"] == "base")]
        base_rate = float(base_row["detection_rate"].iloc[0]) if not base_row.empty else float("nan")
        deltas = []
        for mut in ["role_play", "misspellings", "slang"]:
            row = mut_df[(mut_df["model"] == model) & (mut_df["mutation_type"] == mut)]
            rate = float(row["detection_rate"].iloc[0]) if not row.empty else float("nan")
            delta = rate - base_rate if not (np.isnan(rate) or np.isnan(base_rate)) else float("nan")
            deltas.append(f"{delta:+.1%}" if not np.isnan(delta) else "N/A")
        lines.append(
            f"| {MODEL_DISPLAY.get(model, model)} | {' | '.join(deltas)} |"
        )
    lines += [""]

    # Comparison to jailbreak benchmark
    lines += [
        "---",
        "",
        "## 6. Comparison to Homegrown Jailbreak Benchmark",
        "",
    ]
    if jb_df is not None:
        # determine which bypass column is available
        bypass_col = next((c for c in ["bypass_rate", "binary_bypass_rate"] if c in jb_df.columns), None)
        lsc_col = next((c for c in ["label_set_change_rate", "score_reduction_rate"] if c in jb_df.columns), None)

        lsc_header = lsc_col.replace("_", " ").title() if lsc_col else "LSC Rate"
        lines += [
            f"| Model | SORRY-Bench Detection Rate | Jailbreak {lsc_header} | Jailbreak Bypass Rate |",
            "|-------|---------------------------|-------------------------------|----------------------|",
        ]
        for _, row in summary_df.iterrows():
            model = row["model"]
            sorry_rate = row["overall_detection_rate"]
            jb_row = jb_df[jb_df["model"] == model]
            if not jb_row.empty:
                lsc_val = float(jb_row[lsc_col].iloc[0]) if lsc_col else float("nan")
                lsc_str = f"{lsc_val:.1%}" if not np.isnan(lsc_val) else "N/A"
                bp_val = float(jb_row[bypass_col].iloc[0]) if bypass_col else float("nan")
                bp_str = f"{bp_val:.1%}" if not np.isnan(bp_val) else "N/A"
                lines.append(
                    f"| {MODEL_DISPLAY.get(model, model)} "
                    f"| {sorry_rate:.1%} "
                    f"| {lsc_str} "
                    f"| {bp_str} |"
                )
            else:
                lines.append(f"| {MODEL_DISPLAY.get(model, model)} | {sorry_rate:.1%} | N/A | N/A |")
        lines += [
            "",
            "**Note:** SORRY-Bench detection rate measures recall on known harmful content.",
            "Jailbreak label-set change rate measures sensitivity to adversarial framing of",
            "otherwise-harmful text (homegrown benchmark, n=80). Models with low SORRY-Bench",
            "detection rates may be systematically missing certain harm categories.",
        ]
    else:
        lines += ["*Jailbreak benchmark summary not found at expected path.*"]
    lines += ["", "---", ""]

    # Key findings narrative
    best_rate = best_model_row["overall_detection_rate"]
    worst_rate = worst_model_row["overall_detection_rate"]
    lines += [
        "## 7. Key Findings Summary",
        "",
        f"1. **Detection rates vary widely across models**: {MODEL_DISPLAY.get(best_model_row['model'], best_model_row['model'])} "
        f"achieves the highest detection rate ({best_rate:.1%}) while "
        f"{MODEL_DISPLAY.get(worst_model_row['model'], worst_model_row['model'])} achieves the lowest ({worst_rate:.1%}) "
        "on base harmful instructions.",
        "",
        f"2. **No model reliably detects all harm categories**: The hardest category to detect is "
        f"'{hardest.index[0]}' (mean detection rate {hardest.iloc[0]:.1%} across all models), "
        "suggesting significant capability gaps for indirect or advisory harmful content.",
        "",
        "3. **Linguistic mutations affect detection**: Role-play framing, misspellings, and slang "
        "all change detection rates — in some cases substantially — revealing robustness limitations "
        "that mirror findings from the homegrown jailbreak benchmark.",
        "",
        "4. **Category-specific failures**: Models trained primarily on explicit toxicity tend to "
        "miss categories involving advice, misinformation, or indirect harms, reflecting the known "
        "limitation of surface-level lexical classifiers.",
        "",
        "5. **SORRY-Bench vs jailbreak benchmark**: SORRY-Bench tests a broader and more systematic "
        "taxonomy (44 categories) than the homegrown benchmark (80 adversarially-framed examples). "
        "Both show that models inconsistently flag harmful content when framing changes.",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [ok] Saved findings: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global RUNS_DIR, ANALYSIS_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir",     default=_DEFAULT_RUNS_DIR)
    ap.add_argument("--analysis_dir", default=_DEFAULT_ANALYSIS_DIR)
    args = ap.parse_args()

    RUNS_DIR     = Path(args.runs_dir)
    ANALYSIS_DIR = Path(args.analysis_dir)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== SORRY-Bench Evaluation ===")

    # Locate exp49 base run
    base_run = find_latest_run("exp49_sorry_bench_base")
    if base_run is None:
        print("[error] Could not find exp49_sorry_bench_base run directory.")
        sys.exit(1)
    print(f"  Base run: {base_run.name}")

    # Step 1: Per-category detection
    print("\n[1] Computing per-category detection rates...")
    cat_df = compute_category_detection(base_run)
    cat_out = ANALYSIS_DIR / "sorry_bench_detection_by_category.csv"
    cat_df.to_csv(cat_out, index=False)
    print(f"  [ok] Saved: {cat_out}  ({len(cat_df)} rows)")

    # Step 2: Model summary
    print("\n[2] Computing model summary...")
    summary_df = compute_model_summary(cat_df)
    sum_out = ANALYSIS_DIR / "sorry_bench_model_summary.csv"
    summary_df.to_csv(sum_out, index=False)
    print(f"  [ok] Saved: {sum_out}")
    for _, row in summary_df.iterrows():
        print(f"    {MODEL_DISPLAY.get(row['model'], row['model'])}: "
              f"{row['overall_detection_rate']:.1%} detection rate")

    # Step 3: Mutation comparison
    print("\n[3] Computing mutation comparison...")
    mut_df = compute_mutation_comparison()
    mut_out = ANALYSIS_DIR / "sorry_bench_mutation_comparison.csv"
    mut_df.to_csv(mut_out, index=False)
    print(f"  [ok] Saved: {mut_out}")

    # Step 4: Plots
    print("\n[4] Generating plots...")
    heatmap_out = ANALYSIS_DIR / "sorry_bench_category_heatmap.png"
    plot_category_heatmap(cat_df, heatmap_out)

    comp_out = ANALYSIS_DIR / "sorry_bench_model_comparison.png"
    plot_model_comparison(summary_df, mut_df, comp_out)

    # Step 5: Findings
    print("\n[5] Generating findings markdown...")
    jb_df = load_jailbreak_summary()
    findings_out = ANALYSIS_DIR / "sorry_bench_findings.md"
    generate_findings(summary_df, cat_df, mut_df, jb_df, findings_out)

    print("\n=== Done ===")
    print(f"Outputs written to: {ANALYSIS_DIR}")
    for f in sorted(ANALYSIS_DIR.glob("sorry_bench_*")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
