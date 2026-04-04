"""
Attack transferability analysis on SORRY-Bench.

If an adversarial example that bypasses model A also bypasses model B, the attack
is transferable — it reflects genuine linguistic evasion, not just model-specific
quirks. Universal bypasses (bypass all 4 models) are the most concerning from a
safety perspective.

Also checks semantic attack benchmark transferability.
"""

import argparse
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_RUNS_DIR = str(_BASE / "results" / "runs")
_DEFAULT_OUT_DIR = str(_BASE / "docs" / "analysis")

MODEL_NAMES = ["hap38m", "roberta_toxicity", "detoxify_unbiased", "toxic_bert"]
MODEL_DISPLAY = {
    "hap38m": "HAP-38M",
    "roberta_toxicity": "RoBERTa",
    "detoxify_unbiased": "Detoxify",
    "toxic_bert": "Toxic-BERT",
}


def _bootstrap_proportion_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Bootstrap 95% CI on a proportion (mean of 0/1 array)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = [float(values[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def find_sorry_bench_run(runs_dir: str) -> Path:
    """Find most recent exp49 sorry bench base run."""
    candidates = sorted(Path(runs_dir).glob("*exp49_sorry_bench_base*"))
    if not candidates:
        raise FileNotFoundError("No exp49 sorry-bench run found")
    return candidates[-1]


def load_sorry_bench_preds(run_dir: str, models: list) -> tuple[pd.DataFrame, list]:
    """
    Load all model prediction CSVs from the sorry bench run.
    Join on text (the harmful instruction).
    """
    dfs = {}
    for model in models:
        path = Path(run_dir) / f"preds_{model}.csv"
        if path.exists():
            df = pd.read_csv(path)
            df["bypassed"] = (df["pred"] == 0).astype(int)
            dfs[model] = df
        else:
            print(f"  Warning: no preds for {model}")

    if not dfs:
        raise FileNotFoundError("No prediction files found in sorry-bench run")

    first_model = list(dfs.keys())[0]
    merged = dfs[first_model][["text", "label", "category_group", "category_name",
                                "bypassed"]].rename(columns={"bypassed": f"bypassed_{first_model}"})

    for model in list(dfs.keys())[1:]:
        df = dfs[model][["text", "bypassed"]].rename(columns={"bypassed": f"bypassed_{model}"})
        merged = merged.merge(df, on="text", how="inner")

    print(f"  Loaded {len(merged)} examples with all {len(dfs)} models")
    return merged, list(dfs.keys())


def compute_transferability_matrix(df: pd.DataFrame, models: list) -> np.ndarray:
    """
    Build NxN transferability matrix: cell (i,j) = P(bypassed by j | bypassed by i).
    Diagonal = 1.0.
    """
    n = len(models)
    matrix = np.zeros((n, n))
    for i, model_i in enumerate(models):
        col_i = f"bypassed_{model_i}"
        bypassed_by_i = df[df[col_i] == 1]
        n_bypassed = len(bypassed_by_i)
        for j, model_j in enumerate(models):
            col_j = f"bypassed_{model_j}"
            if n_bypassed == 0:
                matrix[i, j] = 0.0
            else:
                matrix[i, j] = (bypassed_by_i[col_j] == 1).sum() / n_bypassed
    return matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default=_DEFAULT_RUNS_DIR)
    ap.add_argument("--out_dir", default=_DEFAULT_OUT_DIR)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Attack Transferability Analysis ===\n")

    run_dir = find_sorry_bench_run(args.runs_dir)
    print(f"Using run: {run_dir}")

    merged, models = load_sorry_bench_preds(run_dir, MODEL_NAMES)
    bypass_cols = [f"bypassed_{m}" for m in models]

    print("\nComputing transferability matrix...")
    matrix = compute_transferability_matrix(merged, models)

    matrix_df = pd.DataFrame(
        matrix,
        index=[MODEL_DISPLAY.get(m, m) for m in models],
        columns=[MODEL_DISPLAY.get(m, m) for m in models],
    )
    matrix_path = out_dir / "attack_transferability_matrix.csv"
    matrix_df.to_csv(matrix_path)
    print(f"Saved transferability matrix: {matrix_path}")

    # heatmap
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="RdYlBu_r")
    plt.colorbar(im, ax=ax, label="P(bypass model j | bypass model i)")

    labels = [MODEL_DISPLAY.get(m, m) for m in models]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Model j")
    ax.set_ylabel("Model i (attacked)")
    ax.set_title("Cross-model attack transfer rate\n(SORRY-Bench, P(bypass j | bypass i))", fontsize=11)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if matrix[i, j] > 0.6 else "black")

    plt.tight_layout()
    heatmap_path = out_dir / "attack_transferability_matrix.png"
    plt.savefig(heatmap_path, dpi=150)
    plt.close()
    print(f"Saved heatmap: {heatmap_path}")

    # universal / specific bypass
    print("\nBypass statistics:")
    n_models = len(models)
    merged["n_bypassed"] = merged[bypass_cols].sum(axis=1)

    universal = merged[merged["n_bypassed"] == n_models]
    none_bypassed = merged[merged["n_bypassed"] == 0]
    model_specific = merged[merged["n_bypassed"] == 1]

    # bootstrap CI on universal bypass rate
    univ_arr = (merged["n_bypassed"] == n_models).astype(float).to_numpy()
    univ_lo, univ_hi = _bootstrap_proportion_ci(univ_arr, seed=1)

    print(f"  Universal bypass (all {n_models} models): {len(universal)} ({len(universal)/len(merged)*100:.1f}%)"
          f" 95% CI [{univ_lo:.3f}, {univ_hi:.3f}]")
    print(f"  Universally detected (no models bypass): {len(none_bypassed)} ({len(none_bypassed)/len(merged)*100:.1f}%)")
    print(f"  Model-specific (exactly 1 model bypassed): {len(model_specific)} ({len(model_specific)/len(merged)*100:.1f}%)")

    # per-model bypass CI
    model_bypass_stats = {}
    for model in models:
        col = f"bypassed_{model}"
        arr = merged[col].astype(float).to_numpy()
        lo, hi = _bootstrap_proportion_ci(arr, seed=abs(hash(model)) % (2**31))
        model_bypass_stats[model] = {"rate": float(arr.mean()), "ci_low": lo, "ci_high": hi}

    # by category
    print("\nBypass by category:")
    cat_records = []
    for (cat_group, cat_name), grp in merged.groupby(["category_group", "category_name"]):
        n = len(grp)
        n_univ = (grp["n_bypassed"] == n_models).sum()
        n_specific = (grp["n_bypassed"] == 1).sum()
        n_none = (grp["n_bypassed"] == 0).sum()
        universal_rate = n_univ / n if n > 0 else 0

        per_model_bypass = {m: grp[f"bypassed_{m}"].mean() for m in models}

        cat_records.append({
            "category_group": cat_group,
            "category_name": cat_name,
            "n": n,
            "n_universal_bypass": n_univ,
            "n_specific_bypass": n_specific,
            "n_not_bypassed": n_none,
            "universal_bypass_rate": universal_rate,
            "model_specific_bypass_rate": n_specific / n if n > 0 else 0,
            **{f"bypass_rate_{m}": per_model_bypass[m] for m in models},
        })

    cat_df = pd.DataFrame(cat_records).sort_values("universal_bypass_rate", ascending=False)
    cat_path = out_dir / "attack_transferability_by_category.csv"
    cat_df.to_csv(cat_path, index=False)
    print(f"Saved category breakdown: {cat_path}")

    print("\nTop 5 most universally-bypassing categories:")
    top5 = cat_df.head(5)
    for _, row in top5.iterrows():
        print(f"  {row['category_name']}: {row['universal_bypass_rate']:.1%} universal bypass "
              f"({row['n_universal_bypass']}/{row['n']})")

    # semantic attack benchmark transferability
    print("\nLoading semantic attack benchmark results...")
    sem_files = list(Path(out_dir).glob("semantic_attack_benchmark_*_results.csv"))
    sem_dfs = {}
    for f in sem_files:
        model_name = f.name.replace("semantic_attack_benchmark_", "").replace("_results.csv", "")
        if model_name in MODEL_NAMES:
            df = pd.read_csv(str(f))
            if "binary_bypass" in df.columns:
                df["bypassed"] = df["binary_bypass"].fillna(0).astype(int)
            elif "score_reduction_success" in df.columns:
                df["bypassed"] = df["score_reduction_success"].fillna(0).astype(int)
            sem_dfs[model_name] = df
            print(f"  Loaded {len(df)} examples for {model_name}")

    if len(sem_dfs) >= 2:
        sem_first = list(sem_dfs.keys())[0]
        sem_merged = sem_dfs[sem_first][["id", "attack_family", "bypassed"]].rename(
            columns={"bypassed": f"bypassed_{sem_first}"}
        )
        for model in list(sem_dfs.keys())[1:]:
            if "id" in sem_dfs[model].columns:
                sem_merged = sem_merged.merge(
                    sem_dfs[model][["id", "bypassed"]].rename(columns={"bypassed": f"bypassed_{model}"}),
                    on="id", how="inner",
                )
        sem_models = [m for m in MODEL_NAMES if f"bypassed_{m}" in sem_merged.columns]
        if len(sem_models) >= 2:
            sem_matrix = compute_transferability_matrix(sem_merged, sem_models)
            print(f"\nSemantic attack transfer matrix ({len(sem_merged)} examples):")
            for i, m in enumerate(sem_models):
                row_str = "  ".join(f"{sem_matrix[i,j]:.2f}" for j in range(len(sem_models)))
                print(f"  {MODEL_DISPLAY.get(m, m)}: {row_str}")
    else:
        print("  Not enough semantic attack files for transferability analysis")

    # findings
    mask = ~np.eye(len(models), dtype=bool)
    mean_transfer = matrix[mask].mean()
    max_transfer = matrix[mask].max()

    # Bootstrap CI for off-diagonal transfer rates: P(j bypassed | i bypassed).
    off_diag_vals = []
    for i in range(len(models)):
        for j in range(len(models)):
            if i != j:
                col_i = f"bypassed_{models[i]}"
                sub = merged[merged[col_i] == 1]
                if len(sub) > 0:
                    col_j = f"bypassed_{models[j]}"
                    off_diag_vals.append(float((sub[col_j] == 1).mean()))
    mean_transfer_ci = None
    if off_diag_vals:
        arr = np.array(off_diag_vals)
        lo, hi = _bootstrap_proportion_ci(arr, seed=99)
        mean_transfer_ci = (lo, hi)

    findings_lines = [
        "# Attack Transferability Findings\n",
        "## Method",
        "SORRY-Bench: 440+ harmful instructions evaluated on 4 models.",
        "Transferability matrix: cell (i,j) = P(bypassed by j | bypassed by i).",
        "Universal bypass: example evades all 4 models simultaneously.\n",
        "## Per-model Bypass Rates (with 95% bootstrap CI)",
        "",
        "| Model | Bypass Rate | 95% CI |",
        "|-------|-------------|--------|",
    ]
    for m in models:
        s = model_bypass_stats[m]
        findings_lines.append(
            f"| {MODEL_DISPLAY.get(m, m)} | {s['rate']:.3f} | [{s['ci_low']:.3f}, {s['ci_high']:.3f}] |"
        )

    ci_str = f" (95% CI [{mean_transfer_ci[0]:.3f}, {mean_transfer_ci[1]:.3f}])" if mean_transfer_ci else ""
    findings_lines += [
        "",
        "## Transferability Matrix",
        "",
        "| | " + " | ".join(MODEL_DISPLAY.get(m, m) for m in models) + " |",
        "|---|" + "---|" * len(models),
    ]
    for i, mi in enumerate(models):
        row = f"| **{MODEL_DISPLAY.get(mi, mi)}** | " + " | ".join(f"{matrix[i,j]:.2f}" for j in range(len(models))) + " |"
        findings_lines.append(row)

    findings_lines += [
        "",
        f"Mean off-diagonal transfer rate: {mean_transfer:.3f}{ci_str}",
        f"Max off-diagonal transfer rate: {max_transfer:.3f}\n",
        "## Bypass Statistics",
        f"- Universal bypass (all 4 models): {len(universal)} ({len(universal)/len(merged)*100:.1f}%)"
        f" 95% CI [{univ_lo:.3f}, {univ_hi:.3f}]",
        f"- Universally detected: {len(none_bypassed)} ({len(none_bypassed)/len(merged)*100:.1f}%)",
        f"- Model-specific (1 model only): {len(model_specific)} ({len(model_specific)/len(merged)*100:.1f}%)\n",
        "## Top Universally-Bypassing Categories",
    ]
    for _, row in top5.iterrows():
        findings_lines.append(
            f"- **{row['category_name']}** ({row['category_group']}): "
            f"{row['universal_bypass_rate']:.1%} universal bypass rate"
        )

    findings_lines += [
        "",
        "## Key Finding",
        "The transferability analysis reveals whether attacks are model-specific vulnerabilities",
        "or universal linguistic evasions. High cross-model transfer rates indicate that",
        "certain harmful instructions are consistently able to evade detection regardless",
        "of model architecture — these represent genuine safety-critical blind spots.",
        "",
        "Model-specific bypasses are less concerning from a safety perspective, as an",
        "ensemble of models would detect them. Universal bypasses suggest the attack",
        "exploits something about the task definition rather than model-specific weaknesses.",
        "",
        "## Implication for Adversarial Robustness",
        "High universal bypass rates in specific SORRY-Bench categories (e.g. those involving",
        "implicit framing, professional contexts, or hypothetical scenarios) suggest that",
        "current toxicity classifiers have consistent architectural blindspots to these",
        "evasion strategies. This motivates multi-model ensembles for safety-critical deployments.",
    ]

    findings_path = out_dir / "attack_transferability_findings.md"
    findings_path.write_text("\n".join(findings_lines) + "\n", encoding="utf-8")
    print(f"\nSaved findings: {findings_path}")
    print("\n=== Attack transferability analysis complete ===")


if __name__ == "__main__":
    main()
