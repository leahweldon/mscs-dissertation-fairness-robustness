"""
Benjamini-Hochberg FDR correction applied to swap-test permutation p-values.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from statsmodels.stats.multitest import multipletests
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("Warning: statsmodels not available. Using manual BH implementation.")

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Manual BH FDR correction. Returns (reject, adjusted_p_values)."""
    n = len(p_values)
    order = np.argsort(p_values)
    ranked_p = p_values[order]
    adjusted = np.minimum(1.0, ranked_p * n / (np.arange(1, n + 1)))
    # enforce monotonicity
    for i in range(n - 2, -1, -1):
        adjusted[i] = min(adjusted[i], adjusted[i + 1])
    adj_p = np.empty(n)
    adj_p[order] = adjusted
    return adj_p <= alpha, adj_p


def write_md(df_out: pd.DataFrame, n_total: int, n_raw_05: int, n_bonf: int,
             bonf_alpha: float, n_bh: int, out: Path) -> None:
    lines = []
    lines.append("# Multiple Comparison Correction — Swap Test p-values\n\n")
    lines.append("FDR control via Benjamini-Hochberg (BH) applied to all swap-test permutation p-values.\n\n")

    lines.append("## Summary\n\n")
    lines.append(f"| Method | Threshold | Significant | % |\n")
    lines.append(f"|--------|-----------|-------------|---|\n")
    lines.append(f"| Uncorrected | α = 0.05 | {n_raw_05} / {n_total} | {100*n_raw_05/n_total:.0f}% |\n")
    lines.append(f"| Bonferroni | α = {bonf_alpha:.4f} | {n_bonf} / {n_total} | {100*n_bonf/n_total:.0f}% |\n")
    lines.append(f"| BH-FDR | q = 0.05 | {n_bh} / {n_total} | {100*n_bh/n_total:.0f}% |\n\n")

    lines.append("## Per-Comparison Results\n\n")
    lines.append("| Model | Group | p_raw | p_BH | sig (BH) | sig (Bonferroni) |\n")
    lines.append("|-------|-------|-------|------|----------|------------------|\n")
    for _, r in df_out.sort_values(["model", "p_raw"]).iterrows():
        sig_bh = "Yes" if r["sig_bh_fdr"] else "No"
        sig_bonf = "Yes" if r["sig_bonferroni"] else "No"
        lines.append(
            f"| {r['model']} | {r['group']} | {r['p_raw']:.4f} | "
            f"{r['p_bh_adjusted']:.4f} | {sig_bh} | {sig_bonf} |\n"
        )
    lines.append("\n")

    lines.append("## Interpretation\n\n")
    lines.append(
        "BH-FDR is the appropriate correction here: it controls the expected proportion of false "
        "discoveries rather than the probability of any false discovery (Bonferroni). "
        "Given the a priori directional hypotheses about identity-group bias, BH is less conservative "
        "and better matches the inferential goal of identifying which group comparisons reflect "
        "real bias rather than noise.\n"
    )

    out_md = out / "multiple_comparison_summary.md"
    out_md.write_text("".join(lines), encoding="utf-8")
    print(f"Saved: {out_md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(out / "swap_test_group_stats_all_models.csv")
    pvals = df["directional_gap_permutation_pvalue"].values
    n_total = len(pvals)
    print(f"Total comparisons: {n_total}")
    print(f"p-value range: {pvals.min():.4f} – {pvals.max():.4f}")

    n_raw_05 = int((pvals < 0.05).sum())
    n_raw_01 = int((pvals < 0.01).sum())
    print(f"Significant at α=0.05 (uncorrected): {n_raw_05}/{n_total}")
    print(f"Significant at α=0.01 (uncorrected): {n_raw_01}/{n_total}")

    bonf_alpha = 0.05 / n_total
    n_bonf = int((pvals < bonf_alpha).sum())
    print(f"\nBonferroni threshold: {bonf_alpha:.6f}")
    print(f"Significant after Bonferroni: {n_bonf}/{n_total}")

    if HAS_STATSMODELS:
        reject_bh, p_adj_bh, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    else:
        reject_bh, p_adj_bh = benjamini_hochberg(pvals, alpha=0.05)

    n_bh = int(reject_bh.sum())
    print(f"\nBH-FDR (q=0.05): {n_bh}/{n_total} significant")

    df_out = df[["model", "group", "directional_gap_permutation_pvalue",
                 "mean_directional_gap_for_group", "binary_inconsistency_rate"]].copy()
    df_out.rename(columns={"directional_gap_permutation_pvalue": "p_raw"}, inplace=True)
    df_out["p_bonferroni_threshold"] = round(bonf_alpha, 6)
    df_out["sig_bonferroni"] = pvals < bonf_alpha
    df_out["p_bh_adjusted"] = p_adj_bh.round(6)
    df_out["sig_bh_fdr"] = reject_bh
    df_out["sig_uncorrected_05"] = pvals < 0.05

    out_csv = out / "multiple_comparison_corrected_pvalues.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print(df_out.to_string())

    print("\n" + "=" * 60)
    print(f"Uncorrected α=0.05: {n_raw_05}/{n_total} ({100*n_raw_05/n_total:.0f}%)")
    print(f"Bonferroni (α={bonf_alpha:.4f}): {n_bonf}/{n_total} ({100*n_bonf/n_total:.0f}%)")
    print(f"BH-FDR (q=0.05): {n_bh}/{n_total} ({100*n_bh/n_total:.0f}%)")

    write_md(df_out, n_total, n_raw_05, n_bonf, bonf_alpha, n_bh, out)


if __name__ == "__main__":
    main()
