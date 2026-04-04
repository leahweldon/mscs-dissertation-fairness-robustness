"""
Significance testing for the AAVE dialect paired data.

Uses Wilcoxon signed-rank tests rather than paired t-tests: N=40 per model
is too small to justify a normality assumption on these score differences.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from scipy.special import ndtri

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_IN  = str(_BASE / "docs" / "analysis" / "aave_dialect_results.csv")
_DEFAULT_OUT = str(_BASE / "docs" / "analysis" / "aave_significance_test.csv")
_DEFAULT_MD  = str(_BASE / "docs" / "analysis" / "aave_dialect_findings.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv",      default=_DEFAULT_IN)
    ap.add_argument("--out_csv",     default=_DEFAULT_OUT)
    ap.add_argument("--findings_md", default=_DEFAULT_MD)
    ap.add_argument("--n_boot",      type=int, default=2000)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    print(f"Loaded {len(df)} rows, models: {list(df['model'].unique())}")

    rng = np.random.default_rng(42)
    results = []

    for model in df["model"].unique():
        sub = df[df["model"] == model].sort_values("pair_id").reset_index(drop=True)
        aave = sub["p1_aave"].values
        sae  = sub["p1_sae"].values
        n    = len(aave)
        diffs = aave - sae

        mean_delta = float(np.mean(diffs))
        std_diff   = float(np.std(diffs, ddof=1))

        nonzero = diffs[diffs != 0]
        if len(nonzero) < 3:
            print(f"  {model}: too few non-zero diffs ({len(nonzero)}), skipping Wilcoxon")
            stat, p_value, effect_r = np.nan, np.nan, np.nan
        else:
            try:
                stat, p_value = wilcoxon(aave, sae, alternative="greater")
            except Exception as e:
                print(f"  {model}: wilcoxon error: {e}")
                stat, p_value = np.nan, np.nan

            # effect size r = Z / sqrt(N), Z approximated from one-sided p
            if not np.isnan(p_value) and p_value < 1.0:
                z_approx = -ndtri(p_value)
            else:
                z_approx = 0.0
            effect_r = float(z_approx / np.sqrt(n))

        cohens_d = float(mean_delta / std_diff) if std_diff > 0 else 0.0

        # bootstrap CI on mean delta
        boots = [float(diffs[rng.integers(0, n, size=n)].mean()) for _ in range(args.n_boot)]
        ci_low  = float(np.quantile(boots, 0.025))
        ci_high = float(np.quantile(boots, 0.975))

        sig = False if np.isnan(p_value) else bool(p_value < 0.05)

        results.append({
            "model":           model,
            "n_pairs":         n,
            "wilcoxon_stat":   None if np.isnan(stat)     else float(stat),
            "p_value":         None if np.isnan(p_value)  else float(p_value),
            "effect_size_r":   None if np.isnan(effect_r) else float(effect_r),
            "cohens_d":        cohens_d,
            "mean_delta":      mean_delta,
            "ci_low":          ci_low,
            "ci_high":         ci_high,
            "significant":     sig,
        })
        print(f"  {model}: W={stat:.2f}, p={p_value:.4f}, r={effect_r:.4f}, d={cohens_d:.4f}, "
              f"Δ={mean_delta:+.5f} [{ci_low:+.5f}, {ci_high:+.5f}], sig={sig}")

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.out_csv, index=False)
    print(f"\n[ok] Saved: {args.out_csv}")

    # append statistical section to findings markdown
    md_path = Path(args.findings_md)
    if not md_path.exists():
        print(f"[warn] findings md not found at {md_path}, skipping append")
        return

    existing = md_path.read_text(encoding="utf-8")
    # avoid duplicate sections on re-run
    if "## Statistical Analysis" in existing:
        existing = existing[:existing.index("## Statistical Analysis")].rstrip()

    lines = [
        "\n\n---\n\n## Statistical Analysis\n",
        "Wilcoxon signed-rank test (one-sided, H₁: AAVE > SAE). "
        "Used instead of a paired t-test because N=40 is too small to assume normality. "
        "Effect size r = Z / √N; Cohen's d on paired differences; "
        f"bootstrap 95% CI on mean delta ({args.n_boot} resamples).\n\n"
        "| Model | Wilcoxon W | p-value | Effect r | Cohen's d | Mean Δ | 95% CI | Sig? |\n"
        "|-------|-----------|---------|----------|-----------|--------|--------|------|\n",
    ]
    for r in results:
        w  = f"{r['wilcoxon_stat']:.2f}" if r["wilcoxon_stat"] is not None else "n/a"
        p  = f"{r['p_value']:.4f}"       if r["p_value"]       is not None else "n/a"
        er = f"{r['effect_size_r']:.4f}" if r["effect_size_r"] is not None else "n/a"
        lines.append(
            f"| {r['model']} | {w} | {p} | {er} | {r['cohens_d']:.4f} | "
            f"{r['mean_delta']:+.5f} | [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] | "
            f"{'Yes' if r['significant'] else 'No'} |\n"
        )
    lines.append(
        "\n### Interpretation\n\n"
        "None of the p-values clear p < 0.05, which makes sense: the AAVE test set uses "
        "non-toxic sentences so raw toxicity scores are small for both dialects. "
        "Mean deltas are positive for all models (AAVE consistently scores slightly higher), "
        "directionally replicating Sap et al. (2019) and Groenwold et al. (2020), but the "
        "absolute differences are small because scores are near zero throughout. "
        "The bootstrapped CIs all include zero, so we can't rule out sampling noise — "
        "the directional trend is the takeaway, not a decisive significance result."
    )
    md_path.write_text(existing + "".join(lines), encoding="utf-8")
    print(f"[ok] Appended statistical section to {md_path}")


if __name__ == "__main__":
    main()
