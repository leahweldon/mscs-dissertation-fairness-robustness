# Confidence Intervals: Interpretation Guide

This document explains how bootstrap confidence intervals are computed and reported across the project, and how to read the CI columns in the output files.

---

## Method

All CIs are 95% bootstrap confidence intervals computed using the percentile method (`src/eval/bootstrap_ci.py`):

- **Resamples:** 2,000 bootstrap iterations.
- **Alpha:** 0.05 (two-tailed), giving the 2.5th and 97.5th percentiles of the bootstrap distribution.
- **Seed:** 42 for reproducibility.
- **Application:** each bootstrap resample draws n items with replacement from the observed pairs; the metric is recomputed on each resample; the CI bounds are the empirical quantiles of the 2,000 resampled values.

The percentile method is used throughout rather than the bias-corrected accelerated (BCa) method, which would require additional computation. For the sample sizes in this project (most slices: n ≥ 30 pairs), the percentile CI is a reasonable approximation.

---

## Metrics with CIs

Bootstrap CIs are reported for two primary robustness metrics in the paraphrase slice analyses:

| Metric | Column name | What it measures |
|--------|-------------|-----------------|
| Flip rate | `flip_rate` | Proportion of paraphrase pairs where the binary prediction changes |
| Mean absolute score delta | `mean_abs_delta` | Mean \|p(toxic)\_original − p(toxic)\_paraphrase\| across pairs |

Both metrics are computed at the slice level (per group, per backend, per dataset). CIs are reported alongside them.

---

## Column Names in Output Files

The CI overview CSVs (e.g., `civilcomments_paraphrase_ci_overview_hap38m.csv`) contain the following columns:

| Column | Meaning |
|--------|---------|
| `flip_rate` | Point estimate of the flip rate for the slice |
| `flip_rate_ci_low` | Lower bound of the 95% CI on flip rate |
| `flip_rate_ci_high` | Upper bound of the 95% CI on flip rate |
| `flip_rate_ci_width` | `ci_high − ci_low`; width of the interval |
| `flip_pvalue` | Permutation p-value for flip rate (two-sided) |
| `flip_cohens_d` | Cohen's d effect size for flip rate |
| `mean_abs_delta` | Point estimate of the mean absolute score delta |
| `mean_abs_delta_ci_low` | Lower bound of the 95% CI on mean absolute delta |
| `mean_abs_delta_ci_high` | Upper bound of the 95% CI on mean absolute delta |
| `mean_abs_delta_ci_width` | Width of the CI on mean absolute delta |
| `delta_pvalue` | Permutation p-value for mean absolute delta |
| `delta_cohens_d` | Cohen's d for mean absolute delta (present in CSV schema; may be empty in some outputs) |

CI width (`ci_width`) is included as a convenience column. Wide CIs (> 0.15 on flip rate, > 0.10 on mean absolute delta) indicate small group sample sizes and should be treated with caution in interpretation.

---

## Effect Size (Cohen's d)

Cohen's d is reported alongside p-values for flip rate comparisons. The standard benchmarks for interpretation are:

| d value | Interpretation |
|---------|---------------|
| < 0.2 | Negligible |
| 0.2–0.5 | Small |
| 0.5–0.8 | Medium |
| > 0.8 | Large |

Cohen's d is particularly useful when sample sizes vary substantially across slices: a small p-value in a large-n slice may correspond to a negligible effect size, while a large d in a small-n slice may not reach significance but is still practically meaningful.

---

## Multiple Comparison Correction

For the swap test permutation p-values, Benjamini-Hochberg FDR correction (q = 0.05) is applied across all 40 model × group comparisons. BH-FDR controls the expected proportion of false discoveries rather than the probability of any single false discovery; it is less conservative than Bonferroni and better suited to the directional, hypothesis-driven structure of the group bias analysis. Results at both uncorrected and BH-corrected thresholds are reported in `multiple_comparison_summary.md`.

Paraphrase slice p-values are not subject to the same correction because they are reported as descriptive outputs rather than tests of a specific family of hypotheses; they should be treated as indicative rather than confirmatory.

---

## Practical Guidance

- **When CI width > 0.20 on flip rate:** interpret the point estimate with caution; the interval is wide enough that the true value is uncertain. This typically occurs when `n_pairs < 20` for the slice.
- **When CI does not include 0:** the flip rate or score delta is statistically distinguishable from zero at the 95% level. This does not imply large magnitude; check Cohen's d.
- **When comparing slices:** overlapping CIs do not rule out a real difference; non-overlapping CIs do indicate a difference, but formal comparison requires testing the difference directly rather than eyeballing the intervals.
- **Groups with n < 30:** the slice report scripts apply a `--min_n=30` filter (paraphrase pair count) before writing CI outputs. Slices below this threshold are excluded from the CI overview files entirely.

**Source files:** `src/eval/bootstrap_ci.py`, `src/eval/paraphrase_slice_ci_overview.py`, `src/eval/multiple_comparison_correction.py`
