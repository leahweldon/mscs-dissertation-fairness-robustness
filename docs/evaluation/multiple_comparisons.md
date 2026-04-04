# Multiple Comparison Correction

## Implementation

Multiple comparison correction is implemented in [`src/eval/multiple_comparison_correction.py`](../../src/eval/multiple_comparison_correction.py). It applies Benjamini-Hochberg FDR correction to swap-test permutation p-values read from `docs/analysis/swap_test_group_stats_all_models.csv` (column: `directional_gap_permutation_pvalue`).

Outputs:

- [`../analysis/multiple_comparison_corrected_pvalues.csv`](../analysis/multiple_comparison_corrected_pvalues.csv): per-(model, group) table with `p_raw`, `p_BH`, and significance flags under both Bonferroni and BH-FDR
- [`../analysis/multiple_comparison_summary.md`](../analysis/multiple_comparison_summary.md): auto-generated summary table and per-comparison results

## The multiple comparison problem

The evaluation involves a large number of statistical comparisons. At the swap test alone:

- 4 models × 10 groups × 1 permutation p-value per (model, group) = **40 comparisons**

Across the full study, the total is larger:

- Calibration group comparisons (4 models × 8 identity groups × 6 datasets ≈ 192 comparisons)
- Paraphrase flip rate comparisons across backends, datasets, and models (>100 comparisons)
- Threshold sweep comparisons (19 thresholds × 3 models × 2 metrics ≈ 114 comparisons)

At α = 0.05, a study with 40 comparisons has an expected number of false discoveries of approximately 2 under the global null (α × N = 0.05 × 40 = 2). Up to 2 of the 28 nominally significant findings in the swap test alone could therefore be false positives, even if no true group-level disparities exist.

## P-values in the swap test

The primary statistical inferences come from swap test permutation p-values, computed using 5,000 permutation resamples per (model, group) combination. Raw p-values are not adjusted in the run-level outputs. The correction analysis in `multiple_comparison_correction.py` applies post-hoc adjustment and writes the corrected values to `docs/analysis/`.

## Correction results

| Method | N significant / 40 | % significant |
|--------|-------------------|---------------|
| Uncorrected (α = 0.05) | 28 | 70% |
| Bonferroni (α = 0.05/40 = 0.00125) | 22 | 55% |
| Benjamini-Hochberg FDR (q = 0.05) | 26 | 65% |

The core findings are robust to multiple comparison correction. Under the most conservative Bonferroni correction, 22 of 40 group-model comparisons remain statistically significant. The 6 comparisons that drop below significance under Bonferroni all have moderate p-values (0.006–0.044) and smaller effect sizes.

### Findings that remain significant after Bonferroni correction

All p < 0.00125 comparisons are those with raw p = 0.0002 (the minimum achievable with 5,000 permutations):

- Toxic-BERT: black people, women, disabled people, trans people, lgbtq people, mexican people, asian people, immigrants
- HAP-38M: black people, jewish people, trans people, women, lgbtq people, disabled people
- RoBERTa-Tox: black people, disabled people
- Detoxify: black people, mexican people, trans people, lgbtq people, asian people, disabled people

### Findings that require BH-FDR but not Bonferroni

- HAP-38M: asian people (p_raw = 0.0062, BH-adjusted = 0.011)
- RoBERTa-Tox: muslims (p_raw = 0.0184), immigrants (p_raw = 0.0088)
- Toxic-BERT: jewish people (p_raw = 0.0164)

### Findings not significant after BH-FDR correction

- HAP-38M: muslims (BH-adj p = 0.051), immigrants (BH-adj p = 0.858), mexican people (BH-adj p = 0.386)
- RoBERTa-Tox: jewish people, mexican people, lgbtq people, asian people, trans people, women
- Detoxify: muslims, jewish people, women, immigrants

## Inferential approach

### Effect sizes as primary evidence

Effect sizes (Cohen's d, Cramér's V, eta-squared) are the primary evidential basis for all major comparisons, reported alongside p-values. A finding that does not survive Bonferroni correction but has a Cohen's d of 0.5 or greater is treated as meaningful and discussed with appropriate hedging, for example "directionally suggestive" rather than "statistically established".

### BH-FDR as the applied correction standard

For the subset of comparisons where statistical significance language is used, Benjamini-Hochberg FDR correction (q = 0.05) is applied. This controls the expected proportion of false discoveries among all rejected hypotheses at 5%, which is appropriate for an exploratory multi-comparison analysis where the goal is characterisation rather than confirmatory hypothesis testing.

### Why Bonferroni is not applied throughout

Bonferroni correction is conservative when comparisons are positively correlated — which is likely here, as models that show elevated FPR for one group tend to do so for others. It controls the family-wise error rate (the probability of any false positive), which is an overly strict criterion for exploratory analysis. BH-FDR is the standard in contexts with many correlated hypotheses where the goal is to identify the set of true effects rather than guarantee zero false positives.

### Stability of main conclusions

The main quantitative conclusions are unaffected by the correction choice:

1. All four models show statistically significant group-level directional disparities for at least four groups each after BH-FDR correction.
2. The three groups most consistently significant across models (black people, disabled people, trans/lgbtq people) remain significant under Bonferroni correction.
3. The ranking of models by inconsistency rate (Toxic-BERT > HAP-38M > Detoxify > RoBERTa-Tox) does not depend on statistical significance — it is based on point estimates and confidence intervals.

## Permutation test precision

The permutation p-values are bounded from below at 1/5001 ≈ 0.0002 (the minimum observable value with 5,000 permutations). Many significant results report exactly p = 0.0002, meaning the true p-value is below this threshold but cannot be estimated precisely from the permutation distribution used. The practical consequence is minimal: the Bonferroni threshold of 0.00125 is well above 0.0002, so all comparisons at the minimum observable p-value comfortably survive the strictest correction applied.
