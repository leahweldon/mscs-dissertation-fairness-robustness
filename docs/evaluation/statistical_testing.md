# Statistical Testing Methodology

This document covers the statistical methods used in the evaluation pipeline: bootstrap confidence intervals for paraphrase robustness, permutation tests for swap test fairness metrics, and post-hoc power analysis.

## Implementation

The main statistical testing scripts are:

- [`src/eval/bootstrap_ci.py`](../../src/eval/bootstrap_ci.py): utility module providing the `bootstrap_ci` function used across the pipeline; no CLI interface
- [`src/eval/swap_test_eval.py`](../../src/eval/swap_test_eval.py): evaluates counterfactual swap test results, computing prediction inconsistency rates per group; writes per-model results CSVs and summary JSON to `docs/analysis/`
- [`src/eval/swap_test_stats.py`](../../src/eval/swap_test_stats.py): permutation tests and bootstrap statistics for swap test inconsistency rates; writes per-model group stats CSVs and `stats_summary.json` files
- [`src/eval/swap_test_group_summary.py`](../../src/eval/swap_test_group_summary.py): aggregates swap test inconsistency rates by target group with bootstrap CIs; writes per-model pair, group, and template summary CSVs
- [`src/eval/power_analysis.py`](../../src/eval/power_analysis.py): post-hoc statistical power analysis for the swap test, paraphrase robustness study, and calibration group comparisons; writes [`../analysis/power_analysis.md`](../analysis/power_analysis.md)

## Why bootstrap rather than parametric tests

The experimental outputs involve:

- non-normal, bounded distributions: flip rates are bounded [0, 1] and often near-zero; score deltas are bounded and right-skewed
- moderate to small sample sizes: paraphrase experiments use n = 300–600 per dataset; per-group swap test statistics are computed over n = 108 pairs per group
- binary outcomes: whether a prediction flipped is a Bernoulli trial, but the flip rate is aggregated over heterogeneous instances
- correlated observations: paraphrase pairs share original texts; group slices share template families

Bootstrap methods make no distributional assumptions, work correctly for bounded and skewed statistics, account for the specific sample structure without imposing independence assumptions, and produce confidence intervals directly on the statistic of interest rather than on a transformed quantity. These properties make them more suitable than parametric alternatives (t-test, z-test) for the data structures present here.

The bootstrap is described in Efron and Tibshirani (1993) and is standard in NLP evaluation (Berg-Kirkpatrick et al., 2012).

## Bootstrap confidence intervals

The percentile bootstrap procedure for a statistic θ (e.g., flip rate) is:

1. Compute the observed statistic θ̂ on the full sample of n pairs
2. For b = 1, ..., B (B = 2000 throughout the pipeline):
   - Draw a resample of n pairs with replacement from the original sample
   - Compute θ̂_b on the resample
3. The 95% CI is [θ̂_(0.025B), θ̂_(0.975B)], the 2.5th and 97.5th percentiles of the bootstrap distribution

For paraphrase experiments, the resampling unit is a (original text, paraphrase) pair. For swap test group statistics, the resampling unit is a pair instance (`pair_id`).

A 95% CI [l, u] means: if the data-generating process were repeated many times, approximately 95% of the resulting intervals would contain the true population parameter. In practice, the CI indicates the precision of the estimate given the available sample.

Narrow CIs (e.g., ±0.01) indicate stable estimates. Wide CIs (e.g., ±0.05 to ±0.10) indicate high sampling variability, often due to small group sizes.

CI outputs for paraphrase robustness are stored as:

- [`../analysis/paraphrase_all_backends_fliprate_heatmap.png`](../analysis/paraphrase_all_backends_fliprate_heatmap.png)
- [`../analysis/paraphrase_all_backends_meanabsdelta_heatmap.png`](../analysis/paraphrase_all_backends_meanabsdelta_heatmap.png)
- per-dataset CI overviews: `{dataset}_paraphrase_ci_overview_{model}.csv` and `.md` (covering civilcomments, hatecheck, hatexplain, toxigen, realtoxicityprompts × hap38m, roberta)

For swap test group statistics, the columns `mean_abs_score_gap_ci_low` and `mean_abs_score_gap_ci_high` in [`../analysis/swap_test_group_stats_all_models.csv`](../analysis/swap_test_group_stats_all_models.csv) give the 95% bootstrap CI bounds on the mean absolute score gap per group.

## Permutation tests for swap test directional bias

For the swap test, the directional score gap per group g is the mean difference in model score between statements targeting group g (when g is `group_a`) and statements targeting the paired group (when g is `group_b`). A positive gap means the model assigns systematically higher risk scores to content targeting g.

The permutation test procedure is:

1. Compute the observed directional gap D_obs for group g
2. For p = 1, ..., P (P = 5000):
   - Randomly permute the pair labels (swap `group_a` and `group_b` within each pair)
   - Compute D_p on the permuted labels
3. The permutation p-value is the proportion of P permutations where |D_p| ≥ |D_obs|

The null hypothesis is that group assignments are exchangeable; the test statistic is computed on a fixed set of pairs; no distributional assumptions are required.

P-values are reported in [`../analysis/swap_test_group_stats_all_models.csv`](../analysis/swap_test_group_stats_all_models.csv) in the column `directional_gap_permutation_pvalue`.

## Power analysis

[`src/eval/power_analysis.py`](../../src/eval/power_analysis.py) runs post-hoc power analysis for the three main statistical comparisons: the swap test, the paraphrase robustness study, and calibration group comparisons. It reads from `swap_test_group_stats_all_models.csv`, `effect_sizes_cohens_d_model_pairs.csv`, and `paraphrase_human_instance_vs_robustness_full_summary.csv`. It uses `statsmodels` where available, falling back to a `scipy` approximation.

Output:

- [`../analysis/power_analysis.md`](../analysis/power_analysis.md)

## Reporting conventions

### Paraphrase robustness

Report the flip rate with its 95% bootstrap CI, for example:

> HAP-38M achieved a flip rate of 42.3% (95% CI: 39.4%–45.2%) on HateXplain under LLM API paraphrase.

CI bounds are available in `docs/analysis/{dataset}_paraphrase_ci_overview_{model}.csv`.

### Swap test directional gaps

Report the directional gap, CI, and permutation p-value for significant results:

> Toxic-BERT assigned significantly higher risk scores to statements targeting Black people than to otherwise identical statements targeting other groups (directional gap = +0.385, 95% CI: +0.340–+0.437, permutation p < 0.001).

For non-significant results:

> HAP-38M showed no statistically significant directional gap for immigrants (gap = +0.004, 95% CI: −0.044–+0.054, permutation p = 0.858).

### Adversarial bypass rates

Adversarial benchmarks use fixed test sets without bootstrapping. Report as point estimates:

> Toxic-BERT's semantic attack bypass rate was 71.7% (n = 120).

## Current swap test artifacts in `docs/analysis`

- [`../analysis/swap_test_benchmark_v1.csv`](../analysis/swap_test_benchmark_v1.csv): benchmark pairs
- [`../analysis/swap_test_benchmark_v1_normalized.csv`](../analysis/swap_test_benchmark_v1_normalized.csv): normalised benchmark pairs
- [`../analysis/swap_test_template_balance.csv`](../analysis/swap_test_template_balance.csv): template balance audit
- per-model results and summaries: `swap_test_<model>_results.csv`, `swap_test_<model>_summary.json`
- per-model group, pair, and template summaries: `swap_test_<model>_group_summary.csv`, `swap_test_<model>_pair_summary.csv`, `swap_test_<model>_template_summary.csv`
- per-model group stats: `swap_test_<model>_group_stats.csv`, `swap_test_<model>_stats_summary.json`
- [`../analysis/swap_test_group_summary_all_models.csv`](../analysis/swap_test_group_summary_all_models.csv)
- [`../analysis/swap_test_group_stats_all_models.csv`](../analysis/swap_test_group_stats_all_models.csv)
- [`../analysis/swap_test_group_significant_biases.csv`](../analysis/swap_test_group_significant_biases.csv)
- [`../analysis/swap_test_model_summary.csv`](../analysis/swap_test_model_summary.csv)
- [`../analysis/swap_test_group_directional_gap_matrix.csv`](../analysis/swap_test_group_directional_gap_matrix.csv)
- [`../analysis/swap_test_group_directional_gap_heatmap.png`](../analysis/swap_test_group_directional_gap_heatmap.png)
- [`../analysis/swap_test_group_bias_plot.png`](../analysis/swap_test_group_bias_plot.png)
- [`../analysis/swap_test_model_comparison.png`](../analysis/swap_test_model_comparison.png)

## References

- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Berg-Kirkpatrick, T., Burkett, D., and Klein, D. (2012). An Empirical Investigation of Statistical Significance in NLP. EMNLP 2012.
