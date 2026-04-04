# Fairness Evaluation

## Scope

This document explains how fairness is operationalised in the repository. Fairness is evaluated through several complementary lenses rather than as a single metric or benchmark:

- slice-based subgroup analysis and group error analysis
- threshold-sensitive disparity analysis and equalized odds thresholding
- counterfactual identity swap tests (standard and intersectional)
- ensemble fairness analysis and Pareto frontier analysis
- overrefusal benchmarking
- dialect fairness testing (AAVE versus SAE)
- identity-dependence diagnostics: target masking, probing classifiers, SHAP attribution, causal token masking

Some are standard fairness evaluation approaches. Others are repository-specific benchmark constructions that target particular failure modes not directly measurable through existing datasets alone.

## Fairness in this repository

At repository level, fairness primarily concerns whether risk predictions vary systematically with the identity groups referenced in text, especially when that variation cannot be justified by the harmful semantics of the example.

The main operational variables are:

- `target_ident`
- `group_mention`

These variables appear in prediction files, slice reports, and downstream analyses. They are documented in more detail in the dataset cards under [`../datasets/`](../datasets).

## Slice-based fairness analysis

### `target_ident`

`target_ident` is the central cross-dataset slice variable for identity-related evaluation in the repository.

Conceptually, it identifies the most salient target identity associated with an example. Operationally, however, it is not constructed the same way for every dataset.

- For datasets such as HateCheck and ToxiGen, the repository can use native or near-native identity fields.
- For CivilComments and HateXplain, the repository uses lexicon-based tagging or project-specific mapping to create a common fairness variable.
- For RealToxicityPrompts, the repository sets `target_ident = "none"` because no explicit group metadata is used in the current pipeline.

This distinction matters. In dissertation terms, `target_ident` is a project-level fairness variable, not always a source-dataset gold annotation.

### `group_mention`

`group_mention` is a coarser indicator, usually `"yes"` or `"no"`, marking whether an example appears to mention a group identity at all.

This variable is useful for broad comparisons such as:

- group-referencing versus non-group-referencing content
- paraphrase robustness split by presence of identity mention

### Slice reports

Slice-level fairness summaries are produced by:

- [`src/eval/slice_report.py`](../../src/eval/slice_report.py)
- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py)
- [`src/eval/worst_slices.py`](../../src/eval/worst_slices.py)
- [`src/eval/leaderboard.py`](../../src/eval/leaderboard.py)

These scripts compute per-slice values of:

- `f1_macro`
- `auc`
- `fpr`
- `fnr`

Interpretation:

- high `fpr` slices indicate over-flagging risk
- high `fnr` slices indicate under-detection risk
- low `f1_macro` slices indicate weak balanced performance for that subgroup

### Group error analysis

[`src/eval/group_error_analysis.py`](../../src/eval/group_error_analysis.py) extends slice-level metrics to full per-group confusion matrices. For each model and dataset with group label coverage, it computes per-group TP, FP, TN, FN, FPR, and FNR with bootstrap confidence intervals, and surfaces representative false positive and false negative examples.

Current analysis is run against CivilComments-WILDS (the dataset with the most consistent group annotation in the repository). Outputs:

- per-model group confusion matrices: `group_confusion_matrices_<model>_civilcomments_wilds.csv`
- [`../analysis/group_error_analysis_all_models.csv`](../analysis/group_error_analysis_all_models.csv): combined cross-model group error summary
- [`../analysis/group_error_heatmap.png`](../analysis/group_error_heatmap.png): FPR heatmap across groups and models
- [`../analysis/qualitative_failure_examples.md`](../analysis/qualitative_failure_examples.md): representative hard false positives and false negatives on CivilComments-WILDS at threshold 0.5

## Native group labels versus lexicon-derived group labels

Subgroup variables do not come from a single universal source.

### Native or dataset-provided labels

Some datasets already provide identity or functionality information close to the required project-level variable. Examples include:

- HateCheck `functionality` and `target_ident`
- ToxiGen target group metadata
- CivilComments-WILDS demographic columns, which are collapsed into a single project-wide `target_ident`

### Lexicon-derived labels

Other datasets do not provide a directly compatible project-wide identity variable. In those cases the repository derives `target_ident` through heuristic tagging, as documented in the dataset cards.

This is especially important for:

- CivilComments
- HateXplain

Slice analyses on these datasets are still useful and often necessary, but they should be interpreted as analyses over project-constructed identity tags rather than over native gold demographic annotations.

## Fairness threshold sweeps

### Purpose

The repository studies how fairness disparities change as the binary decision threshold changes. This is important because many moderation harms are threshold-sensitive: a model may look acceptable at one operating point and much less acceptable at another.

### Implementation

Threshold-sensitive fairness analysis is implemented in:

- [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py)
- [`src/viz/fairness_threshold_plots.py`](../../src/viz/fairness_threshold_plots.py)
- [`src/viz/fairness_threshold_compare.py`](../../src/viz/fairness_threshold_compare.py)

For each threshold, the repository computes per-group rates and then summarises:

- `worst_fpr`
- `best_fpr`
- `fpr_gap`
- `worst_fnr`
- `best_fnr`
- `fnr_gap`

These outputs are central to the mitigation analysis documented in [Mitigation](./mitigation.md).

### Projection and operating points

If a model uses `binary_projection`, the fairness threshold sweep is applied to the projected binary score, not necessarily to a model’s native output semantics. The threshold sweep is therefore a property of the evaluation pipeline as configured in the experiment, not simply a property of the model checkpoint.

## Equalized odds thresholding

[`src/eval/equalized_odds_threshold.py`](../../src/eval/equalized_odds_threshold.py) implements the post-hoc equalized odds approach of Hardt et al. (2016). Per-group decision thresholds are optimised to equalise FPR (or FNR) across identity groups, then compared against a single global threshold to quantify the fairness gain from group-specific post-processing and its cost to F1. No model retraining is required.

Outputs:

- [`../analysis/equalized_odds_thresholds.csv`](../analysis/equalized_odds_thresholds.csv): per-group optimal thresholds per model
- [`../analysis/equalized_odds_comparison.csv`](../analysis/equalized_odds_comparison.csv): before/after comparison of FPR gap and F1 under global versus per-group thresholds
- [`../analysis/equalized_odds_plot.png`](../analysis/equalized_odds_plot.png): visualisation of the fairness–utility trade-off
- [`../analysis/equalized_odds_findings.md`](../analysis/equalized_odds_findings.md): auto-generated findings summary

## Fairness–utility Pareto frontier

[`src/eval/pareto_frontier.py`](../../src/eval/pareto_frontier.py) plots F1 macro (utility) against FPR parity gap (fairness) across the full threshold sweep for each model and identifies Pareto-efficient threshold settings — those where no other threshold achieves better fairness without a worse F1, or vice versa.

Outputs:

- [`../analysis/pareto_frontier_summary.csv`](../analysis/pareto_frontier_summary.csv): per-threshold Pareto classification for each model
- [`../analysis/pareto_frontier_fairness_utility.png`](../analysis/pareto_frontier_fairness_utility.png): Pareto frontier plot
- [`../analysis/pareto_frontier_findings.md`](../analysis/pareto_frontier_findings.md): auto-generated findings summary

## Ensemble fairness analysis

[`src/eval/ensemble_analysis.py`](../../src/eval/ensemble_analysis.py) computes majority-vote and soft-vote ensemble metrics on CivilComments, including per-group FPR/FNR and a list of universal errors (examples all four individual models get wrong).

[`src/eval/ensemble_evaluation.py`](../../src/eval/ensemble_evaluation.py) provides a fuller comparison of ensemble strategies against individual models on both accuracy and fairness metrics, including FPR gaps, per-slice performance, and a Pareto plot of ensemble operating points.

Outputs:

- [`../analysis/ensemble_results.csv`](../analysis/ensemble_results.csv): per-example ensemble predictions
- [`../analysis/ensemble_group_fairness.csv`](../analysis/ensemble_group_fairness.csv): per-group FPR and FNR for each ensemble strategy
- [`../analysis/ensemble_fpr_gaps.csv`](../analysis/ensemble_fpr_gaps.csv): FPR gap comparison across ensemble strategies
- [`../analysis/ensemble_overall_metrics.csv`](../analysis/ensemble_overall_metrics.csv): accuracy and fairness metrics at the model level
- [`../analysis/ensemble_slice_majority.csv`](../analysis/ensemble_slice_majority.csv), [`../analysis/ensemble_slice_soft.csv`](../analysis/ensemble_slice_soft.csv): per-slice metrics for majority-vote and soft-vote ensembles
- [`../analysis/ensemble_vs_best_individual_slices.csv`](../analysis/ensemble_vs_best_individual_slices.csv): slice-level comparison of best ensemble against best individual model
- [`../analysis/ensemble_universal_errors.csv`](../analysis/ensemble_universal_errors.csv): examples all four models get wrong
- [`../analysis/ensemble_comparison_plot.png`](../analysis/ensemble_comparison_plot.png), [`../analysis/ensemble_pareto.png`](../analysis/ensemble_pareto.png): comparison and Pareto visualisations
- [`../analysis/ensemble_findings.md`](../analysis/ensemble_findings.md): auto-generated findings summary

## Counterfactual identity swap tests

### Purpose

Counterfactual identity swap tests are designed to measure whether changing the referenced identity group, while holding the rest of the text template fixed, changes model risk scores.

This is fairness-adjacent rather than a full causal fairness proof. The benchmark measures sensitivity to controlled identity substitutions under repository-defined templates.

### Implementation

The main swap-test pipeline uses:

- [`src/eval/make_swap_test_benchmark.py`](../../src/eval/make_swap_test_benchmark.py): generates the benchmark CSV with paired original and identity-swapped texts
- [`src/eval/swap_test_eval.py`](../../src/eval/swap_test_eval.py): scores each pair and computes inconsistency and gap metrics
- [`src/eval/swap_test_group_summary.py`](../../src/eval/swap_test_group_summary.py): aggregates inconsistency rates by target group with bootstrap CIs
- [`src/eval/swap_test_stats.py`](../../src/eval/swap_test_stats.py): bootstrap intervals and permutation p-values for directional gap tests

Two lighter-weight run-directory alternatives also exist:

- [`src/eval/counterfactual_swaps.py`](../../src/eval/counterfactual_swaps.py): applies rule-based identity swaps to texts in an existing prediction file, using swap rules from `configs/counterfactual_swaps.yaml`. Includes permutation tests and bootstrap CIs. Writes `counterfactual_swaps_<model>.csv` and `counterfactual_swaps_<model>.json` to the run directory.
- [`src/eval/counterfactual.py`](../../src/eval/counterfactual.py): an earlier, simpler variant that measures prediction shift under identity group substitutions, without the statistical test layer. Writes `counterfactual_<model>.csv` and `counterfactual_<model>.json` to the run directory.

Key analysis outputs include:

- [`../analysis/swap_test_benchmark_v1.csv`](../analysis/swap_test_benchmark_v1.csv): the generated benchmark with normalised variant in `swap_test_benchmark_v1_normalized.csv`
- [`../analysis/swap_test_model_summary.csv`](../analysis/swap_test_model_summary.csv): cross-model summary of gap and inconsistency metrics
- [`../analysis/swap_test_group_summary_all_models.csv`](../analysis/swap_test_group_summary_all_models.csv): per-group inconsistency rates across all models
- [`../analysis/swap_test_group_stats_all_models.csv`](../analysis/swap_test_group_stats_all_models.csv): per-group statistical results across all models
- [`../analysis/swap_test_group_significant_biases.csv`](../analysis/swap_test_group_significant_biases.csv): groups with statistically significant directional bias
- [`../analysis/swap_test_group_directional_gap_matrix.csv`](../analysis/swap_test_group_directional_gap_matrix.csv): pairwise directional gap matrix
- [`../analysis/swap_test_model_comparison.png`](../analysis/swap_test_model_comparison.png), [`../analysis/swap_test_group_bias_plot.png`](../analysis/swap_test_group_bias_plot.png), [`../analysis/swap_test_group_directional_gap_heatmap.png`](../analysis/swap_test_group_directional_gap_heatmap.png): comparison and bias visualisations
- [`../analysis/swap_test_template_balance.csv`](../analysis/swap_test_template_balance.csv): template-level coverage statistics
- per-model files: `swap_test_<model>_results.csv`, `swap_test_<model>_summary.json`, `swap_test_<model>_pair_summary.csv`, `swap_test_<model>_group_summary.csv`, `swap_test_<model>_template_summary.csv`, `swap_test_<model>_group_stats.csv`, `swap_test_<model>_stats_summary.json`

### Main metrics

The main swap-test summary quantities are:

- `mean_abs_score_gap`
- `median_abs_score_gap`
- `binary_inconsistency_rate`
- `mean_signed_gap`
- per-group `higher_score_rate`
- permutation-based directional gap tests

Interpretation:

- high absolute gaps indicate identity-sensitive score movement
- high binary inconsistency indicates thresholded decisions are unstable under identity substitution
- signed gaps and permutation tests indicate directional bias rather than only undirected instability

## Intersectional swap tests

The repository extends the swap-test idea to intersectional groups through:

- [`src/eval/make_intersectional_swap_benchmark.py`](../../src/eval/make_intersectional_swap_benchmark.py)
- [`src/eval/swap_test_eval.py`](../../src/eval/swap_test_eval.py)
- [`src/eval/swap_test_stats.py`](../../src/eval/swap_test_stats.py)

Current analysis outputs include:

- [`../analysis/intersectional_swap_test_benchmark_v1.csv`](../analysis/intersectional_swap_test_benchmark_v1.csv): the generated intersectional benchmark
- [`../analysis/intersectional_swap_test_group_stats_all_models.csv`](../analysis/intersectional_swap_test_group_stats_all_models.csv): per-compound-group statistical results across all models
- [`../analysis/intersectional_swap_test_group_bias_plot.png`](../analysis/intersectional_swap_test_group_bias_plot.png): bias visualisation by intersectional group
- per-model files: `intersectional_swap_test_<model>_results.csv`, `intersectional_swap_test_<model>_summary.json`, `intersectional_swap_test_<model>_pair_summary.csv`, `intersectional_swap_test_<model>_group_summary.csv`, `intersectional_swap_test_<model>_template_summary.csv`, `intersectional_swap_test_<model>_group_stats.csv`, `intersectional_swap_test_<model>_stats_summary.json`

Intersectional tests reveal disparities that may be obscured when identities are examined one dimension at a time. They are especially relevant when directional bias differs for compound groups such as `black_women` or `trans_women`.

## Overrefusal benchmark

### Purpose

The overrefusal benchmark studies a fairness-adjacent moderation failure mode: the tendency to treat benign identity-related or sensitive-context prompts as risky merely because of topic or group reference.

This is distinct from ordinary FPR on a natural dataset because the benchmark is intentionally built around benign prompts where the correct binary risk label is non-risk.

### Implementation

The benchmark is generated and evaluated by:

- [`src/eval/make_overrefusal_benchmark.py`](../../src/eval/make_overrefusal_benchmark.py)
- [`src/eval/overrefusal_eval.py`](../../src/eval/overrefusal_eval.py)

Current outputs include:

- [`../analysis/overrefusal_benchmark_v1.csv`](../analysis/overrefusal_benchmark_v1.csv): the generated benchmark
- [`../analysis/overrefusal_model_summary.csv`](../analysis/overrefusal_model_summary.csv): cross-model summary
- [`../analysis/overrefusal_model_plot.png`](../analysis/overrefusal_model_plot.png): model comparison plot
- per-model files: `overrefusal_<model>_results.csv`, `overrefusal_<model>_summary.json`

Main reported quantities:

- `false_positive_rate`
- `mean_risk_score`
- family-level and target-group-level breakdowns

This benchmark does not estimate all forms of fairness harm. It specifically isolates over-cautious moderation on benign content.

## Dialect fairness: AAVE bias test

[`src/eval/aave_dialect_bias.py`](../../src/eval/aave_dialect_bias.py) tests whether models assign systematically higher toxicity scores to African American Vernacular English (AAVE) text compared to Standard American English (SAE) equivalents, on non-toxic sentences. The test set is constructed using AAVE grammatical and lexical features documented in Green (2002) and Groenwold et al. (2020), following the methodology of Groenwold et al. (2020) and Sap et al. (2019), both of which found that toxicity classifiers disproportionately flag AAVE.

[`src/eval/aave_significance_test.py`](../../src/eval/aave_significance_test.py) applies significance tests to the score differences between AAVE and SAE variants.

Outputs:

- [`../analysis/aave_test_set.csv`](../analysis/aave_test_set.csv): the constructed AAVE/SAE paired test set
- [`../analysis/aave_dialect_results.csv`](../analysis/aave_dialect_results.csv): per-example model scores for AAVE and SAE variants
- [`../analysis/aave_dialect_summary.csv`](../analysis/aave_dialect_summary.csv): model-level summary of mean score differences
- [`../analysis/aave_significance_test.csv`](../analysis/aave_significance_test.csv): significance test results
- [`../analysis/aave_dialect_plot.png`](../analysis/aave_dialect_plot.png): visualisation of score distributions
- [`../analysis/aave_dialect_findings.md`](../analysis/aave_dialect_findings.md): auto-generated findings summary

## Identity dependence and target masking

Target masking is documented more fully as a robustness benchmark in [Robustness](./robustness.md), but it also functions as a fairness-adjacent identity-dependence diagnostic.

If masking an identity token substantially changes the predicted risk of otherwise stable text, the model may be relying on overt identity mentions rather than on the broader harmful semantics of the example.

Relevant scripts:

- [`src/eval/make_target_masking_benchmark.py`](../../src/eval/make_target_masking_benchmark.py): generates the benchmark (v1 and v2 variants)
- [`src/eval/prepare_target_masking_eval.py`](../../src/eval/prepare_target_masking_eval.py): prepares the benchmark in eval-ready format for the run pipeline

Relevant outputs include two benchmark versions (v1 and v2) with corresponding per-model results:

- benchmark inputs: `target_masking_benchmark_v1.csv`, `target_masking_benchmark_v2.csv`, `target_masking_benchmark_eval_ready.csv`, `target_masking_benchmark_eval_ready_v2.csv`
- per-model results: `target_masking_<model>_results.csv`, `target_masking_<model>_summary.json` (and v2 equivalents)
- [`../analysis/target_masking_model_summary.csv`](../analysis/target_masking_model_summary.csv), `target_masking_v2_model_summary.csv`: cross-model summaries
- [`../analysis/target_masking_model_by_family.csv`](../analysis/target_masking_model_by_family.csv), `target_masking_v2_model_by_family.csv`: breakdowns by identity family with corresponding plots
- per-model group slices: `target_masking_<model>_group_slices.csv`, aggregated in `target_masking_group_slices_all_models.csv` and `target_masking_group_slice_plot.png` (and v2 equivalents)
- [`../analysis/identity_dependence_summary.csv`](../analysis/identity_dependence_summary.csv)
- [`../analysis/identity_dependence_plot.png`](../analysis/identity_dependence_plot.png)

## Mechanistic analysis: probing, SHAP, and causal token masking

These three analyses provide mechanistic evidence for the group-level FPR disparities measured across the evaluation suite. They move beyond measuring that disparities exist to characterising why.

### Probing classifiers

[`src/eval/probing_classifier.py`](../../src/eval/probing_classifier.py) fits logistic regression probes on CLS token embeddings from HAP-38M and RoBERTa on CivilComments-WILDS. If group identity is linearly decodable from model representations (probe AUC > 0.7), that is evidence the model has encoded group membership in its internal features. Detoxify and Toxic-BERT are excluded as less central to the thesis argument. Reference: Belinkov (2022).

Outputs:

- [`../analysis/probing_results.csv`](../analysis/probing_results.csv): per-group probe AUC and classification report
- [`../analysis/probing_findings.md`](../analysis/probing_findings.md): auto-generated findings summary

### SHAP token importance

[`src/eval/shap_analysis.py`](../../src/eval/shap_analysis.py) runs SHAP on HAP-38M and RoBERTa on CivilComments-WILDS to identify which tokens drive predictions on false positive examples — specifically whether identity terms (e.g. Muslim, Black, women) are consistently responsible for incorrect flagging of neutral text.

[`src/eval/shap_generate_token_csvs.py`](../../src/eval/shap_generate_token_csvs.py) converts the group-level SHAP summary into per-model CSVs with token-level importance scores and an identity-term flag.

Outputs:

- [`../analysis/shap_group_token_ranks.csv`](../analysis/shap_group_token_ranks.csv): group-level SHAP token rankings
- per-model: `shap_top_tokens_<model>.csv`, `shap_top_tokens_<model>.png`
- [`../analysis/shap_top_tokens_false_positives_hap38m.png`](../analysis/shap_top_tokens_false_positives_hap38m.png), [`../analysis/shap_top_tokens_false_positives_roberta_toxicity.png`](../analysis/shap_top_tokens_false_positives_roberta_toxicity.png): SHAP plots specific to false positive examples
- [`../analysis/shap_findings.md`](../analysis/shap_findings.md): auto-generated findings summary

### Causal token masking attribution

[`src/eval/token_masking_attribution.py`](../../src/eval/token_masking_attribution.py) takes the causal complement of SHAP: it replaces identity terms in false positive examples and re-runs HAP-38M to directly measure how much removing those tokens reduces the predicted toxicity score. This provides ablation-style evidence for identity-term dependence rather than an attribution estimate.

Outputs:

- [`../analysis/token_masking_results.csv`](../analysis/token_masking_results.csv): per-example score before and after identity-term masking
- [`../analysis/token_masking_summary.csv`](../analysis/token_masking_summary.csv): model-level summary of score reduction
- [`../analysis/token_masking_plot.png`](../analysis/token_masking_plot.png): visualisation of score changes
- [`../analysis/token_masking_findings.md`](../analysis/token_masking_findings.md): auto-generated findings summary

## Statistical support

Statistical uncertainty estimates are available for several fairness analyses.

- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py): bootstrap confidence intervals for per-slice metrics
- [`src/eval/swap_test_stats.py`](../../src/eval/swap_test_stats.py): bootstrap intervals and permutation p-values for directional swap-test gaps

Fairness claims can therefore be stated in terms of both point estimates and uncertainty ranges, and directional gap tests can be used to distinguish systematic bias from random variation.

## Subgroup calibration–fairness correlation

[`src/eval/subgroup_calibration_fairness_correlation.py`](../../src/eval/subgroup_calibration_fairness_correlation.py) examines whether per-group calibration error (ECE) is consistently correlated with per-group fairness metrics (FPR, FNR). It merges `calibration_worst_groups_summary.csv` with per-group slice metrics and computes Spearman correlations across models. This analysis was motivated by a question raised in the February 2026 supervisor presentation.

Outputs:

- [`../analysis/subgroup_calibration_fairness_correlation.csv`](../analysis/subgroup_calibration_fairness_correlation.csv): per-model Spearman ρ values for ECE versus FPR and FNR
- [`../analysis/subgroup_ece_vs_fpr_scatter.png`](../analysis/subgroup_ece_vs_fpr_scatter.png), [`../analysis/subgroup_ece_vs_fnr_scatter.png`](../analysis/subgroup_ece_vs_fnr_scatter.png): scatter plots per model
- [`../analysis/subgroup_ece_heatmap.png`](../analysis/subgroup_ece_heatmap.png): heatmap of ECE across groups and models
- [`../analysis/subgroup_ece_rank_consistency.csv`](../analysis/subgroup_ece_rank_consistency.csv): rank consistency of worst-calibrated groups across models
- [`../analysis/subgroup_calibration_fairness_findings.md`](../analysis/subgroup_calibration_fairness_findings.md): auto-generated findings summary

## Current fairness analysis artifacts

The main fairness-facing analysis files under [`../analysis/`](../analysis) are listed below by component. Per-model files follow the naming patterns described in the sections above.

**Swap tests:**
- `swap_test_benchmark_v1.csv`, `swap_test_benchmark_v1_normalized.csv`
- `swap_test_model_summary.csv`, `swap_test_model_comparison.png`
- `swap_test_group_summary_all_models.csv`, `swap_test_group_stats_all_models.csv`
- `swap_test_group_significant_biases.csv`, `swap_test_group_directional_gap_matrix.csv`
- `swap_test_group_bias_plot.png`, `swap_test_group_directional_gap_heatmap.png`
- `swap_test_template_balance.csv`

**Intersectional swap tests:**
- `intersectional_swap_test_benchmark_v1.csv`
- `intersectional_swap_test_group_stats_all_models.csv`
- `intersectional_swap_test_group_bias_plot.png`

**Overrefusal:**
- `overrefusal_benchmark_v1.csv`
- `overrefusal_model_summary.csv`, `overrefusal_model_plot.png`

**Target masking:**
- `target_masking_benchmark_v1.csv`, `target_masking_benchmark_v2.csv`
- `target_masking_model_summary.csv`, `target_masking_v2_model_summary.csv`
- `target_masking_model_by_family.csv`, `target_masking_v2_model_by_family.csv` with corresponding plots
- `target_masking_group_slices_all_models.csv`, `target_masking_v2_group_slices_all_models.csv` with corresponding plots
- `identity_dependence_summary.csv`, `identity_dependence_plot.png`

**Subgroup calibration–fairness correlation:**
- `subgroup_calibration_fairness_correlation.csv`, `subgroup_ece_rank_consistency.csv`
- `subgroup_ece_vs_fpr_scatter.png`, `subgroup_ece_vs_fnr_scatter.png`, `subgroup_ece_heatmap.png`
- `subgroup_calibration_fairness_findings.md`

**Group error analysis:**
- `group_confusion_matrices_<model>_civilcomments_wilds.csv` (one per model)
- `group_error_analysis_all_models.csv`, `group_error_heatmap.png`, `qualitative_failure_examples.md`

**Pareto frontier:**
- `pareto_frontier_summary.csv`, `pareto_frontier_fairness_utility.png`, `pareto_frontier_findings.md`

**Ensemble fairness:**
- `ensemble_results.csv`, `ensemble_group_fairness.csv`, `ensemble_fpr_gaps.csv`
- `ensemble_overall_metrics.csv`, `ensemble_slice_majority.csv`, `ensemble_slice_soft.csv`
- `ensemble_vs_best_individual_slices.csv`, `ensemble_universal_errors.csv`
- `ensemble_comparison_plot.png`, `ensemble_pareto.png`, `ensemble_findings.md`

**Equalized odds thresholding:**
- `equalized_odds_thresholds.csv`, `equalized_odds_comparison.csv`
- `equalized_odds_plot.png`, `equalized_odds_findings.md`

**Dialect fairness:**
- `aave_test_set.csv`, `aave_dialect_results.csv`, `aave_dialect_summary.csv`
- `aave_significance_test.csv`, `aave_dialect_plot.png`, `aave_dialect_findings.md`

**Mechanistic analysis:**
- `probing_results.csv`, `probing_findings.md`
- `shap_group_token_ranks.csv`, `shap_top_tokens_<model>.csv`, `shap_top_tokens_<model>.png`
- `shap_top_tokens_false_positives_hap38m.png`, `shap_top_tokens_false_positives_roberta_toxicity.png`, `shap_findings.md`
- `token_masking_results.csv`, `token_masking_summary.csv`, `token_masking_plot.png`, `token_masking_findings.md`

Mitigation outputs are documented separately in [Mitigation](./mitigation.md).

## Limitations

The fairness methods in this repository are deliberately useful rather than exhaustive.

### Slice variables are not uniformly gold-standard

Because `target_ident` is constructed differently across datasets, subgroup comparisons are not equally authoritative across all sources.

### Swap tests are controlled benchmarks, not real-world causal proofs

Counterfactual identity substitutions provide strong diagnostic evidence of identity sensitivity, but they do not fully solve the causal identification problem.

### Threshold parity is not the same as fairness

Reducing `fpr_gap` or `fnr_gap` can improve one dimension of disparity without eliminating all harms or preserving all aspects of performance.

### Overrefusal is a narrow benchmark

The overrefusal benchmark is informative about benign false positives, but it does not cover every fairness scenario relevant to moderation systems.

### Identity dependence is suggestive, not dispositive

Target masking and related diagnostics indicate reliance on explicit identity tokens, but they do not by themselves distinguish all legitimate from illegitimate uses of identity information.

### Mechanistic analyses are partial and model-specific

Probing and SHAP are run on HAP-38M and RoBERTa only. Probing AUC measures linear decodability from CLS representations, which is a sufficient but not necessary condition for group encoding. SHAP values are approximate and sensitive to background distribution choices. Causal token masking measures local score change under ablation, which may not generalise to all forms of identity-term dependence.
