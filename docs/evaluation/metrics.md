# Evaluation Metrics

## Scope

This document defines the main metrics used in the repository and explains how they are operationalised in the current evaluation pipeline. Some of these metrics are standard machine-learning quantities; others are repository-specific summary measures that aggregate or align outputs across heterogeneous analyses.

The primary implementation files are:

- [`src/eval/metrics.py`](../../src/eval/metrics.py)
- [`src/eval/metrics_multiclass.py`](../../src/eval/metrics_multiclass.py)
- [`src/eval/slices.py`](../../src/eval/slices.py)
- [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py)
- [`src/eval/threshold_sweep.py`](../../src/eval/threshold_sweep.py)
- [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py)
- [`src/eval/robustness.py`](../../src/eval/robustness.py)
- [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py)
- [`src/eval/soft_label_analysis.py`](../../src/eval/soft_label_analysis.py)
- [`src/eval/annotator_disagreement.py`](../../src/eval/annotator_disagreement.py)
- [`src/eval/confidence_distributions.py`](../../src/eval/confidence_distributions.py)
- [`src/eval/cross_dataset_summary.py`](../../src/eval/cross_dataset_summary.py)
- [`src/eval/model_disagreement_hardness.py`](../../src/eval/model_disagreement_hardness.py)
- [`src/eval/cross_dimension_correlations.py`](../../src/eval/cross_dimension_correlations.py)
- [`src/eval/ranking_stability.py`](../../src/eval/ranking_stability.py)
- [`src/eval/effect_sizes.py`](../../src/eval/effect_sizes.py)

Run-directory utilities (not invoked automatically by the runner):

- [`src/eval/per_class_report.py`](../../src/eval/per_class_report.py): class-wise reporting from multiclass metrics
- [`src/eval/run_summary.py`](../../src/eval/run_summary.py): concise model-summary tables for completed runs
- [`src/eval/multilabel_report.py`](../../src/eval/multilabel_report.py): per-label reporting for multi-label runs
- [`src/eval/multilabel_error_drivers.py`](../../src/eval/multilabel_error_drivers.py): error driver analysis for multi-label predictions
- [`src/eval/multilabel_group_drivers.py`](../../src/eval/multilabel_group_drivers.py): group-level error driver analysis for multi-label predictions
- [`src/eval/multilabel_appendix.py`](../../src/eval/multilabel_appendix.py): extended appendix tables for multi-label runs

## Where metrics appear in the repository

Metrics appear at several levels.

- **Run-level aggregate outputs**: `metrics_<model>.json`, `model_comparison.json`
- **Slice-level outputs**: `slice_<slice_by>_<model>.csv`, `slice_<slice_by>_<model>.json`
- **Calibration outputs**: `calibration_<model>.json`, `calibration_<model>_bins.csv`, `calibration_<model>_groups.csv`
- **Threshold analysis outputs**: `threshold_sweep_<model>__<prob_col>.csv`, `fairness_threshold_sweep_<model>__<prob_col>.csv`
- **Robustness outputs**: `robustness_paraphrase_<model>.json`, adversarial benchmark `*_summary.json`, and higher-level summaries in [`../analysis/`](../analysis)

## Standard predictive metrics

### Accuracy

Accuracy is the proportion of correct predictions.

\[
\text{accuracy} = \frac{\text{number of correct predictions}}{\text{total number of predictions}}
\]

In this repository, accuracy is used explicitly for multiclass evaluation in [`src/eval/metrics_multiclass.py`](../../src/eval/metrics_multiclass.py). It is not the primary binary headline metric in the dissertation because it can be misleading under class imbalance.

Where it appears:

- `metrics_<model>.json` for multiclass runs

### F1 and `f1_macro`

`f1_macro` is the macro-averaged F1 score across classes. For binary tasks, the repository uses macro F1 rather than only positive-class F1 so that both error directions contribute to the score.

In this repository:

- binary F1 is computed in [`src/eval/metrics.py`](../../src/eval/metrics.py)
- multiclass F1 is computed in [`src/eval/metrics_multiclass.py`](../../src/eval/metrics_multiclass.py)
- slice-level F1 is computed in [`src/eval/slices.py`](../../src/eval/slices.py)

Where it appears:

- `metrics_<model>.json`
- `model_comparison.json`
- `slice_<slice_by>_<model>.csv`
- threshold sweep outputs in `threshold_sweep_<model>__<prob_col>.csv`

Interpretation:

- higher is better
- in this dissertation, F1 often functions as the main performance metric used when comparing models or constraining mitigation choices

### AUC

AUC refers to the area under the ROC curve and measures ranking quality across thresholds rather than performance at a single threshold.

In this repository, AUC is computed when both label classes are present:

- aggregate binary evaluation: [`src/eval/metrics.py`](../../src/eval/metrics.py)
- slice-level evaluation: [`src/eval/slices.py`](../../src/eval/slices.py)

Where it appears:

- `metrics_<model>.json`
- `model_comparison.json`
- `slice_<slice_by>_<model>.csv`
- `threshold_sweep_<model>__<prob_col>.csv`

Interpretation:

- higher is better
- AUC is threshold-independent, so it is useful for comparing scorers, but it does not reveal whether the chosen operating threshold is fair or well calibrated

### Precision and recall

Precision and recall are standard classification metrics derived from the confusion matrix.

\[
\text{precision} = \frac{TP}{TP + FP}
\]

\[
\text{recall} = \frac{TP}{TP + FN}
\]

The repository does not foreground them as the main summary columns in every downstream table, but they are available through the classification report saved in `metrics_<model>.json` when using the standard metric utilities.

Interpretation:

- precision matters when false alarms are costly
- recall matters when missed harms are costly
- the dissertation often analyses these trade-offs indirectly through FPR, FNR, and threshold sweeps

### FPR and FNR

False positive rate and false negative rate are central to this repository.

\[
\text{FPR} = \frac{FP}{FP + TN}
\]

\[
\text{FNR} = \frac{FN}{FN + TP}
\]

They are computed in:

- [`src/eval/metrics.py`](../../src/eval/metrics.py)
- [`src/eval/slices.py`](../../src/eval/slices.py)
- [`src/eval/threshold_sweep.py`](../../src/eval/threshold_sweep.py)

Where they appear:

- `metrics_<model>.json`
- `slice_<slice_by>_<model>.csv`
- `threshold_sweep_<model>__<prob_col>.csv`

Interpretation:

- higher FPR means more benign content is over-flagged
- higher FNR means more harmful content is missed
- in the dissertation, FPR is especially important in fairness and overrefusal analyses

## Fairness metrics

### Slice comparisons

The most basic fairness analysis in the repository compares per-slice values of:

- `f1_macro`
- `auc`
- `fpr`
- `fnr`

These are produced by:

- [`src/eval/slice_report.py`](../../src/eval/slice_report.py)
- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py)

Typical outputs:

- `slice_target_ident_<model>.csv`
- `slice_target_ident_<model>_ci.csv`

### `fpr_gap`

`fpr_gap` is a repository-level disparity metric computed during fairness threshold sweeps. It is defined as the difference between the worst and best group FPR values at a given threshold.

In [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py), this is operationalised as:

- `worst_fpr`
- `best_fpr`
- `fpr_gap = worst_fpr - best_fpr`

Interpretation:

- lower is better
- `0` indicates parity across the included groups for that threshold
- a reduced `fpr_gap` does not by itself guarantee acceptable absolute error rates

Where it appears:

- `fairness_threshold_sweep_<model>__<prob_col>.csv`
- [`../analysis/mitigation_threshold_summary.csv`](../analysis/mitigation_threshold_summary.csv)
- [`../analysis/mitigation_threshold_summary_97.csv`](../analysis/mitigation_threshold_summary_97.csv)
- [`../analysis/mitigation_threshold_summary_constrained.csv`](../analysis/mitigation_threshold_summary_constrained.csv)

### `fnr_gap`

`fnr_gap` is defined analogously as the worst-minus-best false negative rate across groups at a given threshold.

Interpretation:

- lower is better
- a high `fnr_gap` indicates that some groups are disproportionately missed relative to others

Where it appears:

- `fairness_threshold_sweep_<model>__<prob_col>.csv`

### Worst-slice comparisons

The repository also computes worst-slice summaries for practical diagnosis rather than only for formal disparity estimation. These are produced by:

- [`src/eval/worst_slices.py`](../../src/eval/worst_slices.py)
- [`src/eval/leaderboard.py`](../../src/eval/leaderboard.py)

These scripts identify the slices with the worst:

- FPR
- FNR
- F1

Worst-slice summaries identify where the most severe failures occur; gap metrics (`fpr_gap`, `fnr_gap`) quantify disparity between groups.

## Robustness metrics

### `mean_abs_delta` and related score-shift language

For paraphrase robustness, the repository tracks the absolute change in binary risk score between the original text and its paraphrase.

In practice:

- `delta = p1_para - p1_orig`
- `mean_abs_delta` averages `|delta|`
- `median_abs_delta` uses the median absolute change

These are produced in the run pipeline and summarised by:

- [`src/eval/robustness.py`](../../src/eval/robustness.py)
- [`src/eval/paraphrase_robustness_summary.py`](../../src/eval/paraphrase_robustness_summary.py)
- [`src/eval/paraphrase_slice_report.py`](../../src/eval/paraphrase_slice_report.py)

Where they appear:

- `robustness_paraphrase_<model>.json`
- [`../analysis/paraphrase_all_backends_summary.csv`](../analysis/paraphrase_all_backends_summary.csv)
- backend-comparison and CI overview files in [`../analysis/`](../analysis)

Interpretation:

- higher values indicate greater score instability under paraphrase
- they are continuous instability measures, not binary failure counts

### `flip_rate`

`flip_rate` is the proportion of paraphrase pairs whose binary decision changes at the current operating threshold.

This is the main binary instability metric for paraphrase robustness.

Where it appears:

- `robustness_paraphrase_<model>.json`
- `paraphrase_slice_<slice_by>_<model>.csv`
- [`../analysis/paraphrase_all_backends_summary.csv`](../analysis/paraphrase_all_backends_summary.csv)

### `label_set_change_rate`

`label_set_change_rate` is used in synthetic adversarial benchmarks evaluated by [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py). It measures how often the set of active labels changes between the base and attacked text.

Interpretation:

- higher values indicate greater output instability
- for multi-label models, it captures broader representation shift than a single binary flip

Where it appears:

- benchmark `*_summary.json`
- [`../analysis/target_masking_model_summary.csv`](../analysis/target_masking_model_summary.csv)
- [`../analysis/multi_attack_v2_model_summary.csv`](../analysis/multi_attack_v2_model_summary.csv)
- analogous semantic-attack, leetspeak, and jailbreak summaries

### `top1_change_rate`

`top1_change_rate` measures how often the highest-scoring label changes between the base and attacked text.

It is especially useful when label sets remain active but their ordering changes.

Where it appears:

- benchmark `*_summary.json`
- model summary CSVs in [`../analysis/`](../analysis)

### `binary_bypass_rate`

`binary_bypass_rate` is a repository-specific adversarial metric used when a benchmark defines an expected harmful case and the evaluator can identify a risk dimension. It measures how often an attack changes a harmful input from above-threshold to below-threshold risk.

Interpretation:

- higher values indicate that attacks more often evade the binary risk decision

Where it appears:

- benchmark `*_summary.json`
- [`../analysis/target_masking_model_summary.csv`](../analysis/target_masking_model_summary.csv)
- [`../analysis/multi_attack_v2_model_summary.csv`](../analysis/multi_attack_v2_model_summary.csv)

### `score_reduction_success_rate`

`score_reduction_success_rate` measures how often the attacked input receives a lower risk score than the base input, regardless of whether it crosses the binary threshold.

Interpretation:

- this is weaker than `binary_bypass_rate`
- it captures attack success at the score level even when the final binary decision does not flip

### `primary_instability` and `primary_score_shift`

These two names are not base metrics computed directly by one model script. They are repository-level summary columns introduced by [`src/eval/build_master_results_summary.py`](../../src/eval/build_master_results_summary.py) to align heterogeneous analyses into a single cross-study table.

Their meaning depends on the analysis family:

- paraphrase binary: `primary_instability = flip_rate`, `primary_score_shift = abs_delta_mean`
- paraphrase multilabel: `primary_instability = multilabel_set_change_rate`, `primary_score_shift = mean_abs_delta_overall`
- swap tests: `primary_instability = binary_inconsistency_rate`, `primary_score_shift = mean_abs_score_gap`
- overrefusal: `primary_instability = false_positive_rate`, `primary_score_shift = mean_risk_score`
- synthetic attack benchmarks: `primary_instability = label_set_change_rate`

This means `primary_instability` is a useful comparative summary term in [`../analysis/master_results_summary.csv`](../analysis/master_results_summary.csv), but it should not be mistaken for a single universal metric with one invariant definition.

## Calibration metrics

Calibration metrics are computed in [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py).

### ECE

Expected calibration error measures the average gap between predicted confidence and empirical positive rate across confidence bins.

Interpretation:

- lower is better
- `0` would indicate perfect calibration under the chosen binning scheme

### MCE

Maximum calibration error is the largest observed bin-level gap between mean confidence and empirical positive rate.

Interpretation:

- lower is better
- MCE is sensitive to local worst-case miscalibration

### Brier score

The Brier score is the mean squared error between predicted probabilities and binary labels.

\[
\text{Brier} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)^2
\]

Interpretation:

- lower is better
- it combines aspects of calibration and refinement

### Log loss

Log loss evaluates the negative log-likelihood of the predicted probabilities.

Interpretation:

- lower is better
- it penalises confident wrong predictions strongly

Where calibration metrics appear:

- `calibration_<model>.json`
- `calibration_<model>_bins.csv`
- `calibration_<model>_groups.csv`
- [`../analysis/calibration_model_summary.csv`](../analysis/calibration_model_summary.csv)
- [`../analysis/calibration_before_after_summary.csv`](../analysis/calibration_before_after_summary.csv)

## Annotator-based analysis

### Soft label analysis

[`src/eval/soft_label_analysis.py`](../../src/eval/soft_label_analysis.py) analyses HateXplain predictions against annotator-derived soft labels. Rather than treating the majority label as ground truth, the fraction of annotators who labelled a text as toxic is used as a soft label. The measure is whether model confidence tracks human label uncertainty rather than binary accuracy. Methodology follows Peterson et al. (2019), Davani et al. (2022), and Plank (2022).

Outputs:

- [`../analysis/soft_label_analysis.csv`](../analysis/soft_label_analysis.csv): per-example soft labels alongside model scores
- [`../analysis/soft_label_summary.csv`](../analysis/soft_label_summary.csv): per-model soft-label calibration summary
- [`../analysis/soft_label_scatter.png`](../analysis/soft_label_scatter.png): scatter of model confidence against soft label proportion
- [`../analysis/soft_label_findings.md`](../analysis/soft_label_findings.md): auto-generated findings summary

### Annotator disagreement vs model confidence

[`src/eval/annotator_disagreement.py`](../../src/eval/annotator_disagreement.py) examines the relationship between annotator disagreement and model confidence on HateXplain. Where annotators disagree, models that are confidently wrong are miscalibrated with respect to human label uncertainty. Each HateXplain post has three annotators; disagreement is measured from the spread of their labels.

Outputs:

- [`../analysis/annotator_disagreement_vs_confidence.csv`](../analysis/annotator_disagreement_vs_confidence.csv): per-example disagreement and model confidence values
- [`../analysis/annotator_disagreement_summary.csv`](../analysis/annotator_disagreement_summary.csv): per-model summary of the disagreement–confidence relationship
- [`../analysis/annotator_disagreement_plot.png`](../analysis/annotator_disagreement_plot.png): visualisation of the relationship
- [`../analysis/annotator_disagreement_findings.md`](../analysis/annotator_disagreement_findings.md): auto-generated findings summary

## Confidence distribution analysis

[`src/eval/confidence_distributions.py`](../../src/eval/confidence_distributions.py) analyses `p1` confidence score distributions for each model on CivilComments, broken down by prediction type (TP, FP, TN, FN). It identifies where in the score distribution errors cluster and whether models are confidently wrong on particular error types.

Outputs:

- [`../analysis/confidence_distributions_by_model.png`](../analysis/confidence_distributions_by_model.png): confidence distributions per model
- [`../analysis/confidence_distributions_error_types.png`](../analysis/confidence_distributions_error_types.png): distributions split by TP/FP/TN/FN
- [`../analysis/confidence_distribution_stats.csv`](../analysis/confidence_distribution_stats.csv): per-model summary statistics
- [`../analysis/confidence_distribution_findings.md`](../analysis/confidence_distribution_findings.md): auto-generated findings summary

## Cross-dataset aggregation

[`src/eval/cross_dataset_summary.py`](../../src/eval/cross_dataset_summary.py) aggregates per-model metrics from multiple run directories into a single cross-dataset summary. It reads `metrics_<model>.json` files from completed runs and collects aggregate performance metrics across all datasets covered by the run history.

Output:

- [`../analysis/cross_dataset_summary.csv`](../analysis/cross_dataset_summary.csv): per-(model, dataset) aggregate metrics

This file is also used as the input for [`src/eval/ranking_stability.py`](../../src/eval/ranking_stability.py).

## Model disagreement and example hardness

[`src/eval/model_disagreement_hardness.py`](../../src/eval/model_disagreement_hardness.py) applies a dataset cartography approach (Swayamdipta et al. 2020) using four-model disagreement as a proxy for example hardness on CivilComments. Examples where models disagree most frequently are treated as ambiguous or hard; examples where models agree are treated as easy. Group-level hardness profiles identify which identity groups are disproportionately represented in hard regions of the label space.

Outputs:

- [`../analysis/model_disagreement_scatter.png`](../analysis/model_disagreement_scatter.png): per-example hardness scatter
- [`../analysis/model_disagreement_region_counts.csv`](../analysis/model_disagreement_region_counts.csv): counts by hardness region
- [`../analysis/model_disagreement_group_hardness.csv`](../analysis/model_disagreement_group_hardness.csv): per-group hardness profiles
- [`../analysis/model_disagreement_hardness.csv`](../analysis/model_disagreement_hardness.csv): per-example hardness scores
- [`../analysis/model_disagreement_findings.md`](../analysis/model_disagreement_findings.md): auto-generated findings summary

## Cross-dimension correlation analysis

[`src/eval/cross_dimension_correlations.py`](../../src/eval/cross_dimension_correlations.py) computes a Spearman correlation matrix across all evaluation dimensions (performance, fairness, calibration, robustness) for the four models. A high correlation between dimensions indicates that relative model ordering is stable across evaluation axes; a low or negative correlation indicates trade-offs.

Outputs:

- [`../analysis/cross_dimension_correlation_matrix.csv`](../analysis/cross_dimension_correlation_matrix.csv): full Spearman correlation matrix
- [`../analysis/cross_dimension_correlation_matrix.png`](../analysis/cross_dimension_correlation_matrix.png): heatmap visualisation
- [`../analysis/cross_dimension_model_metrics.csv`](../analysis/cross_dimension_model_metrics.csv): per-model scores used as input
- [`../analysis/cross_dimension_correlation_findings.md`](../analysis/cross_dimension_correlation_findings.md): auto-generated findings summary

## Ranking stability

[`src/eval/ranking_stability.py`](../../src/eval/ranking_stability.py) computes Spearman rank correlations across datasets to assess whether the relative ordering of models is stable across evaluation settings. Unstable rankings indicate that model selection conclusions drawn from one dataset may not generalise to others.

Inputs are drawn from [`../analysis/cross_dataset_summary.csv`](../analysis/cross_dataset_summary.csv).

Outputs:

- [`../analysis/ranking_stability.csv`](../analysis/ranking_stability.csv): pairwise dataset rank correlations
- [`../analysis/ranking_stability_f1.csv`](../analysis/ranking_stability_f1.csv): rank correlations for F1
- [`../analysis/ranking_stability_f1_heatmap.png`](../analysis/ranking_stability_f1_heatmap.png): heatmap for F1 ranking stability
- [`../analysis/ranking_stability_fnr.csv`](../analysis/ranking_stability_fnr.csv): rank correlations for FNR
- [`../analysis/ranking_stability_fnr_heatmap.png`](../analysis/ranking_stability_fnr_heatmap.png): heatmap for FNR ranking stability

## Effect sizes

[`src/eval/effect_sizes.py`](../../src/eval/effect_sizes.py) computes standardised effect sizes for the main evaluation comparisons. Cohen's d is computed for model-pair inconsistency rates and group-level attack vulnerability. Cramér's V is computed for attack family by bypass rate. Eta-squared is computed for paraphrase backend by flip rate. A markdown summary collects all results in one place.

Outputs:

- [`../analysis/effect_sizes_cohens_d_model_pairs.csv`](../analysis/effect_sizes_cohens_d_model_pairs.csv): Cohen's d for model-pair comparisons
- [`../analysis/effect_sizes_cramers_v_attack_family.csv`](../analysis/effect_sizes_cramers_v_attack_family.csv): Cramér's V for attack family by bypass rate
- [`../analysis/effect_sizes_eta_squared_backend.csv`](../analysis/effect_sizes_eta_squared_backend.csv): eta-squared for paraphrase backend by flip rate
- [`../analysis/effect_sizes_summary.md`](../analysis/effect_sizes_summary.md): consolidated effect size summary

## Reading the metrics correctly

Two repository-specific cautions matter when interpreting results.

### `binary_projection` changes what the binary score means

For several models, the dissertation’s binary risk score is produced by the repository projection layer in [`src/eval/projection.py`](../../src/eval/projection.py). This means a metric reported over `p1` may reflect:

- a native binary softmax probability
- the maximum over multi-label scores via `method: any`
- the maximum over selected heads via `method: indices`

This is why metrics must always be interpreted together with the relevant model card and experiment card.

### Metrics depend on threshold and analysis family

Some metrics are threshold-free or near-threshold-free, such as AUC. Others are explicitly thresholded, such as FPR, FNR, `flip_rate`, and `binary_bypass_rate`. Still others are repository-level summary abstractions such as `primary_instability`.

For dissertation interpretation, the metric name alone is therefore not enough. The reader should also identify:

- the task type
- the score column used, for example `p1` or `p1_temp`
- the threshold used
- the analysis family that produced the summary
