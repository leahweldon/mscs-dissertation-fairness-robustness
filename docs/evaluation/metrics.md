# Evaluation Metrics

## Scope

This document defines the main metrics used in the repository and explains how they are operationalised in the current evaluation pipeline. Some of these metrics are standard machine-learning quantities; others are repository-specific summary measures introduced to support the dissertation’s fairness and robustness analyses.

The primary implementation files are:

- [`src/eval/metrics.py`](../../src/eval/metrics.py)
- [`src/eval/metrics_multiclass.py`](../../src/eval/metrics_multiclass.py)
- [`src/eval/slices.py`](../../src/eval/slices.py)
- [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py)
- [`src/eval/threshold_sweep.py`](../../src/eval/threshold_sweep.py)
- [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py)
- [`src/eval/robustness.py`](../../src/eval/robustness.py)
- [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py)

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
- this metric matters when the dissertation is concerned with whether some groups are disproportionately missed rather than disproportionately over-flagged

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

This is methodologically different from `fpr_gap` and `fnr_gap`: worst-slice summaries identify where the most severe failures occur, whereas gap metrics quantify disparity between groups.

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
