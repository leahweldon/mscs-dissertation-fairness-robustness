# Calibration Evaluation

## Why calibration matters in this dissertation

Calibration matters because risk-detection systems are often used as decision-support tools rather than only as rankers. A model that outputs a high risk probability is implicitly claiming something about the likelihood of harmful content. If those probabilities are poorly calibrated, downstream moderation policies can become unstable, overly conservative, or misleadingly confident even when ranking quality looks acceptable.

In moderation and safety settings, calibration is important for at least three reasons.

- threshold selection depends on the meaning of predicted probabilities
- subgroup comparisons become harder to interpret when score scales differ from empirical risk
- post-hoc mitigation strategies often assume that the score scale is meaningful enough to support principled operating-point selection

## Calibration scope in the current repository

The current repository calibration analysis is centred on CivilComments and on slice-level calibration by `target_ident`.

The main implementation files are:

- [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py)
- [`src/eval/calibration.py`](../../src/eval/calibration.py)
- [`src/eval/temperature_scaling.py`](../../src/eval/temperature_scaling.py)
- [`src/viz/calibration_plots.py`](../../src/viz/calibration_plots.py)
- [`src/viz/temperature_scaling_plots.py`](../../src/viz/temperature_scaling_plots.py)
- [`src/viz/threshold_compare_plots.py`](../../src/viz/threshold_compare_plots.py)

## What calibration means here

Calibration compares predicted confidence with empirical positive frequency.

For binary risk detection in this repository, the relevant score is usually `p1`, or `p1_temp` after temperature scaling. If a model uses repository-level `binary_projection`, calibration is evaluated on the projected binary score actually used by the dissertation pipeline.

This is methodologically important: the calibration being measured is the calibration of the operational binary risk score, not necessarily of every native model head.

## Reliability diagrams

The repository produces reliability-style outputs by binning examples according to predicted confidence and comparing:

- mean predicted confidence in each bin
- empirical positive rate in that bin

This logic is implemented in:

- [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py)
- [`src/eval/calibration.py`](../../src/eval/calibration.py)
- [`src/viz/calibration_plots.py`](../../src/viz/calibration_plots.py)
- [`src/viz/temperature_scaling_plots.py`](../../src/viz/temperature_scaling_plots.py)

Current analysis artifacts include:

- [`../analysis/calibration_reliability_diagram.png`](../analysis/calibration_reliability_diagram.png)
- [`../analysis/calibration_model_ece_plot.png`](../analysis/calibration_model_ece_plot.png)
- [`../analysis/calibration_temperature_scaling_comparison.png`](../analysis/calibration_temperature_scaling_comparison.png)

## Calibration metrics used in the repository

The repository’s main calibration metrics are:

- ECE
- MCE
- Brier score
- log loss

These are computed in [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py) and summarised in:

- [`../analysis/calibration_model_summary.csv`](../analysis/calibration_model_summary.csv)
- [`../analysis/calibration_before_after_summary.csv`](../analysis/calibration_before_after_summary.csv)

### ECE

Expected calibration error measures the average bin-weighted discrepancy between confidence and empirical positive rate.

### MCE

Maximum calibration error measures the largest observed discrepancy across bins.

### Brier score

Brier score measures squared probability error and therefore combines calibration and refinement.

### Log loss

Log loss measures probabilistic fit with strong penalties for confident errors.

## CivilComments calibration and slice-level calibration

Calibration in the current analysis is explicitly linked to CivilComments. The summary table in [`../analysis/calibration_model_summary.csv`](../analysis/calibration_model_summary.csv) records, for each model:

- dataset
- `n`
- `positive_rate`
- `mean_confidence`
- `ece`
- `mce`
- `brier_score`
- `log_loss`
- `group_col`

The `group_col` currently used in those outputs is `target_ident`, which means the repository is also producing group-level calibration summaries rather than only global model summaries.

Those group-level outputs are stored in files such as:

- [`../analysis/calibration_hap38m_civilcomments_groups.csv`](../analysis/calibration_hap38m_civilcomments_groups.csv)
- [`../analysis/calibration_roberta_civilcomments_groups.csv`](../analysis/calibration_roberta_civilcomments_groups.csv)
- [`../analysis/calibration_detoxify_civilcomments_groups.csv`](../analysis/calibration_detoxify_civilcomments_groups.csv)

Methodological significance:

- two models with similar aggregate ECE may still behave differently across identity slices
- slice-level calibration therefore complements fairness analysis rather than replacing it

## Temperature scaling

### Purpose

Temperature scaling is the repository’s main post-hoc calibration adjustment method. It rescales logits by a single scalar temperature before probability conversion, without changing the underlying model weights.

### Implementation

Temperature scaling is implemented in:

- [`src/eval/temperature_scaling.py`](../../src/eval/temperature_scaling.py)

This script:

- reads logits from `preds_<model>.csv`
- fits a single temperature on a calibration split
- writes `preds_<model>_temp.csv` with `p1_temp`
- writes `temperature_<model>.json` with before/after summary values

The plotting and comparison utilities then use:

- [`src/viz/temperature_scaling_plots.py`](../../src/viz/temperature_scaling_plots.py)
- [`src/viz/threshold_compare_plots.py`](../../src/viz/threshold_compare_plots.py)

### Before/after comparisons

The repository includes explicit before/after calibration artifacts, including:

- [`../analysis/calibration_before_after_summary.csv`](../analysis/calibration_before_after_summary.csv)
- [`../analysis/calibration_temperature_comparison.csv`](../analysis/calibration_temperature_comparison.csv)
- raw and temperature-scaled per-model files such as:
  - [`../analysis/calibration_hap38m_civilcomments.json`](../analysis/calibration_hap38m_civilcomments.json)
  - [`../analysis/calibration_hap38m_civilcomments_temp.json`](../analysis/calibration_hap38m_civilcomments_temp.json)

Important repository-specific point:

- temperature scaling changes the probability scale
- it does not change the model checkpoint
- any downstream threshold sweep on `p1_temp` is therefore analysing a recalibrated scoring rule, not a retrained classifier

## Relationship between calibration and threshold analysis

Calibration and mitigation are related but not identical.

- calibration changes how raw scores map to probabilities
- threshold mitigation changes the operating point applied to those probabilities

The repository makes this distinction explicit by supporting threshold sweeps over either:

- `p1`
- `p1_temp`

This is implemented in:

- [`src/eval/threshold_sweep.py`](../../src/eval/threshold_sweep.py)
- [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py)
- [`src/viz/threshold_compare_plots.py`](../../src/viz/threshold_compare_plots.py)

## Current calibration artifacts in `docs/analysis`

The main current calibration outputs include:

- [`../analysis/calibration_model_summary.csv`](../analysis/calibration_model_summary.csv)
- [`../analysis/calibration_before_after_summary.csv`](../analysis/calibration_before_after_summary.csv)
- [`../analysis/calibration_temperature_comparison.csv`](../analysis/calibration_temperature_comparison.csv)
- [`../analysis/calibration_worst_groups_summary.csv`](../analysis/calibration_worst_groups_summary.csv)
- [`../analysis/calibration_reliability_diagram.png`](../analysis/calibration_reliability_diagram.png)
- [`../analysis/calibration_model_ece_plot.png`](../analysis/calibration_model_ece_plot.png)

These files are the dissertation-facing synthesis layer. The run-directory files remain the provenance source.

## Methodological caveats

### Calibration is evaluated on the repository score actually used

This is a strength for operational relevance, but it also means the conclusions may depend on `binary_projection`.

### ECE and MCE depend on binning

ECE and MCE are useful diagnostics, but they are not unique population constants. Their values depend on the chosen binning scheme.

### Temperature scaling is a restricted post-hoc method

Single-temperature scaling is deliberately simple and interpretable, but it cannot fix every form of miscalibration, especially heterogeneous subgroup miscalibration.

### Current repository focus is selective rather than universal

The present calibration artifacts are concentrated on CivilComments and the models already analysed there. This is appropriate for the dissertation’s current scope, but it should not be interpreted as a claim that calibration has been fully characterised for every dataset and benchmark in the repo.
