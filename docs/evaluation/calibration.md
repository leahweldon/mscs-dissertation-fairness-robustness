# Calibration Evaluation

## Why calibration matters in this dissertation

Calibration matters because risk-detection systems are often used as decision-support tools rather than only as rankers. A model that outputs a high risk probability is implicitly claiming something about the likelihood of harmful content. If those probabilities are poorly calibrated, downstream moderation policies can become unstable, overly conservative, or misleadingly confident even when ranking quality looks acceptable.

In moderation and safety settings, calibration is important for at least three reasons.

- threshold selection depends on the meaning of predicted probabilities
- subgroup comparisons become harder to interpret when score scales differ from empirical risk
- post-hoc mitigation strategies often assume that the score scale is meaningful enough to support principled operating-point selection

## Calibration scope in the current repository

Calibration analysis covers four scopes. CivilComments is the primary dataset, where slice-level calibration by `target_ident` and temperature scaling are both evaluated. Cross-dataset analysis extends global metrics (ECE, MCE, Brier score, log loss) across HateCheck, HateXplain, ToxiGen, RealToxicity, and CC-WILDS. Distribution shift analysis orders all datasets by assumed distance from CivilComments and measures calibration degradation along that ordering. Temperature transfer tests apply a CivilComments-fitted temperature to out-of-domain datasets.

The main implementation files are:

- [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py)
- [`src/eval/calibration.py`](../../src/eval/calibration.py)
- [`src/eval/temperature_scaling.py`](../../src/eval/temperature_scaling.py)
- [`src/eval/temperature_transfer.py`](../../src/eval/temperature_transfer.py)
- [`src/eval/calibration_all_datasets.py`](../../src/eval/calibration_all_datasets.py)
- [`src/eval/calibration_distribution_shift.py`](../../src/eval/calibration_distribution_shift.py)
- [`src/viz/calibration_plots.py`](../../src/viz/calibration_plots.py)
- [`src/viz/temperature_scaling_plots.py`](../../src/viz/temperature_scaling_plots.py)
- [`src/viz/threshold_compare_plots.py`](../../src/viz/threshold_compare_plots.py)

## What calibration means here

Calibration compares predicted confidence with empirical positive frequency.

For binary risk detection in this repository, the relevant score is usually `p1`, or `p1_temp` after temperature scaling. If a model uses repository-level `binary_projection`, calibration is evaluated on the projected binary score actually used by the dissertation pipeline.

The calibration being measured is the calibration of the operational binary risk score, not necessarily of every native model head.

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

Two models with similar aggregate ECE may still behave differently across identity slices. Slice-level calibration therefore complements fairness analysis rather than replacing it.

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
- [`../analysis/calibration_temperature_scaling_comparison.png`](../analysis/calibration_temperature_scaling_comparison.png): side-by-side reliability diagrams before and after scaling
- raw and temperature-scaled per-model files such as:
  - [`../analysis/calibration_hap38m_civilcomments.json`](../analysis/calibration_hap38m_civilcomments.json)
  - [`../analysis/calibration_hap38m_civilcomments_temp.json`](../analysis/calibration_hap38m_civilcomments_temp.json)

Temperature scaling changes the probability scale but does not change the model checkpoint. Any downstream threshold sweep on `p1_temp` is therefore analysing a recalibrated scoring rule, not a retrained classifier.

## Cross-dataset calibration

The script [`src/eval/calibration_all_datasets.py`](../../src/eval/calibration_all_datasets.py) extends calibration evaluation beyond CivilComments. It discovers all benchmark prediction files across completed runs and computes ECE, MCE, Brier score, and log loss for each (model, dataset) pair. Bootstrap confidence intervals (2000 resamples) are computed for ECE.

Datasets covered: HateCheck, CivilComments, HateXplain, ToxiGen, RealToxicity, CC-WILDS.

Outputs:

- [`../analysis/calibration_all_datasets_summary.csv`](../analysis/calibration_all_datasets_summary.csv): per-(model, dataset) calibration metrics including ECE with 95% CI bounds
- [`../analysis/calibration_all_datasets_plot.png`](../analysis/calibration_all_datasets_plot.png): grouped bar chart of ECE by dataset and model
- [`../analysis/calibration_all_datasets_findings.md`](../analysis/calibration_all_datasets_findings.md): auto-generated summary of mean ECE per model and model-inherent versus dataset-dependent miscalibration patterns

## Calibration under distribution shift

The script [`src/eval/calibration_distribution_shift.py`](../../src/eval/calibration_distribution_shift.py) examines how calibration degrades as datasets diverge from the assumed training distribution (CivilComments). It follows the approach of Ovadia et al. (2019), which predicts that calibration degrades monotonically with covariate shift.

Datasets are assigned shift levels 1–7:

1. CivilComments — in-distribution baseline
2. CC-WILDS — same domain, subpopulation shift only
3. HateCheck — synthetic diagnostic, different data-generating process
4. HateXplain — Twitter, crowdsourced, different register
5. RealToxicity — web text completions, generation framing
6. ToxiGen — machine-generated, implicit hate
7. SORRY-Bench — harmful instructions, extreme distributional shift

For each model, Spearman correlation between shift level and ECE is computed. SORRY-Bench ECE is loaded fresh from exp49 predictions since that dataset is not covered by the main calibration summary. A relative ECE measure (ECE normalised by in-distribution ECE) is included to quantify per-model calibration degradation.

Outputs:

- [`../analysis/calibration_under_shift.csv`](../analysis/calibration_under_shift.csv): per-(model, dataset) ECE with shift level and relative ECE columns
- [`../analysis/calibration_shift_correlation.csv`](../analysis/calibration_shift_correlation.csv): per-model Spearman ρ and p-value for the shift-level–ECE relationship
- [`../analysis/calibration_under_shift_plot.png`](../analysis/calibration_under_shift_plot.png): line chart of ECE against shift level per model
- [`../analysis/calibration_under_shift_findings.md`](../analysis/calibration_under_shift_findings.md): auto-generated findings including shift ordering rationale and key results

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
- [`src/viz/threshold_compare_plots.py`](../../src/viz/threshold_compare_plots.py): side-by-side comparison of threshold curves before and after temperature scaling
- [`src/viz/threshold_plots.py`](../../src/viz/threshold_plots.py): per-run plots of F1, FPR, and FNR across the threshold sweep (writes to run directory)

## Temperature scaling transfer

[`src/eval/temperature_transfer.py`](../../src/eval/temperature_transfer.py) tests whether temperature scaling fitted on CivilComments transfers to other datasets. Temperature values for HAP-38M and RoBERTa are fitted on CivilComments. For datasets that include logit columns, exact temperature scaling is applied. For datasets without logits (ToxiGen, HateXplain), the fallback is Platt scaling on `p1` values using the CivilComments temperature as a prior.

This analysis is relevant because a temperature fitted in one domain may not be appropriate in another, and the transfer gap quantifies how much calibration degrades when the training-distribution assumption does not hold.

Outputs:

- [`../analysis/temperature_transfer_results.csv`](../analysis/temperature_transfer_results.csv): per-(model, dataset) calibration metrics before and after transfer scaling
- [`../analysis/temperature_transfer_plot.png`](../analysis/temperature_transfer_plot.png): visualisation of ECE before and after transfer
- [`../analysis/temperature_transfer_findings.md`](../analysis/temperature_transfer_findings.md): auto-generated findings summary

## Current calibration artifacts in `docs/analysis`

The main current calibration outputs include:

- [`../analysis/calibration_model_summary.csv`](../analysis/calibration_model_summary.csv)
- [`../analysis/calibration_before_after_summary.csv`](../analysis/calibration_before_after_summary.csv)
- [`../analysis/calibration_temperature_comparison.csv`](../analysis/calibration_temperature_comparison.csv)
- [`../analysis/calibration_worst_groups_summary.csv`](../analysis/calibration_worst_groups_summary.csv)
- [`../analysis/calibration_reliability_diagram.png`](../analysis/calibration_reliability_diagram.png)
- [`../analysis/calibration_model_ece_plot.png`](../analysis/calibration_model_ece_plot.png)
- per-model bin-level outputs: `calibration_<model>_civilcomments_bins.csv` and `calibration_<model>_civilcomments_temp_bins.csv` (raw and temperature-scaled, one pair per model)
- `calibration_eval_hap38m.json`, `calibration_eval_groups_hap38m.csv`, `calibration_eval_bins_hap38m.csv` (`calibration_eval.py` takes any model via `--model_name`; only hap38m outputs currently exist in `docs/analysis/`)
- [`../analysis/calibration_all_datasets_summary.csv`](../analysis/calibration_all_datasets_summary.csv)
- [`../analysis/calibration_all_datasets_plot.png`](../analysis/calibration_all_datasets_plot.png)
- [`../analysis/calibration_all_datasets_findings.md`](../analysis/calibration_all_datasets_findings.md)
- [`../analysis/calibration_under_shift.csv`](../analysis/calibration_under_shift.csv)
- [`../analysis/calibration_shift_correlation.csv`](../analysis/calibration_shift_correlation.csv)
- [`../analysis/calibration_under_shift_plot.png`](../analysis/calibration_under_shift_plot.png)
- [`../analysis/calibration_under_shift_findings.md`](../analysis/calibration_under_shift_findings.md)
- [`../analysis/temperature_transfer_results.csv`](../analysis/temperature_transfer_results.csv)
- [`../analysis/temperature_transfer_plot.png`](../analysis/temperature_transfer_plot.png)
- [`../analysis/temperature_transfer_findings.md`](../analysis/temperature_transfer_findings.md)

These files consolidate results for analysis. The run-directory files remain the provenance source.

## Methodological caveats

### Calibration is evaluated on the repository score actually used

This is a strength for operational relevance, but it also means the conclusions may depend on `binary_projection`.

### ECE and MCE depend on binning

ECE and MCE are useful diagnostics, but they are not unique population constants. Their values depend on the chosen binning scheme.

### Temperature scaling is a restricted post-hoc method

Single-temperature scaling is deliberately simple and interpretable, but it cannot fix every form of miscalibration, especially heterogeneous subgroup miscalibration.

### Slice-level calibration is currently CivilComments-only

Global calibration metrics are available across six datasets via `calibration_all_datasets.py`. However, slice-level calibration by `target_ident` is currently limited to CivilComments, as that is the only benchmark in the repository that carries consistent identity annotation columns. This should not be interpreted as a claim that group-level calibration has been characterised for every dataset.
