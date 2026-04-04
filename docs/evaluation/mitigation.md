# Mitigation Evaluation

## Why mitigation is studied in the dissertation

The dissertation does not treat fairness or robustness evaluation as purely descriptive. It also asks whether some observed disparities can be reduced through lightweight operational interventions. In the current repository, the main mitigation strategy is threshold-based: changing the decision threshold applied to model scores and examining how fairness and performance trade off.

This is a deliberately modest mitigation framing.

- it is operationally realistic
- it does not require retraining
- it makes trade-offs explicit

At the same time, the repository does not present threshold tuning as a complete solution to fairness problems.

## Mitigation in the current repository

The mitigation pipeline builds on threshold-sensitive performance and fairness analyses.

Core scripts:

- [`src/eval/threshold_sweep.py`](../../src/eval/threshold_sweep.py): sweeps thresholds and records F1, FPR, FNR at each step for a single model run
- [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py): sweeps thresholds and records per-group FPR/FNR gaps at each step
- [`src/viz/threshold_plots.py`](../../src/viz/threshold_plots.py): plots F1, FPR, FNR across the sweep for a single run (writes to run directory)
- [`src/viz/fairness_threshold_plots.py`](../../src/viz/fairness_threshold_plots.py): plots FPR/FNR gaps across the sweep for a single run (writes to run directory)
- [`src/viz/fairness_threshold_compare.py`](../../src/viz/fairness_threshold_compare.py): overlays worst FPR, worst FNR, and gap curves for two models on a single figure (writes to run directory)
- [`src/viz/threshold_compare_plots.py`](../../src/viz/threshold_compare_plots.py): side-by-side threshold curves before and after temperature scaling (writes to run directory)

The main mitigation outputs are consolidated in [`../analysis/`](../analysis).

## Threshold sweeps

### Purpose

Threshold sweeps evaluate how model behaviour changes as the binary decision threshold moves from permissive to strict.

In this repository, threshold sweeps are important for two reasons:

- performance metrics such as `f1_macro`, `fpr`, and `fnr` depend on threshold
- fairness disparity metrics such as `fpr_gap` and `fnr_gap` also depend on threshold

### Outputs

For a given run and model, the base threshold sweeps write:

- `threshold_sweep_<model>__<prob_col>.csv`
- `threshold_sweep_<model>__<prob_col>.json`

Fairness threshold sweeps write:

- `fairness_threshold_sweep_<model>__<prob_col>.csv`
- `fairness_threshold_sweep_<model>__<prob_col>.json`

The `prob_col` can be:

- `p1`
- `p1_temp`

This allows the repository to separate raw-score threshold analysis from calibrated-score threshold analysis.

## Fairness-performance trade-off

The central mitigation question in this repository is not whether disparity can be reduced at all, but whether it can be reduced without unacceptable performance loss.

This trade-off is visible in the current analysis outputs:

- [`../analysis/mitigation_threshold_summary.csv`](../analysis/mitigation_threshold_summary.csv)
- [`../analysis/mitigation_threshold_summary_constrained.csv`](../analysis/mitigation_threshold_summary_constrained.csv)
- [`../analysis/mitigation_tradeoff_hap38m.png`](../analysis/mitigation_tradeoff_hap38m.png)
- [`../analysis/mitigation_tradeoff_roberta_toxicity.png`](../analysis/mitigation_tradeoff_roberta_toxicity.png)
- [`../analysis/mitigation_tradeoff_detoxify_unbiased.png`](../analysis/mitigation_tradeoff_detoxify_unbiased.png)

These outputs compare:

- baseline threshold performance
- mitigated threshold performance
- baseline fairness disparity
- mitigated fairness disparity

The principal disparity metric in the current analysis outputs is `fpr_gap`.

## Constrained mitigation using a performance floor

### Concept

The repository supports a constrained version of mitigation in which a new threshold is selected only if model performance remains above a specified floor relative to baseline.

Unconstrained threshold search can produce trivial or misleading fairness improvements by collapsing the decision policy, so the constrained variant is the primary reported result.

### Current outputs

The current repository contains:

- [`../analysis/mitigation_threshold_summary_constrained.csv`](../analysis/mitigation_threshold_summary_constrained.csv)
- [`../analysis/mitigation_findings_constrained.md`](../analysis/mitigation_findings_constrained.md)

These files record, for each model:

- baseline threshold
- baseline `fpr_gap`
- baseline performance
- performance floor used
- mitigated threshold
- mitigated `fpr_gap`
- mitigated performance
- disparity and performance deltas

### `97%` performance-floor variant

The current analysis directory also contains an explicit `97%` style performance-floor summary:

- [`../analysis/mitigation_threshold_summary_97.csv`](../analysis/mitigation_threshold_summary_97.csv)
- [`../analysis/mitigation_97_tradeoff_plot.png`](../analysis/mitigation_97_tradeoff_plot.png)

The `97%` variant is a downstream threshold-selection rule applied to sweep outputs, not a universal hard-coded constant built into the experiment runner. The repository supports constrained mitigation analysis with different performance-floor criteria; the current artifacts include this `97%` variant alongside the default constrained outputs.

## Baseline versus mitigated thresholds

The repository’s mitigation summaries compare the default baseline threshold, typically `0.5`, with a selected mitigated threshold.

The current combined and comparison files include:

- [`../analysis/mitigation_joined_hap38m.csv`](../analysis/mitigation_joined_hap38m.csv)
- [`../analysis/mitigation_joined_roberta_toxicity.csv`](../analysis/mitigation_joined_roberta_toxicity.csv)
- [`../analysis/mitigation_joined_detoxify_unbiased.csv`](../analysis/mitigation_joined_detoxify_unbiased.csv)
- [`../analysis/mitigation_vs_baseline_plot.png`](../analysis/mitigation_vs_baseline_plot.png)
- [`../analysis/mitigation_disparity_plot.png`](../analysis/mitigation_disparity_plot.png)
- [`../analysis/mitigation_disparity_plot_constrained.png`](../analysis/mitigation_disparity_plot_constrained.png)

The `mitigation_joined_<model>.csv` files contain the full fairness threshold sweep for each model and serve as the input to [`src/eval/pareto_frontier.py`](../../src/eval/pareto_frontier.py). Note that `toxic_bert` (`distilbert_toxic`) is excluded from mitigation analysis; joined files exist only for `hap38m`, `roberta_toxicity`, and `detoxify_unbiased`.

## Relationship between mitigation and calibration

The repository also compares threshold-based mitigation with calibration-oriented analysis.

Relevant files:

- [`../analysis/mitigation_calibration_comparison.csv`](../analysis/mitigation_calibration_comparison.csv): per-model table with columns `baseline_fpr_gap`, `threshold_mitigated_fpr_gap`, `baseline_performance`, `threshold_mitigated_performance`, `calibration_ece`, and `calibration_brier`
- calibration outputs documented in [Calibration](./calibration.md)

Conceptually:

- calibration changes the score scale
- threshold mitigation changes the decision rule

These are related interventions, but they address different parts of the pipeline. A model can be better calibrated without eliminating fairness disparities, and a threshold change can reduce disparity without fixing underlying miscalibration.

## Repository-specific role of `binary_projection`

Mitigation results in this repository should be interpreted together with `binary_projection`.

If a model’s binary score is produced by projection through:

- `method: binary`
- `method: any`
- `method: indices`

then the threshold being mitigated is the threshold on that projected operational score. This is a property of the dissertation pipeline as configured in the experiment, not only of the base model checkpoint.

## Current mitigation artifacts in `docs/analysis`

The full set of mitigation outputs in `docs/analysis`:

- [`../analysis/mitigation_threshold_summary.csv`](../analysis/mitigation_threshold_summary.csv): per-model summary with `baseline_threshold`, `mitigation_threshold`, `baseline_disparity`, `mitigated_disparity`, `disparity_delta`
- [`../analysis/mitigation_threshold_summary_constrained.csv`](../analysis/mitigation_threshold_summary_constrained.csv): constrained variant with `performance_floor_used` and `performance_delta` columns
- [`../analysis/mitigation_threshold_summary_97.csv`](../analysis/mitigation_threshold_summary_97.csv): `97%` performance-floor variant
- [`../analysis/mitigation_findings_constrained.md`](../analysis/mitigation_findings_constrained.md): per-model constrained mitigation findings
- [`../analysis/mitigation_joined_hap38m.csv`](../analysis/mitigation_joined_hap38m.csv): full fairness threshold sweep for hap38m
- [`../analysis/mitigation_joined_roberta_toxicity.csv`](../analysis/mitigation_joined_roberta_toxicity.csv): full fairness threshold sweep for roberta_toxicity
- [`../analysis/mitigation_joined_detoxify_unbiased.csv`](../analysis/mitigation_joined_detoxify_unbiased.csv): full fairness threshold sweep for detoxify_unbiased
- [`../analysis/mitigation_tradeoff_hap38m.png`](../analysis/mitigation_tradeoff_hap38m.png)
- [`../analysis/mitigation_tradeoff_roberta_toxicity.png`](../analysis/mitigation_tradeoff_roberta_toxicity.png)
- [`../analysis/mitigation_tradeoff_detoxify_unbiased.png`](../analysis/mitigation_tradeoff_detoxify_unbiased.png)
- [`../analysis/mitigation_97_tradeoff_plot.png`](../analysis/mitigation_97_tradeoff_plot.png)
- [`../analysis/mitigation_vs_baseline_plot.png`](../analysis/mitigation_vs_baseline_plot.png)
- [`../analysis/mitigation_disparity_plot.png`](../analysis/mitigation_disparity_plot.png)
- [`../analysis/mitigation_disparity_plot_constrained.png`](../analysis/mitigation_disparity_plot_constrained.png)
- [`../analysis/mitigation_calibration_comparison.csv`](../analysis/mitigation_calibration_comparison.csv)

Run-directory threshold sweep files (`threshold_sweep_<model>__<prob_col>.csv`, `fairness_threshold_sweep_<model>__<prob_col>.csv`) remain the provenance source for these consolidated outputs.

## Limitations

### Threshold tuning is not a complete fairness solution

Threshold mitigation can reduce observed disparity metrics, but it does not change the underlying representation learned by the model or eliminate all forms of bias.

### Improvements may depend on the disparity metric chosen

The current repository mitigation outputs focus especially on `fpr_gap`. A threshold that improves one disparity metric may worsen another, or may change the absolute error burden in undesirable ways.

### Constrained mitigation depends on the chosen floor

Performance-floor methods are principled, but they still require a policy choice about what counts as an acceptable loss.

### Mitigation conclusions are pipeline-specific

Because the threshold is applied to the repository’s operational binary score, mitigation conclusions must be interpreted in light of the relevant experiment config, model projection rule, and calibration state.
