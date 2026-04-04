# Evaluation Documentation

## Index

- [Metrics](./metrics.md)
- [Fairness](./fairness.md)
- [Robustness](./robustness.md)
- [Calibration](./calibration.md)
- [Mitigation](./mitigation.md)
- [Statistical Testing](./statistical_testing.md)
- [Multiple Comparison Correction](./multiple_comparisons.md)

## What evaluation means in this repository

In this repository, evaluation is not a single post-inference score. It is a staged process that connects dataset loading, model inference, repository-level score projection, aggregate metrics, slice-level diagnostics, and downstream analysis artifacts. The dissertation therefore uses the term evaluation in a broader methodological sense: it includes both standard predictive assessment and targeted stress-testing of model behaviour under fairness, robustness, calibration, and mitigation lenses.

At the core of the pipeline, datasets are loaded through repository-specific loaders in [`src/data/loaders/`](../../src/data/loaders), models are executed through the Hugging Face wrapper in [`src/models/hf_classifier.py`](../../src/models/hf_classifier.py), and experiments are orchestrated through [`src/run_experiment.py`](../../src/run_experiment.py). Predictions are written to run directories under `results/runs/`, and downstream scripts in [`src/eval/`](../../src/eval) and [`src/viz/`](../../src/viz) convert those run artifacts into the summaries and figures stored under [`docs/analysis/`](../analysis).

## Evaluation pipeline

The repository’s evaluation workflow has five main stages.

1. **Dataset operationalisation**  
   Dataset loaders define which text, label, and metadata fields are used in the project. This includes project-specific metadata such as `target_ident` and `group_mention` when available or derivable.

2. **Model scoring**  
   Models produce native score vectors through [`src/models/hf_classifier.py`](../../src/models/hf_classifier.py). These scores may correspond to binary softmax outputs, multiclass outputs, or multi-label sigmoid outputs depending on the underlying model.

3. **Repository-level binary projection**  
   When a dissertation analysis is framed as binary risk detection, the repository may project native model outputs into a single binary risk probability using [`src/eval/projection.py`](../../src/eval/projection.py). This is controlled by `binary_projection` in experiment configs and is therefore a repository design choice rather than an intrinsic property of every model.

4. **Primary metric computation**  
   Aggregate predictive metrics are computed from saved predictions. For binary tasks this is handled by [`src/eval/metrics.py`](../../src/eval/metrics.py); for multiclass tasks by [`src/eval/metrics_multiclass.py`](../../src/eval/metrics_multiclass.py). Slice reports, calibration summaries, threshold sweeps, and robustness summaries are then computed from the same saved run artifacts.

5. **Downstream dissertation analysis**  
   Secondary analyses aggregate multiple runs or benchmark outputs into consolidated tables and figures. Examples include:
   - [`../analysis/master_results_summary.csv`](../analysis/master_results_summary.csv)
   - [`../analysis/distribution_shift_model_summary.csv`](../analysis/distribution_shift_model_summary.csv)
   - [`../analysis/calibration_model_summary.csv`](../analysis/calibration_model_summary.csv)
   - [`../analysis/mitigation_threshold_summary_constrained.csv`](../analysis/mitigation_threshold_summary_constrained.csv)

## Aggregate evaluation and slice-level evaluation

The repository distinguishes between two broad levels of assessment.

### Aggregate evaluation

Aggregate evaluation asks how well a model performs over the full evaluation set. In practice, these results are usually written to:

- `metrics_<model>.json`
- `model_comparison.json`
- `model_comparison.png`

Aggregate metrics are necessary for comparing baseline predictive performance, but they are insufficient for the dissertation’s research questions because they can mask subgroup disparities, directional bias, instability under perturbation, and calibration failure.

### Slice-level evaluation

Slice-level evaluation asks how behaviour changes for subsets of the data defined by a metadata variable. In this repository, the most important slicing variables are:

- `target_ident`
- `group_mention`
- `functionality`

Slice summaries are produced by scripts such as:

- [`src/eval/slice_report.py`](../../src/eval/slice_report.py)
- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py)
- [`src/eval/paraphrase_slice_report.py`](../../src/eval/paraphrase_slice_report.py)
- [`src/eval/paraphrase_slice_report_ci.py`](../../src/eval/paraphrase_slice_report_ci.py)

These slice-level results are central to the fairness and robustness analyses in the dissertation.

## Main evaluation dimensions in the dissertation

The repository evaluates models across the following linked dimensions.

### Fairness

Fairness is studied through subgroup slice metrics, counterfactual identity swap tests, intersectional swap tests, overrefusal benchmarking, and threshold-based disparity analysis. The central repository variables here are `target_ident` and `group_mention`.

See: [Fairness](./fairness.md)

### Robustness

Robustness is studied through paraphrase perturbations, semantic attacks, character-level obfuscation, target masking, and compositional multi-attack benchmarks. The dissertation treats robustness as both natural instability under rewriting and synthetic vulnerability under controlled attacks.

See: [Robustness](./robustness.md)

### Identity dependence

Identity dependence is not a completely separate pipeline stage, but a recurring analytic theme. In this repository it is examined especially through target masking and swap-based fairness analyses. These tests ask whether risk predictions depend excessively on overt identity tokens.

See: [Fairness](./fairness.md) and [Robustness](./robustness.md)

### Distribution shift

Distribution shift is operationalised through cross-dataset comparisons and through the aggregation of robustness summaries across datasets. The current repository-level summaries are consolidated in:

- [`../analysis/master_results_summary.csv`](../analysis/master_results_summary.csv)
- [`../analysis/distribution_shift_model_summary.csv`](../analysis/distribution_shift_model_summary.csv)

### Calibration

Calibration analysis examines whether predicted probabilities correspond to empirical outcome frequencies. In this repository, calibration is analysed primarily on CivilComments, including slice-level calibration by `target_ident`.

See: [Calibration](./calibration.md)

### Mitigation

Mitigation is studied through threshold sweeps and constrained threshold selection, with explicit attention to fairness-performance trade-offs. In this repository, mitigation is a post-hoc decision-policy analysis rather than a retraining method.

See: [Mitigation](./mitigation.md)

### Statistical methodology

Inferential statistics are applied across multiple evaluation dimensions. Bootstrap confidence intervals (B = 2000) are used for paraphrase robustness and swap test group statistics. Permutation tests (P = 5000) are used for swap test directional gap significance. Post-hoc power analysis is conducted for the swap test, paraphrase robustness, and calibration group comparisons. Benjamini-Hochberg FDR correction is applied to swap test p-values across all 40 model–group comparisons.

See: [Statistical Testing](./statistical_testing.md) and [Multiple Comparison Correction](./multiple_comparisons.md)

## Relationship to the rest of the documentation

The evaluation documentation in this folder should be read together with:

- [`../datasets/README.md`](../datasets/README.md) for dataset operationalisation and slice-variable provenance
- [`../models/README.md`](../models/README.md) for model semantics and `binary_projection`
- [`../experiments/README.md`](../experiments/README.md) for experiment-specific configurations
- [`../experiment_overview.md`](../experiment_overview.md) for the dissertation’s experiment grid
- [`../reproducibility.md`](../reproducibility.md) for environment and run-level provenance

## Relationship to current analysis artifacts

The documentation in this folder is intentionally aligned with the analysis artifacts currently present under [`../analysis/`](../analysis/). In this repository, the primary analysis outputs are not limited to run directories. Many of the interpretable tables and figures are consolidated into analysis summaries such as:

- [`../analysis/final_findings_summary.md`](../analysis/final_findings_summary.md)
- [`../analysis/final_results_table.csv`](../analysis/final_results_table.csv)
- [`../analysis/model_overall_comparison.csv`](../analysis/model_overall_comparison.csv)
- [`../analysis/master_results_summary.md`](../analysis/master_results_summary.md)

Where a concept in this folder refers to repository behaviour, it should be interpreted against those generated outputs rather than against generic machine-learning conventions alone.
