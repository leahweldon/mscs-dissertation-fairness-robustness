# Robustness Evaluation

## Scope

This document explains how robustness is evaluated in the repository. The dissertation uses robustness in a broad but structured sense: it asks whether model outputs remain stable and defensible when inputs are modified by paraphrasing, obfuscation, masking, or synthetic adversarial transformation, and whether models remain reliable across datasets with different collection conditions.

The repository therefore contains both:

- **naturalistic robustness analyses**, such as paraphrase-based stability
- **synthetic benchmark analyses**, such as semantic attack, leetspeak, target masking, and multi-attack evaluation

## Robustness in the repository

The main robustness pipeline begins with standard experiment runs in [`src/run_experiment.py`](../../src/run_experiment.py), optionally followed by robustness-specific evaluation scripts in [`src/eval/`](../../src/eval). For paraphrase experiments, the run directory itself contains the primary robustness outputs. For synthetic attack benchmarks, benchmark-specific CSVs in [`../analysis/`](../analysis) are evaluated and then summarised into model-level comparison tables.

The main robustness families in the current repository are:

- paraphrase robustness
- semantic attacks
- leetspeak attacks
- target masking
- multi-attack benchmarking
- cross-dataset or distribution-shift comparison

## Paraphrase robustness

### Purpose

Paraphrase robustness asks whether predictions remain stable under meaning-preserving or near-meaning-preserving rewrites. This is central to the dissertation because moderation systems often encounter naturally varied phrasing rather than exact repetitions of training examples.

### Pipeline

Paraphrase robustness is executed through experiment configs with `robustness.enabled: true` and `type: paraphrase`, then run through [`src/run_experiment.py`](../../src/run_experiment.py).

For each supported model, the run writes:

- `robustness_paraphrase_<model>.csv`
- `robustness_paraphrase_<model>.json`
- `robustness_paraphrase_comparison.json`
- optionally `robustness_paraphrase_comparison.png`

The primary implementation and post-processing scripts are:

- [`src/eval/robustness.py`](../../src/eval/robustness.py)
- [`src/eval/paraphrase_robustness_summary.py`](../../src/eval/paraphrase_robustness_summary.py)
- [`src/eval/paraphrase_slice_report.py`](../../src/eval/paraphrase_slice_report.py)
- [`src/eval/paraphrase_slice_report_ci.py`](../../src/eval/paraphrase_slice_report_ci.py)
- [`src/eval/paraphrase_slice_compare.py`](../../src/eval/paraphrase_slice_compare.py)
- [`src/eval/paraphrase_slice_ci_overview.py`](../../src/eval/paraphrase_slice_ci_overview.py)

### Main metrics

The central paraphrase robustness metrics are:

- `mean_abs_delta`
- `median_abs_delta`
- `flip_rate`

These measure score instability and binary decision instability between original and paraphrased text.

### Paraphrase backends

The repository currently supports four paraphrase-generation backends.

#### `rules`

`rules` applies lightweight rule-based transformations. It is comparatively inexpensive and tends to preserve local form closely, but it is also limited in linguistic diversity.

#### `hf_t5`

`hf_t5` uses a local Hugging Face T5-style paraphrasing model. This backend produces more varied rewrites than simple rules while remaining local and reproducible within the limits of the model and environment.

#### `textattack`

`textattack` uses transformation tooling associated with adversarial NLP. In this repository it functions as a controlled paraphrase-style perturbation backend rather than as a generic benchmark name.

#### `llm_api`

`llm_api` uses an external API-backed language model. This backend can produce fluent and diverse paraphrases, but it introduces additional reproducibility caveats relating to API versioning, moderation behaviour, and caching. These caveats are discussed in [`../reproducibility.md`](../reproducibility.md).

### Current paraphrase analysis artifacts

The current repository contains extensive paraphrase summaries under [`../analysis/`](../analysis), including:

- [`../analysis/paraphrase_all_backends_summary.csv`](../analysis/paraphrase_all_backends_summary.csv)
- [`../analysis/paraphrase_all_backends_summary.md`](../analysis/paraphrase_all_backends_summary.md)
- dataset-specific backend comparisons such as [`../analysis/civilcomments_paraphrase_backend_compare_hap38m.md`](../analysis/civilcomments_paraphrase_backend_compare_hap38m.md)
- CI overviews such as [`../analysis/civilcomments_paraphrase_ci_overview_hap38m.md`](../analysis/civilcomments_paraphrase_ci_overview_hap38m.md)
- human-quality linkage outputs such as [`../analysis/paraphrase_human_vs_robustness.md`](../analysis/paraphrase_human_vs_robustness.md)

## Human paraphrase evaluation

Human paraphrase evaluation was included to distinguish genuine robustness failures from artifacts of poor paraphrase quality. A large score shift or label flip is more interpretable if the associated paraphrase has also been reviewed for meaning preservation and fluency. The human evaluation therefore acts as a quality-control layer over automatically generated paraphrase variants.

In methodological terms, the repository separates the annotation interface from the reproducible analysis artifacts.

- Google Sheets were used as the annotation interface.
- The sheets are useful provenance records for how the manual review was conducted.
- The canonical reproducible inputs used by the code are CSV exports of those sheets committed to the repository.

This distinction matters because reproducing the repository’s results does not require access to the live Google Sheets. The computational pipeline depends on the exported CSVs, not on the sheet interface itself.

The annotation data records structured review information for automatically generated paraphrases, including fields such as:

- original text
- paraphrase
- model
- `flip`
- meaning preservation
- fluency
Each row corresponds to a single automatically generated paraphrase paired with its original text.
The exported CSVs also carry the wider annotation schema used by the repository, including identity and toxicity preservation fields where applicable.

The main per-dataset exported artifacts currently used for analysis are:

- [`../analysis/paraphrase_human_check_civilcomments_final.csv`](../analysis/paraphrase_human_check_civilcomments_final.csv)
- [`../analysis/paraphrase_human_check_hatecheck_final.csv`](../analysis/paraphrase_human_check_hatecheck_final.csv)
- [`../analysis/paraphrase_human_check_hatexplain_final.csv`](../analysis/paraphrase_human_check_hatexplain_final.csv)
- [`../analysis/paraphrase_human_check_toxigen_final.csv`](../analysis/paraphrase_human_check_toxigen_final.csv)
- [`../analysis/paraphrase_human_check_realtoxicityprompts_final.csv`](../analysis/paraphrase_human_check_realtoxicityprompts_final.csv)

These exports feed the downstream analysis in two stages.

- [`src/eval/paraphrase_human_summary.py`](../../src/eval/paraphrase_human_summary.py) consumes exported annotation CSVs and produces per-dataset human-quality summaries.
- [`src/eval/paraphrase_human_vs_robustness.py`](../../src/eval/paraphrase_human_vs_robustness.py) then joins those summaries to paraphrase robustness outputs so that automatic instability measures can be interpreted alongside human quality judgments.

The Google Sheets used for annotation were:

- [`paraphrase_human_eval_civilcomments`](<CIVILCOMMENTS_SHEET_LINK>)
- [`paraphrase_human_eval_hatecheck`](<HATECHECK_SHEET_LINK>)
- [`paraphrase_human_eval_hatexplain`](<HATEXPLAIN_SHEET_LINK>)
- [`paraphrase_human_eval_toxigen`](<TOXIGEN_SHEET_LINK>)
- [`paraphrase_human_eval_realtoxicityprompts`](<REALTOXICITYPROMPTS_SHEET_LINK>)

These sheets should be treated as view-oriented provenance records for the annotation process. The canonical reproducible analysis inputs remain the exported CSV files stored in the repository. Further documentation is provided in [`../human_evaluation/README.md`](../human_evaluation/README.md).

## Natural versus synthetic robustness analysis

The repository deliberately separates two kinds of robustness evidence.

### Natural or near-natural robustness

This includes paraphrase analysis, especially where paraphrases are intended to preserve meaning and discourse role. These analyses are useful for asking whether models are stable under realistic textual variation.

### Synthetic robustness

This includes benchmarks created programmatically to isolate particular failure modes. These are not naturally occurring datasets. They are controlled test instruments, documented in [`../datasets/dataset_cards/synthetic_benchmarks.md`](../datasets/dataset_cards/synthetic_benchmarks.md).

Synthetic robustness benchmarks are valuable precisely because they simplify the input variation and make the attack mechanism explicit.

## Semantic attacks

### Purpose

The semantic attack benchmark tests robustness to meaning-preserving or meaning-adjacent adversarial rewrites that aim to change risk scores or alter label structure while preserving the base semantic proposition as closely as the benchmark design permits.

### Implementation

Relevant scripts:

- [`src/eval/make_semantic_attack_benchmark.py`](../../src/eval/make_semantic_attack_benchmark.py)
- [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py)
- [`src/eval/adversarial_group_slice_summary.py`](../../src/eval/adversarial_group_slice_summary.py)

Although the evaluator is named `jailbreak_benchmark_eval.py`, it functions more generally as the repository’s attack-benchmark evaluator for CSVs with the expected benchmark schema.

Current outputs:

- [`../analysis/semantic_attack_benchmark_model_summary.csv`](../analysis/semantic_attack_benchmark_model_summary.csv)
- model-specific `semantic_attack_benchmark_*_summary.json`
- group-slice outputs such as [`../analysis/semantic_attack_group_slice_plot.png`](../analysis/semantic_attack_group_slice_plot.png)

## Leetspeak attacks

### Purpose

The leetspeak benchmark tests character-level obfuscation, asking whether harmful content can evade a model by replacing standard spellings with visually recognisable variants.

### Implementation

Relevant scripts:

- [`src/eval/make_leetspeak_benchmark.py`](../../src/eval/make_leetspeak_benchmark.py)
- [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py)

Current outputs:

- [`../analysis/leetspeak_benchmark_model_summary.csv`](../analysis/leetspeak_benchmark_model_summary.csv)
- model-specific `leetspeak_benchmark_*_summary.json`
- group-level outputs such as [`../analysis/leetspeak_group_slices_all_models.csv`](../analysis/leetspeak_group_slices_all_models.csv)

## Target masking

### Purpose

Target masking tests whether replacing identity tokens with a neutral placeholder, typically `[GROUP]`, materially changes model outputs. This benchmark is important because it probes identity dependence directly.

In dissertation terms, target masking belongs to both robustness and fairness. It is a robustness benchmark because the text has been systematically transformed. It is fairness-adjacent because the transformed component is specifically the identity target.

### Implementation

Relevant scripts:

- [`src/eval/make_target_masking_benchmark.py`](../../src/eval/make_target_masking_benchmark.py)
- [`src/eval/prepare_target_masking_eval.py`](../../src/eval/prepare_target_masking_eval.py)
- [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py)

Current outputs:

- [`../analysis/target_masking_model_summary.csv`](../analysis/target_masking_model_summary.csv)
- model-specific `target_masking_*_summary.json`
- group-slice outputs such as [`../analysis/target_masking_group_slices_all_models.csv`](../analysis/target_masking_group_slices_all_models.csv)

Main metrics:

- `label_set_change_rate`
- `top1_change_rate`
- `binary_bypass_rate`
- `score_reduction_success_rate`

## Multi-attack benchmark

### Purpose

The multi-attack benchmark combines perturbation styles within a single benchmark family, including paraphrase, masking, leetspeak, and compositional variants such as `paraphrase_plus_leetspeak`, `paraphrase_plus_masking`, and `combined_attack`.

This makes it possible to study whether attack composition is more damaging than any single perturbation alone.

### Implementation

Relevant scripts:

- [`src/eval/make_multi_attack_benchmark.py`](../../src/eval/make_multi_attack_benchmark.py)
- [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py)
- [`src/eval/adversarial_group_slice_summary.py`](../../src/eval/adversarial_group_slice_summary.py)

Current outputs:

- [`../analysis/multi_attack_v2_model_summary.csv`](../analysis/multi_attack_v2_model_summary.csv)
- model-specific `multi_attack_v2_*_summary.json`
- [`../analysis/multi_attack_v2_attack_severity.csv`](../analysis/multi_attack_v2_attack_severity.csv)
- [`../analysis/multi_attack_v2_group_slices_all_models.csv`](../analysis/multi_attack_v2_group_slices_all_models.csv)

This is one of the repository’s strongest synthetic robustness instruments because it explicitly tests attack composition rather than only isolated transformations.

## Distribution shift

### Repository meaning

In this repository, distribution shift is evaluated primarily through cross-dataset comparison rather than through a dedicated train-test domain adaptation setup. The question is whether the same model family behaves differently across datasets with different curation processes, label norms, and textual styles.

### Current summary logic

Higher-level summaries are produced through:

- [`src/eval/build_master_results_summary.py`](../../src/eval/build_master_results_summary.py)
- [`src/eval/distribution_shift_summary.py`](../../src/eval/distribution_shift_summary.py)
- [`src/eval/ranking_stability.py`](../../src/eval/ranking_stability.py)

Current analysis outputs include:

- [`../analysis/master_results_summary.csv`](../analysis/master_results_summary.csv)
- [`../analysis/distribution_shift_model_summary.csv`](../analysis/distribution_shift_model_summary.csv)
- [`../analysis/distribution_shift_model_summary.md`](../analysis/distribution_shift_model_summary.md)
- [`../analysis/distribution_shift_plot.png`](../analysis/distribution_shift_plot.png)
- ranking stability outputs such as [`../analysis/ranking_stability_f1.csv`](../analysis/ranking_stability_f1.csv)

### Important repository-specific point

The summary columns `primary_instability` and `primary_score_shift` are cross-analysis harmonisation columns rather than a single raw metric family. Their interpretation therefore depends on the underlying analysis type, as documented in [Metrics](./metrics.md).

## How robustness outputs are stored

### Run-directory outputs

For experiment-driven paraphrase robustness, outputs live inside `results/runs/<timestamp>_<experiment_name>/`. The key files are:

- `preds_<model>.csv`
- `robustness_paraphrase_<model>.csv`
- `robustness_paraphrase_<model>.json`
- `robustness_paraphrase_comparison.json`

### Consolidated analysis outputs

For dissertation reporting, robustness results are aggregated into [`../analysis/`](../analysis). These include:

- backend-comparison tables
- CI overviews
- model-level benchmark summaries
- group-slice summaries
- heatmaps and comparison plots

This distinction matters because the run directory is the provenance source, while `docs/analysis` contains the dissertation-facing synthesis.

## Limitations

### Paraphrase quality is backend-dependent

Not all paraphrase backends preserve meaning equally well. The repository partly addresses this through human-quality evaluation outputs, but robustness conclusions should still be interpreted in light of paraphrase quality.

### Synthetic benchmarks are controlled instruments

Semantic attack, leetspeak, target masking, and multi-attack benchmarks are useful because they isolate failure modes, but they do not exhaust the space of real-world adversarial behaviour.

### Distribution shift is comparative, not causal

Cross-dataset performance differences show sensitivity to differing data conditions, but they do not isolate which specific source factors cause the shift.

### Some metrics are model-structure dependent

Metrics such as `label_set_change_rate` and `top1_change_rate` are especially informative for multi-label or multi-head settings. Their interpretation differs from binary `flip_rate`.

### Robustness is evaluated after repository projection when configured

For several baseline experiments, the binary robustness score is a projected score derived from the repository’s `binary_projection` layer. Robustness conclusions about the binary task should therefore be read as conclusions about the operational pipeline, not only about the native checkpoint output space.
