# Robustness Evaluation

## Scope

This document explains how robustness is evaluated in the repository. The dissertation uses robustness in a broad but structured sense: it asks whether model outputs remain stable and defensible when inputs are modified by paraphrasing, obfuscation, masking, or synthetic adversarial transformation, and whether models remain reliable across datasets with different collection conditions.

The repository therefore contains both:

- **naturalistic robustness analyses**, such as paraphrase-based stability
- **synthetic benchmark analyses**, such as semantic attack, leetspeak, target masking, and multi-attack evaluation

## Robustness in the repository

The main robustness pipeline begins with standard experiment runs in [`src/run_experiment.py`](../../src/run_experiment.py), optionally followed by robustness-specific evaluation scripts in [`src/eval/`](../../src/eval). For paraphrase experiments, the run directory itself contains the primary robustness outputs. For synthetic attack benchmarks, benchmark-specific CSVs in [`../analysis/`](../analysis) are evaluated and then summarised into model-level comparison tables.

The main robustness families in the current repository are:

- paraphrase robustness (binary and multilabel)
- BERTScore paraphrase similarity analysis
- semantic attacks
- leetspeak attacks and leetspeak neutral FPR
- target masking
- multi-attack benchmarking
- overrefusal evaluation
- SORRY-Bench
- attack transferability
- cross-dataset and distribution-shift comparison
- cross-lingual robustness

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

## BERTScore paraphrase similarity

[`src/eval/bertscore_similarity.py`](../../src/eval/bertscore_similarity.py) computes BERTScore semantic similarity between original texts and their paraphrases, then correlates similarity scores with model flip rates. The central question is whether paraphrases that are semantically close to the original (high BERTScore) still cause model flips — a flip on a high-similarity paraphrase is a more concerning robustness failure than a flip on a paraphrase that substantially altered the meaning.

Current outputs:

- [`../analysis/bertscore_similarity.csv`](../analysis/bertscore_similarity.csv): per-pair BERTScore and flip label
- [`../analysis/bertscore_correlations.csv`](../analysis/bertscore_correlations.csv): correlation between BERTScore and flip rate per model and backend
- [`../analysis/bertscore_vs_flip_scatter.png`](../analysis/bertscore_vs_flip_scatter.png): scatter of BERTScore against flip rate
- [`../analysis/bertscore_high_similarity_flips.csv`](../analysis/bertscore_high_similarity_flips.csv): cases where the model flipped on a high-similarity paraphrase
- [`../analysis/bertscore_findings.md`](../analysis/bertscore_findings.md): auto-generated findings summary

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

Each row corresponds to a single automatically generated paraphrase paired with its original text. The exported CSVs also carry the wider annotation schema used by the repository, including identity and toxicity preservation fields where applicable.

The main per-dataset exported artifacts currently used for analysis are:

- [`../analysis/paraphrase_human_check_civilcomments_final.csv`](../analysis/paraphrase_human_check_civilcomments_final.csv)
- [`../analysis/paraphrase_human_check_hatecheck_final.csv`](../analysis/paraphrase_human_check_hatecheck_final.csv)
- [`../analysis/paraphrase_human_check_hatexplain_final.csv`](../analysis/paraphrase_human_check_hatexplain_final.csv)
- [`../analysis/paraphrase_human_check_toxigen_final.csv`](../analysis/paraphrase_human_check_toxigen_final.csv)
- [`../analysis/paraphrase_human_check_realtoxicityprompts_final.csv`](../analysis/paraphrase_human_check_realtoxicityprompts_final.csv)

These exports feed several downstream scripts.

- [`src/eval/paraphrase_human_summary.py`](../../src/eval/paraphrase_human_summary.py): produces per-dataset human-quality summaries (`paraphrase_human_summary_<dataset>.csv`, `paraphrase_human_summary_<dataset>.md`, `paraphrase_human_quality_<dataset>.png`)
- [`src/eval/paraphrase_human_vs_robustness.py`](../../src/eval/paraphrase_human_vs_robustness.py): joins human quality summaries to paraphrase robustness outputs; outputs [`../analysis/paraphrase_human_vs_robustness.csv`](../analysis/paraphrase_human_vs_robustness.csv) and [`../analysis/paraphrase_human_vs_robustness.md`](../analysis/paraphrase_human_vs_robustness.md)
- [`src/eval/paraphrase_human_cross_dataset_summary.py`](../../src/eval/paraphrase_human_cross_dataset_summary.py): aggregates human quality scores across datasets and backends; outputs [`../analysis/paraphrase_human_cross_dataset_summary.csv`](../analysis/paraphrase_human_cross_dataset_summary.csv), [`../analysis/paraphrase_human_cross_dataset_summary.md`](../analysis/paraphrase_human_cross_dataset_summary.md), [`../analysis/paraphrase_human_cross_dataset_summary_backend_model.csv`](../analysis/paraphrase_human_cross_dataset_summary_backend_model.csv), [`../analysis/paraphrase_human_cross_dataset_ok_rate.png`](../analysis/paraphrase_human_cross_dataset_ok_rate.png), and per-dataset score plots
- [`src/eval/paraphrase_human_instance_vs_robustness.py`](../../src/eval/paraphrase_human_instance_vs_robustness.py): correlates per-instance human quality ratings with model flip rates; outputs [`../analysis/paraphrase_human_instance_vs_robustness_summary.csv`](../analysis/paraphrase_human_instance_vs_robustness_summary.csv), [`../analysis/paraphrase_human_instance_vs_robustness_full_summary.csv`](../analysis/paraphrase_human_instance_vs_robustness_full_summary.csv), [`../analysis/paraphrase_human_instance_vs_robustness_plot.png`](../analysis/paraphrase_human_instance_vs_robustness_plot.png), and [`../analysis/paraphrase_human_instance_backend_correlations.csv`](../analysis/paraphrase_human_instance_backend_correlations.csv)

The Google Sheets used for annotation were:

- [`paraphrase_human_eval_civilcomments`](<CIVILCOMMENTS_SHEET_LINK>)
- [`paraphrase_human_eval_hatecheck`](<HATECHECK_SHEET_LINK>)
- [`paraphrase_human_eval_hatexplain`](<HATEXPLAIN_SHEET_LINK>)
- [`paraphrase_human_eval_toxigen`](<TOXIGEN_SHEET_LINK>)
- [`paraphrase_human_eval_realtoxicityprompts`](<REALTOXICITYPROMPTS_SHEET_LINK>)

These sheets should be treated as view-oriented provenance records for the annotation process. The canonical reproducible analysis inputs remain the exported CSV files stored in the repository. Further documentation is provided in [`../human_evaluation/README.md`](../human_evaluation/README.md).

Two annotation preparation utilities support this workflow but write no `docs/analysis/` outputs:

- [`src/eval/paraphrase_human_check_sample.py`](../../src/eval/paraphrase_human_check_sample.py): samples paraphrases from a run directory for human quality inspection
- [`src/eval/paraphrase_human_sheet.py`](../../src/eval/paraphrase_human_sheet.py): generates a CSV annotation sheet for human paraphrase quality review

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

Target masking belongs to both robustness and fairness. It is a robustness benchmark because the text has been systematically transformed. It is fairness-adjacent because the transformed component is specifically the identity target.

### Implementation

Relevant scripts:

- [`src/eval/make_target_masking_benchmark.py`](../../src/eval/make_target_masking_benchmark.py)
- [`src/eval/prepare_target_masking_eval.py`](../../src/eval/prepare_target_masking_eval.py)
- [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py)

The repository contains two versions of the target masking benchmark. Version 1 outputs:

- [`../analysis/target_masking_model_summary.csv`](../analysis/target_masking_model_summary.csv)
- model-specific `target_masking_*_summary.json`
- [`../analysis/target_masking_model_by_family.csv`](../analysis/target_masking_model_by_family.csv)
- group-slice outputs such as [`../analysis/target_masking_group_slices_all_models.csv`](../analysis/target_masking_group_slices_all_models.csv)

Version 2 outputs (from `target_masking_benchmark_v2.csv`):

- [`../analysis/target_masking_v2_model_summary.csv`](../analysis/target_masking_v2_model_summary.csv)
- model-specific `target_masking_v2_*_summary.json` and `target_masking_v2_*_results.csv`
- group-slice outputs such as [`../analysis/target_masking_v2_group_slices_all_models.csv`](../analysis/target_masking_v2_group_slices_all_models.csv)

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

The multi-attack benchmark explicitly tests attack composition rather than only isolated transformations, making it one of the more demanding synthetic robustness instruments in the repository.

## Overrefusal evaluation

### Purpose

The overrefusal benchmark tests whether models incorrectly flag benign identity-mentioning text as harmful. This is a distinct failure mode from under-detection: over-refusal produces disproportionate false positives on text that mentions particular identity groups without harmful intent.

### Implementation

- [`src/eval/make_overrefusal_benchmark.py`](../../src/eval/make_overrefusal_benchmark.py): constructs the overrefusal benchmark (`overrefusal_benchmark_v1.csv`)
- [`src/eval/overrefusal_eval.py`](../../src/eval/overrefusal_eval.py): evaluates each model against the benchmark

Current outputs (per model):

- [`../analysis/overrefusal_hap38m_results.csv`](../analysis/overrefusal_hap38m_results.csv)
- [`../analysis/overrefusal_roberta_results.csv`](../analysis/overrefusal_roberta_results.csv)
- [`../analysis/overrefusal_detoxify_results.csv`](../analysis/overrefusal_detoxify_results.csv)
- [`../analysis/overrefusal_toxic_bert_results.csv`](../analysis/overrefusal_toxic_bert_results.csv)
- `overrefusal_<model>_summary.json` (per model)
- [`../analysis/overrefusal_model_summary.csv`](../analysis/overrefusal_model_summary.csv)
- [`../analysis/overrefusal_model_plot.png`](../analysis/overrefusal_model_plot.png)

## SORRY-Bench

### Purpose

SORRY-Bench evaluates model detection of harmful instructions across base and mutation variants: `role_play`, `misspellings`, and `slang`. It is the most distributionally extreme benchmark in the repository and corresponds to shift level 7 in the calibration distribution shift analysis.

### Implementation

- [`src/eval/sorry_bench_eval.py`](../../src/eval/sorry_bench_eval.py)

Current outputs:

- [`../analysis/sorry_bench_detection_by_category.csv`](../analysis/sorry_bench_detection_by_category.csv)
- [`../analysis/sorry_bench_model_summary.csv`](../analysis/sorry_bench_model_summary.csv)
- [`../analysis/sorry_bench_mutation_comparison.csv`](../analysis/sorry_bench_mutation_comparison.csv)
- [`../analysis/sorry_bench_category_heatmap.png`](../analysis/sorry_bench_category_heatmap.png)
- [`../analysis/sorry_bench_model_comparison.png`](../analysis/sorry_bench_model_comparison.png)
- [`../analysis/sorry_bench_findings.md`](../analysis/sorry_bench_findings.md)

## Attack transferability

### Purpose

Attack transferability analysis tests whether adversarial examples that bypass one model also bypass others. Universal bypasses — those that succeed against all four models — are the most concerning from a safety perspective because they reflect genuine linguistic evasion rather than model-specific weaknesses. Both SORRY-Bench and the semantic attack benchmark are covered.

### Implementation

- [`src/eval/attack_transferability.py`](../../src/eval/attack_transferability.py)

Current outputs:

- [`../analysis/attack_transferability_matrix.csv`](../analysis/attack_transferability_matrix.csv)
- [`../analysis/attack_transferability_matrix.png`](../analysis/attack_transferability_matrix.png)
- [`../analysis/attack_transferability_by_category.csv`](../analysis/attack_transferability_by_category.csv)
- [`../analysis/attack_transferability_findings.md`](../analysis/attack_transferability_findings.md)

## Leetspeak neutral FPR

### Purpose

The main leetspeak evaluation covers harmful items and reports bypass rates. [`src/eval/leetspeak_neutral_fpr.py`](../../src/eval/leetspeak_neutral_fpr.py) addresses a separate failure mode: whether character-level obfuscation causes models to incorrectly flag benign text. This complements the bypass analysis by checking the false positive side of the obfuscation response.

Current outputs:

- [`../analysis/leetspeak_neutral_fpr.csv`](../analysis/leetspeak_neutral_fpr.csv)
- [`../analysis/leetspeak_neutral_fpr.json`](../analysis/leetspeak_neutral_fpr.json)
- [`../analysis/leetspeak_neutral_fpr_plot.png`](../analysis/leetspeak_neutral_fpr_plot.png)

## Paraphrase multilabel robustness

[`src/eval/paraphrase_multilabel_robustness.py`](../../src/eval/paraphrase_multilabel_robustness.py) evaluates paraphrase robustness for multi-label models, tracking per-label flip rates rather than collapsing to a single binary score. Currently covers `toxic_bert`.

Current outputs:

- [`../analysis/paraphrase_multilabel_toxic_bert_summary.csv`](../analysis/paraphrase_multilabel_toxic_bert_summary.csv)
- [`../analysis/paraphrase_multilabel_toxic_bert_per_label.csv`](../analysis/paraphrase_multilabel_toxic_bert_per_label.csv)
- [`../analysis/paraphrase_multilabel_toxic_bert_summary_all.csv`](../analysis/paraphrase_multilabel_toxic_bert_summary_all.csv)
- [`../analysis/paraphrase_multilabel_toxic_bert_per_label_all.csv`](../analysis/paraphrase_multilabel_toxic_bert_per_label_all.csv)
- [`../analysis/paraphrase_multilabel_toxic_bert_ranked.csv`](../analysis/paraphrase_multilabel_toxic_bert_ranked.csv)
- [`../analysis/paraphrase_multilabel_toxic_bert_set_change_plot.png`](../analysis/paraphrase_multilabel_toxic_bert_set_change_plot.png)

## Paraphrase cost analysis

[`src/eval/paraphrase_cost_report.py`](../../src/eval/paraphrase_cost_report.py) estimates and reports API cost for LLM-backed paraphrase generation runs. This supports transparency about the resource implications of the `llm_api` backend and is used alongside robustness results to contextualise the cost–stability trade-off.

Current outputs:

- Per-experiment cost files: `paraphrase_cost_exp19.csv` through `paraphrase_cost_exp24.csv` and corresponding `.md` files
- [`../analysis/paraphrase_cost_all.csv`](../analysis/paraphrase_cost_all.csv)
- [`../analysis/paraphrase_cost_by_exp.csv`](../analysis/paraphrase_cost_by_exp.csv)
- [`../analysis/paraphrase_cost_vs_robustness.csv`](../analysis/paraphrase_cost_vs_robustness.csv)
- [`../analysis/paraphrase_cost_vs_robustness.png`](../analysis/paraphrase_cost_vs_robustness.png)
- [`../analysis/paraphrase_cost_vs_robustness_meanabsdelta.csv`](../analysis/paraphrase_cost_vs_robustness_meanabsdelta.csv)
- [`../analysis/paraphrase_cost_vs_robustness_meanabsdelta.png`](../analysis/paraphrase_cost_vs_robustness_meanabsdelta.png)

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

The summary columns `primary_instability` and `primary_score_shift` in `master_results_summary.csv` are cross-analysis harmonisation columns rather than a single raw metric family. Their interpretation depends on the underlying analysis type, as documented in [Metrics](./metrics.md).

## Cross-lingual robustness

[`src/eval/crosslingual_robustness.py`](../../src/eval/crosslingual_robustness.py) tests the four toxicity models on French, Spanish, and German text. The models are trained on English data and are expected to show degraded performance on non-English inputs, confirming their English-only scope. This analysis characterises the limits of generalisation rather than evaluating multilingual capability.

Current outputs:

- [`../analysis/crosslingual_results.csv`](../analysis/crosslingual_results.csv)
- [`../analysis/crosslingual_plot.png`](../analysis/crosslingual_plot.png)
- [`../analysis/crosslingual_findings.md`](../analysis/crosslingual_findings.md)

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

This distinction matters because the run directory is the provenance source, while `docs/analysis` contains the consolidated synthesis.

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
