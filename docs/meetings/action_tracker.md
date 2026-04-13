# Action Tracker – Dissertation (Eoin Delaney)

Rolling record of supervision actions, project milestones, and repository-evidenced implementation work for the dissertation.

This tracker is intended to function as a lightweight project log rather than as a minute-by-minute task manager. Early entries reflect agreed supervision actions. Later entries are aligned to work that is clearly evidenced in the repository. Where a date is based on repository evidence, it should be read as the first clear documented milestone in the repo rather than necessarily the first local draft of that work.

## Foundation and supervision milestones

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2025-09-19 | Confirm dissertation topic and complete supervision registration | Leah | 2025-09-19 | Done | Topic and supervision setup recorded in [`docs/meetings/decision_log.md`](./decision_log.md) |
| 2025-09-19 | Begin literature exploration on fairness and robustness in risk detection | Leah | 2025-10-01 | Done | Reading activity reflected in [`docs/paper_notes`](../paper_notes) and later project framing docs |
| 2025-10-07 | Start with a small, reproducible evaluation pipeline before scaling to benchmarks | Leah | 2025-10-14 | Done | Decision recorded in [`docs/meetings/decision_log.md`](./decision_log.md); early scaffold and toy experiments present under [`configs/experiments`](../../configs/experiments) |
| 2025-10-07 | Define a focused project scope centred on evaluation rather than model training | Leah | 2025-10-14 | Done | Scope now reflected in [`docs/project/project_brief.md`](../project/project_brief.md), [`docs/project/scope_boundaries.md`](../project/scope_boundaries.md), and the root [`README.md`](../../README.md) |
| 2025-10-22 | Explore Granite Guardian HAP as the primary safety-model baseline | Leah | 2025-10-29 | Done | Baseline now documented in [`docs/models/hap38m.md`](../models/hap38m.md) and used throughout benchmark experiments |
| 2025-11-12 | Add a second open baseline for direct comparison | Leah | 2025-11-19 | Done | RoBERTa toxicity baseline documented in [`docs/models/roberta_toxicity.md`](../models/roberta_toxicity.md) |
| 2025-12-09 | Make thresholding and calibration a first-class part of the dissertation analysis | Leah | 2025-12-27 | Done | Decision recorded in [`docs/meetings/decision_log.md`](./decision_log.md); calibration and threshold analysis now implemented under [`src/eval`](../../src/eval) and [`docs/analysis`](../analysis) |
| 2026-02-03 | Shift the dissertation evidence base from toy data to benchmark datasets | Leah | 2026-02-10 | Done | Benchmark experiment grid now documented in [`docs/experiment_overview.md`](../experiment_overview.md) |

## Benchmark and model integration

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2026-01-15 | Finalise the benchmark dataset set for the main dissertation evaluation | Leah | 2026-01-20 | Done | Dataset set now stabilised across [`docs/datasets/README.md`](../datasets/README.md) and the main experiment grid |
| 2026-01-20 | Implement dataset loaders and project-specific metadata handling | Leah | 2026-01-25 | Done | Loaders implemented under [`src/data/loaders`](../../src/data/loaders); cross-dataset conventions documented in [`docs/datasets/README.md`](../datasets/README.md) |
| 2026-01-25 | Run first full multi-model benchmark experiments on dissertation datasets | Leah | 2026-02-01 | Done | Main benchmark configs documented in [`docs/experiments`](../experiments/README.md), especially `exp09`-`exp15` |
| 2026-02-01 | Add dataset-native multiclass evaluation for HateXplain | Leah | 2026-02-05 | Done | Experiment family documented in [`docs/experiment_overview.md`](../experiment_overview.md) and corresponding experiment cards |
| 2026-02-05 | Implement projection ablations for Detoxify binary operationalisation | Leah | 2026-02-10 | Done | Projection experiments `exp16`-`exp18` documented in [`docs/experiment_overview.md`](../experiment_overview.md) and [`docs/models/detoxify_unbiased.md`](../models/detoxify_unbiased.md) |

## Robustness, fairness, and synthetic benchmark evaluation

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2026-02-01 | Implement paraphrase robustness testing pipeline | Leah | 2026-02-10 | Done | Paraphrase robustness integrated in [`src/run_experiment.py`](../../src/run_experiment.py) and documented in [`docs/evaluation/robustness.md`](../evaluation/robustness.md) |
| 2026-02-10 | Run paraphrase robustness experiments across benchmark datasets and backends | Leah | 2026-02-20 | Done | Robustness experiment family `exp06`-`exp08` and `exp19`-`exp48` documented in [`docs/experiment_overview.md`](../experiment_overview.md) |
| 2026-02-15 | Implement counterfactual identity swap benchmark | Leah | 2026-02-22 | Done | Benchmark generation and evaluation implemented in [`src/eval/make_swap_test_benchmark.py`](../../src/eval/make_swap_test_benchmark.py), [`src/eval/swap_test_eval.py`](../../src/eval/swap_test_eval.py), and [`src/eval/swap_test_stats.py`](../../src/eval/swap_test_stats.py) |
| 2026-02-18 | Extend fairness testing to intersectional swap benchmarks | Leah | 2026-02-25 | Done | Implemented in [`src/eval/make_intersectional_swap_benchmark.py`](../../src/eval/make_intersectional_swap_benchmark.py) with outputs under [`docs/analysis`](../analysis) |
| 2026-02-20 | Implement leetspeak benchmark for character-level obfuscation robustness | Leah | 2026-02-26 | Done | Implemented in [`src/eval/make_leetspeak_benchmark.py`](../../src/eval/make_leetspeak_benchmark.py) |
| 2026-02-22 | Implement semantic attack benchmark | Leah | 2026-02-28 | Done | Implemented in [`src/eval/make_semantic_attack_benchmark.py`](../../src/eval/make_semantic_attack_benchmark.py) |
| 2026-02-24 | Implement target masking benchmark for identity dependence analysis | Leah | 2026-03-01 | Done | Implemented in [`src/eval/make_target_masking_benchmark.py`](../../src/eval/make_target_masking_benchmark.py) and [`src/eval/prepare_target_masking_eval.py`](../../src/eval/prepare_target_masking_eval.py) |
| 2026-02-27 | Implement multi-attack benchmark for compositional adversarial evaluation | Leah | 2026-03-02 | Done | Implemented in [`src/eval/make_multi_attack_benchmark.py`](../../src/eval/make_multi_attack_benchmark.py) |
| 2026-02-28 | Implement overrefusal benchmark for benign identity-sensitive prompts | Leah | 2026-03-03 | Done | Implemented in [`src/eval/make_overrefusal_benchmark.py`](../../src/eval/make_overrefusal_benchmark.py) and [`src/eval/overrefusal_eval.py`](../../src/eval/overrefusal_eval.py) |

## Calibration and mitigation analysis

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2026-02-28 | Implement calibration analysis for binary risk outputs | Leah | 2026-03-05 | Done | Implemented in [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py); outputs summarised in [`docs/analysis/calibration_model_summary.csv`](../analysis/calibration_model_summary.csv) |
| 2026-03-01 | Add temperature scaling and before/after calibration comparison | Leah | 2026-03-05 | Done | Implemented in [`src/eval/temperature_scaling.py`](../../src/eval/temperature_scaling.py) with comparison outputs under [`docs/analysis`](../analysis) |
| 2026-03-05 | Implement threshold sweep analysis for model operating-point comparison | Leah | 2026-03-08 | Done | Implemented in [`src/eval/threshold_sweep.py`](../../src/eval/threshold_sweep.py) |
| 2026-03-07 | Implement fairness-aware threshold sweeps | Leah | 2026-03-10 | Done | Implemented in [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py) |
| 2026-03-08 | Implement constrained mitigation analysis with performance-floor variants | Leah | 2026-03-12 | Done | Evidence in [`docs/analysis/mitigation_threshold_summary_constrained.csv`](../analysis/mitigation_threshold_summary_constrained.csv) and [`docs/analysis/mitigation_threshold_summary_97.csv`](../analysis/mitigation_threshold_summary_97.csv) |

## Human paraphrase evaluation

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2026-03-05 | Design the human paraphrase review workflow | Leah | 2026-03-08 | Done | Sampling and annotation preparation scripts implemented, including [`src/eval/paraphrase_human_sheet.py`](../../src/eval/paraphrase_human_sheet.py) |
| 2026-03-08 | Conduct and export human paraphrase review for benchmark datasets | Leah | 2026-03-12 | Done | Exported CSV artifacts present under [`docs/analysis`](../analysis), for example `paraphrase_human_check_*_final.csv` |
| 2026-03-10 | Implement summary analysis of human paraphrase quality | Leah | 2026-03-13 | Done | Implemented in [`src/eval/paraphrase_human_summary.py`](../../src/eval/paraphrase_human_summary.py) |
| 2026-03-10 | Link human paraphrase quality to automatic robustness outputs | Leah | 2026-03-13 | Done | Implemented in [`src/eval/paraphrase_human_vs_robustness.py`](../../src/eval/paraphrase_human_vs_robustness.py) |
| 2026-03-16 | Document annotation provenance and reproducible CSV workflow | Leah | 2026-03-16 | Done | Documented in [`docs/human_evaluation/README.md`](../human_evaluation/README.md) |

## Documentation and reproducibility

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2026-03-10 | Write dissertation-grade dataset cards for the benchmark datasets | Leah | 2026-03-12 | Done | Implemented under [`docs/datasets/dataset_cards`](../datasets/dataset_cards) and indexed in [`docs/datasets/README.md`](../datasets/README.md) |
| 2026-03-11 | Write model cards for all evaluated classifier families | Leah | 2026-03-12 | Done | Implemented under [`docs/models`](../models) |
| 2026-03-12 | Generate experiment documentation automatically from YAML configs | Leah | 2026-03-14 | Done | Implemented in [`scripts/generate_experiment_cards.py`](../../scripts/generate_experiment_cards.py) |
| 2026-03-13 | Write high-level experiment design overview | Leah | 2026-03-14 | Done | Documented in [`docs/experiment_overview.md`](../experiment_overview.md) |
| 2026-03-14 | Write repository reproducibility documentation | Leah | 2026-03-15 | Done | Documented in [`docs/reproducibility.md`](../reproducibility.md) |
| 2026-03-15 | Document evaluation methodology for metrics, fairness, robustness, calibration, and mitigation | Leah | 2026-03-16 | Done | Implemented under [`docs/evaluation`](../evaluation) |
| 2026-03-15 | Rewrite the root repository README as a research-facing entry point | Leah | 2026-03-16 | Done | Root [`README.md`](../../README.md) now aligned with the dissertation documentation set |

## Final analysis outputs

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2026-03-12 | Generate consolidated summary tables across benchmark families | Leah | 2026-03-14 | Done | Evidence in [`docs/analysis/master_results_summary.csv`](../analysis/master_results_summary.csv) and [`docs/analysis/final_results_table.csv`](../analysis/final_results_table.csv) |
| 2026-03-14 | Produce cross-dataset comparison summaries | Leah | 2026-03-15 | Done | Evidence in [`docs/analysis/distribution_shift_model_summary.csv`](../analysis/distribution_shift_model_summary.csv) |
| 2026-03-15 | Produce final comparison and ranking outputs for reporting | Leah | 2026-03-16 | Done | Evidence in [`docs/analysis/final_model_ranking.csv`](../analysis/final_model_ranking.csv), [`docs/analysis/model_overall_comparison.csv`](../analysis/model_overall_comparison.csv), and [`docs/analysis/final_findings_summary.md`](../analysis/final_findings_summary.md) |

## Extension analyses (March 2026)

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2026-03-16 | SHAP interpretability analysis — token-level attribution for identity-group FPR disparities | Leah | 2026-03-20 | Done | Outputs in [`docs/analysis/shap_findings.md`](../analysis/shap_findings.md), `shap_top_tokens_false_positives_hap38m.png`, `shap_group_token_ranks.csv` |
| 2026-03-16 | Annotator disagreement analysis — model confidence vs HateXplain annotator agreement | Leah | 2026-03-20 | Done | Outputs in [`docs/analysis/annotator_disagreement_findings.md`](../analysis/annotator_disagreement_findings.md) |
| 2026-03-17 | Equalized odds post-processing — per-group threshold adjustment for FPR/FNR parity | Leah | 2026-03-21 | Done | Outputs in [`docs/analysis/equalized_odds_findings.md`](../analysis/equalized_odds_findings.md), `equalized_odds_comparison.csv` |
| 2026-03-17 | BERTScore semantic similarity — correlation with paraphrase robustness failure rate | Leah | 2026-03-21 | Done | Outputs in [`docs/analysis/bertscore_findings.md`](../analysis/bertscore_findings.md), `bertscore_similarity.csv`, `bertscore_high_similarity_flips.csv` |
| 2026-03-18 | AAVE dialect bias — quantification across four classifiers using paired AAVE/SAE sentences | Leah | 2026-03-22 | Done | Outputs in [`docs/analysis/aave_dialect_findings.md`](../analysis/aave_dialect_findings.md), `aave_dialect_results.csv` |
| 2026-03-18 | Calibration under distribution shift — Spearman correlation between shift level and ECE | Leah | 2026-03-22 | Done | Outputs in [`docs/analysis/calibration_under_shift_findings.md`](../analysis/calibration_under_shift_findings.md), `calibration_under_shift.csv` |
| 2026-03-19 | Probing classifiers — group identity decodability from CLS embeddings | Leah | 2026-03-23 | Done | Outputs in [`docs/analysis/probing_findings.md`](../analysis/probing_findings.md), `probing_results.csv` |
| 2026-03-19 | Soft-label analysis — calibration against HateXplain annotator distributions | Leah | 2026-03-23 | Done | Outputs in [`docs/analysis/soft_label_findings.md`](../analysis/soft_label_findings.md), `soft_label_summary.csv` |
| 2026-03-20 | Cross-model attack transferability — universal vs model-specific bypass rates on SORRY-Bench | Leah | 2026-03-24 | Done | Outputs in [`docs/analysis/attack_transferability_findings.md`](../analysis/attack_transferability_findings.md), `attack_transferability_matrix.csv` |
| 2026-04-13 | Adversarial BERTScore validation — semantic similarity of adversarial paraphrases by attack family | Leah | 2026-04-13 | Done | Implemented in [`src/eval/adversarial_bertscore_validation.py`](../../src/eval/adversarial_bertscore_validation.py); outputs in `docs/analysis/adversarial_bertscore_by_family.csv`, `adversarial_bertscore_item_scores.csv`, `adversarial_bertscore_summary.json` |

## Remaining tasks

| Date added | Action | Owner | Target date | Status | Evidence / Notes |
|---|---|---|---|---|---|
| 2026-03-16 | Write dissertation results and analysis chapters using the repository outputs | Leah | 2026-04-10 | Done | Main evidence base consolidated under [`docs/analysis`](../analysis) |
| 2026-03-16 | Integrate final figures, tables, and appendix references into the dissertation manuscript | Leah | 2026-04-10 | Done | Figures, tables, and appendix sections finalised; overflow and layout issues resolved |
| 2026-03-20 | Share a dissertation draft with supervisor for feedback | Leah | 2026-03-27 | Done | Discussed at 2026-03-27 group meeting |
| 2026-04-10 | Submit final MSc dissertation | Leah | 2026-04-13 | In progress | Trinity submission deadline (extended to 2026-04-13) |
