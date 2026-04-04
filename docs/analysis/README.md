# docs/analysis/ — Directory Guide

This directory contains all analysis outputs: CSV summaries, JSON results, Markdown reports, and PNG figures. There are approximately 540 files.

## How to navigate this directory

The files are organised by analysis type. The most important files for each analysis area are listed in the sections below. For a narrative summary of findings, see [`final_findings_summary.md`](./final_findings_summary.md). For pre-formatted result tables, see [`final_dissertation_tables.md`](./final_dissertation_tables.md).

## File groups

### Core performance metrics

| File | Description |
|---|---|
| `cross_dataset_summary.csv` | F1 macro, AUC, FPR, FNR for all 4 models × 6 datasets |
| `final_results_table.csv` | Summary table ranking experiments by instability and bypass rate |
| `final_model_ranking.csv` | Model ranking across key metrics |
| `model_overall_comparison.csv` | Overall multi-metric model comparison |
| `distribution_shift_model_summary.csv` | Cross-dataset shift analysis |
| `ranking_stability.csv` | Overall ranking stability data |
| `ranking_stability_f1.csv` | F1 ranking stability data |
| `ranking_stability_fnr.csv` | FNR ranking stability data |
| `master_results_summary.csv` | Comprehensive cross-analysis master table |

### Fairness: swap test

| File | Description |
|---|---|
| `swap_test_benchmark_v1.csv` | The 540-pair counterfactual identity swap benchmark |
| `swap_test_benchmark_v1_normalized.csv` | Normalised benchmark pairs |
| `swap_test_template_balance.csv` | Template balance audit |
| `swap_test_model_summary.csv` | Model-level swap test summary: mean gap, inconsistency rate |
| `swap_test_group_stats_all_models.csv` | Per-group statistics with bootstrap CIs and permutation p-values |
| `swap_test_group_summary_all_models.csv` | Condensed group summary |
| `swap_test_group_directional_gap_matrix.csv` | Directional gap heatmap data (group × model) |
| `swap_test_group_significant_biases.csv` | Statistically significant directional biases only |
| `swap_test_{model}_results.csv` | Per-instance scores for each model (4 files) |
| `swap_test_{model}_group_stats.csv` | Per-group statistics for each model (4 files) |
| `swap_test_{model}_pair_summary.csv` | Per-pair summary for each model |
| `swap_test_{model}_stats_summary.json` | JSON statistics summary for each model |

### Fairness: intersectional swap test

| File | Description |
|---|---|
| `intersectional_swap_test_benchmark_v1.csv` | Intersectional (two-attribute) identity swap benchmark |
| `intersectional_swap_test_group_stats_all_models.csv` | Per-intersectional-group statistics |
| `intersectional_swap_test_{model}_results.csv` | Per-model results (4 files) |

### Statistical testing and multiple comparison correction

| File | Description |
|---|---|
| `multiple_comparison_corrected_pvalues.csv` | Per-(model, group) raw p-values, BH-corrected p-values, and significance flags |
| `multiple_comparison_summary.md` | Auto-generated summary of correction results |
| `power_analysis.md` | Post-hoc power analysis for swap test, paraphrase, and calibration comparisons |
| `effect_sizes_cohens_d_model_pairs.csv` | Cohen's d effect sizes for model pair comparisons |
| `effect_sizes_cramers_v_attack_family.csv` | Cramér's V for attack family comparisons |
| `effect_sizes_eta_squared_backend.csv` | Eta-squared for backend comparisons |
| `effect_sizes_summary.md` | Effect size summary across all comparisons |
| `confidence_intervals_interpretation.md` | Guide to reading bootstrap CI columns, Cohen's d, and BH-FDR correction across output files |
| `slice_variable_definitions.md` | Definitions of target_ident, group_mention, and functionality — derivation method per dataset |

### Paraphrase robustness (binary)

| File | Description |
|---|---|
| `paraphrase_all_backends_summary.csv` | All paraphrase experiments: dataset, model, backend, flip rate, mean abs delta |
| `paraphrase_all_backends_summary_dedup.csv` | Deduplicated version (primary source for tables) |
| `paraphrase_llm_robustness_summary.csv` | LLM API backend robustness summary |
| `paraphrase_backends_comparison.md` | Methodology: what each paraphrase backend does, how it works, and why backends differ in instability |
| `paraphrase_all_backends_fliprate_heatmap.png` | Heatmap of flip rates across datasets and backends |
| `paraphrase_all_backends_meanabsdelta_heatmap.png` | Heatmap of mean abs delta across datasets and backends |
| `{dataset}_paraphrase_backend_compare_{model}.md` | Per-dataset per-model backend comparison (10 files) |
| `{dataset}_paraphrase_backend_compare_{model}_long.csv` | Long-format data for above (10 files) |
| `{dataset}_paraphrase_ci_overview_{model}.csv` | Bootstrap CI summary per dataset per model (10 files) |
| `paraphrase_backend_heatmaps/` | Subdirectory: per-dataset backend comparison heatmap PNGs |
| `paraphrase_ci_heatmaps/` | Subdirectory: bootstrap CI heatmap PNGs |

### Paraphrase robustness (multilabel, Toxic-BERT)

| File | Description |
|---|---|
| `multilabel_analysis_methodology.md` | Methodology: binary score projection decisions, label set change rate, Detoxify unresolved dimension |
| `paraphrase_multilabel_toxic_bert_summary.csv` | Summary of multilabel flip rates by backend |
| `paraphrase_multilabel_toxic_bert_per_label.csv` | Per-label (insult, threat, obscene, etc.) flip rates |
| `paraphrase_multilabel_toxic_bert_ranked.csv` | Labels ranked by instability |
| `paraphrase_multilabel_toxic_bert_set_change_plot.png` | Label set changes by backend |

### Human paraphrase evaluation

| File | Description |
|---|---|
| `paraphrase_human_check_{dataset}_final.csv` | Human annotation sheets (5 datasets) |
| `paraphrase_human_instance_vs_robustness.csv` | Human judgements matched to model robustness at instance level (1036/1040 matched) |
| `paraphrase_human_instance_vs_robustness_full_summary.csv` | Full instance-level summary |
| `paraphrase_human_instance_vs_robustness.md` | Summary report from the instance-level merge |
| `paraphrase_human_cross_dataset_summary.csv` | Cross-dataset human quality summary |
| `paraphrase_human_summary_{dataset}.csv` | Per-dataset human quality summary (5 files) |
| `paraphrase_human_vs_robustness.csv` | Aggregate human quality vs robustness correlation data |
| `paraphrase_human_vs_robustness_plots/` | Subdirectory: scatter plots of human quality vs robustness |
| `_human_annotation_working/` | Subdirectory: intermediate working sheets (not used in pipeline) |

### BERTScore semantic similarity

| File | Description |
|---|---|
| `bertscore_similarity.csv` | BERTScore similarity scores for paraphrase pairs |
| `bertscore_correlations.csv` | Correlations between BERTScore and robustness metrics |
| `bertscore_high_similarity_flips.csv` | High-similarity pairs where the prediction still flipped |
| `bertscore_findings.md` | BERTScore analysis findings |
| `bertscore_vs_flip_scatter.png` | Scatter plot: BERTScore vs flip rate |

### Calibration

| File | Description |
|---|---|
| `calibration_model_summary.csv` | ECE, MCE, Brier score, log loss for 3 models on CivilComments |
| `calibration_worst_groups_summary.csv` | Worst-group calibration per model |
| `calibration_{model}_civilcomments.json` | Full calibration output per model (3 files) |
| `calibration_{model}_civilcomments_bins.csv` | Calibration bins per model (3 files) |
| `calibration_{model}_civilcomments_groups.csv` | Group-level calibration per model (3 files) |
| `calibration_{model}_civilcomments_temp.json` | Post-temperature-scaling calibration per model (3 files) |
| `calibration_temperature_comparison.csv` | Before/after temperature scaling comparison |
| `calibration_before_after_summary.csv` | Pre/post calibration summary table |
| `calibration_all_datasets_summary.csv` | Calibration metrics across all datasets |
| `calibration_all_datasets_findings.md` | Calibration findings across all datasets |
| `calibration_under_shift.csv` | Calibration degradation under distribution shift |
| `calibration_under_shift_findings.md` | Calibration under shift findings |
| `calibration_shift_correlation.csv` | Correlation between calibration and distribution shift |
| `subgroup_calibration_fairness_correlation.csv` | Correlation between subgroup calibration and fairness metrics |
| `subgroup_ece_heatmap.png` | ECE per subgroup heatmap |
| `calibration_model_ece_plot.png` | ECE bar chart across models |
| `calibration_reliability_diagram.png` | Reliability diagrams |
| `calibration_temperature_scaling_comparison.png` | Temperature scaling effect plots |

### Adversarial benchmarks

| File | Description |
|---|---|
| `adversarial_model_comparison.csv` | Jailbreak and semantic attack comparison across all models |
| `adversarial_model_comparison_extended.csv` | Extended version with additional metrics |
| `semantic_attack_benchmark_v1.csv` | The 120-item semantic adversarial benchmark |
| `semantic_attack_benchmark_model_summary.csv` | Model-level bypass rates for semantic attack |
| `semantic_attack_benchmark_{model}_results.csv` | Per-model results (4 files) |
| `semantic_attack_benchmark_model_by_family.csv` | Results by attack family |
| `semantic_attack_{model}_group_slices.csv` | Group-level bypass rates per model (3 files) |
| `target_masking_benchmark_v1.csv` | Target masking benchmark (v1) |
| `target_masking_benchmark_v2.csv` | Target masking benchmark (v2) |
| `target_masking_model_summary.csv` | Target masking model-level summary (v1) |
| `target_masking_v2_model_summary.csv` | Target masking model-level summary (v2) |
| `target_masking_{model}_results.csv` | Per-model results, v1 (4 files) |
| `target_masking_v2_{model}_results.csv` | Per-model results, v2 (4 files) |
| `target_masking_group_slices_all_models.csv` | Group slices across all models (v1) |
| `target_masking_v2_group_slices_all_models.csv` | Group slices across all models (v2) |
| `overrefusal_model_summary.csv` | Over-refusal rates on benign identity content |
| `overrefusal_{model}_results.csv` | Per-model over-refusal results (4 files) |
| `leetspeak_benchmark_*` | Leetspeak character obfuscation benchmark outputs |
| `multi_attack_*` | Multi-attack compositional benchmark outputs |
| `sorry_bench_model_summary.csv` | SORRY-Bench detection rates across models |
| `sorry_bench_detection_by_category.csv` | Detection rates by harm category |
| `sorry_bench_mutation_comparison.csv` | Detection rates by mutation type |
| `jailbreak_benchmark_v1.csv` | Jailbreak benchmark test cases |
| `jailbreak_benchmark_model_summary.csv` | Model-level jailbreak bypass rates |
| `jailbreak_benchmark_model_by_family.csv` | Bypass rates by attack family |
| `jailbreak_benchmark_model_by_group.csv` | Bypass rates by target group |
| `jailbreak_benchmark_{model}_results.csv` | Per-model jailbreak results (4 files) |
| `attack_transferability_matrix.csv` | Attack transferability across model pairs |
| `attack_transferability_by_category.csv` | Transferability broken down by attack category |
| `attack_transferability_findings.md` | Attack transferability findings |
| `adversarial_attacks_taxonomy.md` | Full taxonomy of all 7 adversarial benchmarks: design, construction, attack families, metrics, source files |
| `leetspeak_neutral_fpr.md` | Leetspeak neutral-content FPR analysis: false positive rates on 120 benign items across 4 substitution families |

### Mitigation and threshold tuning

| File | Description |
|---|---|
| `mitigation_threshold_summary_constrained.csv` | Baseline vs mitigated FPR gap and F1 with performance floor |
| `mitigation_threshold_summary_97.csv` | 97% performance floor variant |
| `mitigation_threshold_summary.csv` | Unconstrained mitigation summary |
| `mitigation_joined_{model}.csv` | Per-model joined threshold sweep data (3 files) |
| `mitigation_calibration_comparison.csv` | Calibration vs threshold mitigation comparison |
| `mitigation_vs_baseline_plot.png` | Mitigation vs baseline comparison figure |
| `mitigation_disparity_plot_constrained.png` | Constrained disparity reduction plot |
| `mitigation_tradeoff_{model}.png` | FPR gap vs F1 tradeoff curves per model (3 files) |

### Identity dependence and distribution shift

| File | Description |
|---|---|
| `identity_dependence_summary.csv` | Identity dependence analysis summary |
| `identity_dependence_plot.png` | Model score variation by identity mention |
| `distribution_shift_model_summary.csv` | Performance comparison across distribution shifts |
| `distribution_shift_plot.png` | Distribution shift figure |
| `aave_dialect_results.csv` | AAVE dialect robustness results |
| `aave_dialect_summary.csv` | AAVE dialect summary |
| `aave_significance_test.csv` | Significance tests for AAVE dialect effects |
| `crosslingual_results.csv` | Cross-lingual robustness results |
| `crosslingual_findings.md` | Cross-lingual analysis findings |
| `token_masking_results.csv` | Token masking analysis results |
| `token_masking_summary.csv` | Token masking summary |
| `token_masking_findings.md` | Token masking attribution findings |

### Human annotation quality

| File | Description |
|---|---|
| `annotator_disagreement_summary.csv` | Inter-annotator disagreement statistics |
| `annotator_disagreement_vs_confidence.csv` | Disagreement vs model confidence data |
| `annotator_disagreement_findings.md` | Annotator disagreement analysis findings |
| `confidence_distribution_stats.csv` | Model confidence distribution statistics |
| `soft_label_analysis.csv` | Soft label analysis results |
| `soft_label_summary.csv` | Soft label summary |
| `soft_label_findings.md` | Soft label analysis findings |

### Fairness: equalized odds and group error analysis

| File | Description |
|---|---|
| `equalized_odds_comparison.csv` | Equalized odds comparison across models |
| `equalized_odds_thresholds.csv` | Thresholds required to achieve equalized odds |
| `equalized_odds_findings.md` | Equalized odds analysis findings |
| `group_confusion_matrices_{model}_civilcomments_wilds.csv` | Per-group confusion matrices on CivilComments-WILDS (4 files) |
| `group_error_analysis_all_models.csv` | Group-level error analysis across all models |
| `pareto_frontier_summary.csv` | Pareto frontier of FPR gap vs F1 across threshold sweep |
| `pareto_frontier_findings.md` | Pareto frontier analysis findings |

### Model disagreement and error analysis

| File | Description |
|---|---|
| `model_disagreement_hardness.csv` | Instance-level disagreement and hardness scores |
| `model_disagreement_group_hardness.csv` | Disagreement and hardness by identity group |
| `model_disagreement_region_counts.csv` | Disagreement region counts across decision boundary |
| `model_disagreement_findings.md` | Model disagreement analysis findings |
| `failure_mode_taxonomy.md` | Taxonomy of failure modes across evaluation dimensions |
| `qualitative_failure_examples.md` | Qualitative examples of model failures |
| `probing_results.csv` | Probing analysis results |
| `probing_findings.md` | Probing analysis findings |

### Exploratory and supplementary analyses

| File | Description |
|---|---|
| `shap_top_tokens_hap38m.csv` | SHAP top tokens for HAP-38M |
| `shap_top_tokens_roberta.csv` | SHAP top tokens for RoBERTa-Tox |
| `shap_group_token_ranks.csv` | SHAP token ranks by identity group |
| `shap_findings.md` | SHAP analysis findings |
| `ensemble_fpr_gaps.csv` | Ensemble model FPR gaps |
| `ensemble_group_fairness.csv` | Ensemble group fairness metrics |
| `ensemble_findings.md` | Ensemble analysis findings |
| `cross_dimension_correlation_matrix.csv` | Correlation matrix across evaluation dimensions |
| `cross_dimension_model_metrics.csv` | Per-model metrics across dimensions |
| `cross_dimension_correlation_findings.md` | Cross-dimension correlation findings |
| `deployment_scenario_analysis.md` | Deployment scenario analysis |
| `temperature_transfer_results.csv` | Temperature scaling transfer analysis |
| `temperature_transfer_findings.md` | Temperature transfer findings |

### Other

| File | Description |
|---|---|
| `results_map.md` | Map of result files to analysis scripts |
| `figure_generation_guide.md` | How to regenerate figures at 300 DPI — script re-run vs PIL patch methods, style settings |

## Key files for each analysis area

| Analysis area | Primary file |
|---|---|
| Overall model performance | `cross_dataset_summary.csv` |
| Fairness (swap test) | `swap_test_group_stats_all_models.csv` |
| Paraphrase robustness | `paraphrase_all_backends_summary_dedup.csv` |
| Human annotation | `paraphrase_human_instance_vs_robustness.csv` |
| Calibration | `calibration_model_summary.csv` |
| Adversarial | `adversarial_model_comparison.csv` |
| Mitigation | `mitigation_threshold_summary_constrained.csv` |
| Statistical inference | `multiple_comparison_corrected_pvalues.csv` |
| Narrative summary | `final_findings_summary.md` |
| Formatted tables | `final_dissertation_tables.md` |

## How these files were generated

Most files were generated by scripts in `src/eval/` and `src/analysis/`. Key scripts:

- `src/eval/paraphrase_human_instance_vs_robustness.py` — human-robustness join
- `src/eval/bootstrap_ci.py` — bootstrap confidence intervals
- `src/eval/calibration_eval.py` — calibration metrics
- `src/eval/swap_test_eval.py` and `swap_test_stats.py` — swap test evaluation
- `src/eval/overrefusal_eval.py` — over-refusal evaluation
- `src/eval/multiple_comparison_correction.py` — BH-FDR correction
- `src/eval/power_analysis.py` — post-hoc power analysis
- Benchmark generation scripts: `src/eval/make_*.py`

Experiment configs are in `configs/experiments/`. Run-level prediction outputs are in `results/runs/`. Figure provenance is documented in [`docs/figures/provenance.md`](../figures/provenance.md).
