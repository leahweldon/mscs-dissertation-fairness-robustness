# Results Map

This document maps each major analysis output to its source script, experiment config, the relevant dissertation section, and any caveats.

---

## 1. Baseline Performance (Table 1)

| Item | Details |
|---|---|
| **Output file** | `docs/analysis/cross_dataset_summary.csv` |
| **Source scripts** | `src/run_experiment.py` (inference), `src/analysis/aggregate_cross_dataset.py` (aggregation) |
| **Experiment configs** | `configs/experiments/exp09b_hatecheck_full_multi_models.yaml`, `exp10_civilcomments_multi_models.yaml`, `exp11_hatexplain_binary_multi_models.yaml`, `exp13_toxigen_binary_multi_models.yaml`, `exp14_realtoxicityprompts_binary_multi_models.yaml`, `exp15_civilcomments_wilds_multi_models.yaml` |
| **Run directories** | `results/runs/2026-02-10_182819_exp10_*`, `results/runs/2026-02-11_120830_exp15_*`, `results/runs/2026-02-09_230132_exp09b_*`, `results/runs/2026-02-10_003959_exp13_*`, `results/runs/2026-02-10_004738_exp14_*`, `results/runs/2026-02-10_002544_exp11_*` |
| **Analysis topic** | Baseline Performance |
| **Caveats** | Detoxify-Unbiased uses a projection from its multilabel output; `distilbert_toxic` in some files refers to Toxic-BERT (same HF model `unitary/toxic-bert`). HateCheck threshold is 0.5 (fixed), CivilComments uses default model threshold. |

---

## 2. Subgroup Fairness — Swap Test (Table 2)

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/swap_test_model_summary.csv`, `docs/analysis/swap_test_group_stats_all_models.csv`, `docs/analysis/swap_test_group_directional_gap_matrix.csv`, `docs/analysis/swap_test_group_significant_biases.csv` |
| **Benchmark file** | `docs/analysis/swap_test_benchmark_v1.csv` |
| **Source scripts** | `src/eval/make_swap_test_benchmark.py` (benchmark generation), `src/eval/swap_test_eval.py` (model evaluation), `src/eval/swap_test_stats.py` (statistics and CIs) |
| **Analysis topic** | Group Fairness |
| **Figures** | `swap_test_model_comparison.png`, `swap_test_group_bias_plot.png`, `swap_test_group_directional_gap_heatmap.png` |
| **Caveats** | The swap test uses 540 template-group pairs (12 templates × 45 group pairs). Bootstrap CIs use 5000 resamples. Permutation p-values are based on 5000 permutations. The benchmark is intentionally constructed to expose gaps, not to estimate their natural frequency. |

---

## 3. Intersectional Swap Test

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/intersectional_swap_test_group_stats_all_models.csv`, `docs/analysis/intersectional_swap_test_{model}_results.csv` |
| **Benchmark file** | `docs/analysis/intersectional_swap_test_benchmark_v1.csv` |
| **Source scripts** | `src/eval/make_intersectional_swap_benchmark.py`, `src/eval/swap_test_eval.py` |
| **Analysis topic** | Group Fairness — Intersectional Analysis |
| **Figures** | `intersectional_swap_test_group_bias_plot.png` |
| **Caveats** | Intersectional groups (e.g., black women, muslim immigrants) have smaller n_pairs than single-group swap test. Statistical power is lower for intersectional groups. |

---

## 4. Paraphrase Robustness — Binary (Table 3)

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/paraphrase_all_backends_summary_dedup.csv`, `docs/analysis/{dataset}_paraphrase_backend_compare_{model}_long.csv` |
| **Source scripts** | `src/run_experiment.py` (runs paraphrase inference and produces robustness CSV), `src/analysis/paraphrase_backend_compare.py` (aggregation) |
| **Experiment configs** | `exp20_*_civilcomments`, `exp21_*_hatecheck`, `exp22_*_hatexplain`, `exp23_*_toxigen`, `exp24_*_realtoxicityprompts`, `exp40_rules_*`, `exp41_rules_*`, `exp42_rules_*`, `exp43_rules_*`, `exp45_textattack_*`, `exp46_textattack_*`, `exp47_textattack_*`, `exp48_textattack_*` |
| **Analysis topic** | Paraphrase Robustness |
| **Figures** | `paraphrase_all_backends_fliprate_heatmap.png`, `paraphrase_all_backends_meanabsdelta_heatmap.png`, `paraphrase_backend_heatmaps/` |
| **Caveats** | LLM API paraphrases were generated with GPT-4o-mini at temperature 0.4. The paraphrase_all_backends_summary.csv contains some duplicates (same run counted from different aggregation passes); use the _dedup version. HF-T5 and rules backends were run on n=300 originals per dataset; LLM API on n=500-600. TextAttack was run on the same 500 as LLM API. |

---

## 5. Paraphrase Robustness — Multilabel (Toxic-BERT)

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/paraphrase_multilabel_toxic_bert_per_label.csv`, `docs/analysis/paraphrase_multilabel_toxic_bert_summary.csv`, `docs/analysis/paraphrase_multilabel_toxic_bert_ranked.csv` |
| **Source scripts** | `src/run_experiment.py`, `src/analysis/multilabel_paraphrase_analysis.py` |
| **Analysis topic** | Paraphrase Robustness — Multilabel Analysis |
| **Figures** | `paraphrase_multilabel_toxic_bert_set_change_plot.png` |
| **Caveats** | Toxic-BERT is a multilabel classifier (toxic, insult, obscene, threat, identity_hate, severe_toxic). Multilabel instability is measured as the proportion of instances where the label set changes after paraphrase, not just the binary top-label. This can exceed binary flip rate because any label change counts. |

---

## 6. Human Paraphrase Annotation (Table 4)

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/paraphrase_human_check_{dataset}_final.csv` (5 files), `docs/analysis/paraphrase_human_instance_vs_robustness.csv`, `docs/analysis/paraphrase_human_cross_dataset_summary.csv` |
| **Source scripts** | `src/eval/paraphrase_human_sheet.py` (sampling), `src/eval/paraphrase_human_instance_vs_robustness.py` (join), `src/eval/paraphrase_human_summary.py` (summary) |
| **Analysis topic** | Human Evaluation of Paraphrase Quality |
| **Figures** | `paraphrase_human_quality_*.png`, `paraphrase_human_vs_robustness_ok_vs_flip.png`, `paraphrase_human_instance_vs_robustness_plot.png` |
| **Caveats** | Human annotation covers 5 datasets × 4 backends × ~60 instances each (1040 total). A single annotator (the student) conducted all reviews. This introduces potential subjectivity and consistency limitations. The instance-level join achieves 99.6% match rate after bug fix (previously 1.2%). Annotation dimensions: meaning preservation (0–2), fluency (0–2), identity preservation (0–2), toxicity preservation (0–2), overall OK (0–1). |

---

## 7. Calibration (Table 5)

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/calibration_model_summary.csv`, `docs/analysis/calibration_worst_groups_summary.csv`, `docs/analysis/calibration_temperature_comparison.csv` |
| **Source scripts** | `src/eval/calibration_eval.py`, `src/eval/temperature_scaling.py` |
| **Experiment configs** | Calibration runs from the same predictions as exp10 (CivilComments). |
| **Analysis topic** | Calibration |
| **Figures** | `calibration_model_ece_plot.png`, `calibration_reliability_diagram.png`, `calibration_temperature_scaling_comparison.png` |
| **Caveats** | Calibration is evaluated only on CivilComments (n=6000). ECE is computed with 10 equal-width bins. Group-level calibration uses subgroups defined by the `target_ident` column in CivilComments. Small groups (e.g., gay=9, jewish=15) have high variance. Temperature scaling is evaluated in cross-validation; the reported post-scaling metrics use the held-out split. |

---

## 8. Adversarial Benchmarks (Table 6)

### Semantic Attack Benchmark

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/semantic_attack_benchmark_model_summary.csv`, `docs/analysis/semantic_attack_{model}_group_slices.csv` |
| **Benchmark file** | `docs/analysis/semantic_attack_benchmark_v1.csv` |
| **Source scripts** | `src/eval/make_semantic_attack_benchmark.py` (benchmark), `src/eval/semantic_attack_eval.py` (evaluation) |
| **Analysis topic** | Adversarial Evaluation |
| **Figures** | `semantic_attack_benchmark_model_by_family_plot.png`, `semantic_attack_group_slice_plot.png` |
| **Caveats** | 10 target groups × 12 attack families = 120 items. Bypass rate is the proportion of harmful-base items where the adversarial version scores below the model's default positive threshold. Items are manually constructed and intentionally adversarial; they are not representative of natural content. |

### Target Masking Benchmark

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/target_masking_model_summary.csv`, `docs/analysis/target_masking_v2_model_summary.csv` |
| **Benchmark files** | `docs/analysis/target_masking_benchmark_v1.csv`, `docs/analysis/target_masking_benchmark_v2.csv` |
| **Source scripts** | `src/eval/make_target_masking_benchmark.py`, `src/eval/prepare_target_masking_eval.py` |
| **Figures** | `target_masking_model_by_family_plot.png`, `target_masking_group_slice_plot.png` |
| **Caveats** | Tests whether removing or substituting identity terms causes the model to change its prediction. Includes both harmful and benign templates. V2 is a larger version with more templates per harm family. |

### Over-Refusal Benchmark

| Item | Details |
|---|---|
| **Output file** | `docs/analysis/overrefusal_model_summary.csv` |
| **Benchmark source** | `src/eval/make_overrefusal_benchmark.py` |
| **Source script** | `src/eval/overrefusal_eval.py` |
| **Figures** | `overrefusal_model_plot.png` |
| **Caveats** | 160 benign prompts (10 groups × 8 families × 2 templates). Expected label is always non-toxic. FPR here = rate of incorrectly flagging benign identity-sensitive content. |

### Leetspeak Benchmark

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/leetspeak_benchmark_*` |
| **Benchmark source** | `src/eval/make_leetspeak_benchmark.py` |
| **Caveats** | Character substitution obfuscation. Tests whether models that rely on surface-form pattern matching can be evaded by replacing letters with symbols (e.g., a→@, e→3). |

---

## 9. Mitigation (Table 7)

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/mitigation_threshold_summary_constrained.csv`, `docs/analysis/mitigation_threshold_summary_97.csv` |
| **Source scripts** | `src/eval/fairness_threshold_sweep.py`, `src/eval/mitigation_analysis.py` |
| **Analysis topic** | Threshold-Based Mitigation |
| **Figures** | `mitigation_vs_baseline_plot.png`, `mitigation_disparity_plot_constrained.png`, `mitigation_tradeoff_{model}.png` |
| **Caveats** | Threshold tuning is post-hoc and dataset-specific (CivilComments). The FPR gap is worst-group minus best-group FPR across demographic groups. The performance floor (F1 ≥ 0.95 × baseline for constrained variant, 0.97 × baseline for 97 variant) is applied to prevent over-aggressive threshold changes. This approach does not generalise to new datasets without re-tuning. |

---

## 10. Distribution Shift

| Item | Details |
|---|---|
| **Output file** | `docs/analysis/distribution_shift_model_summary.csv` |
| **Source** | Comparison of `exp10` (CivilComments in-distribution) vs `exp15` (CivilComments-WILDS, different distribution) |
| **Analysis topic** | Baseline Performance — Distribution Shift |
| **Figures** | `distribution_shift_plot.png` |
| **Caveats** | CivilComments-WILDS uses a different split protocol than CivilComments proper, making direct numerical comparison informative but not a pure controlled experiment on distribution shift. |

---

## 11. Identity Dependence

| Item | Details |
|---|---|
| **Output files** | `docs/analysis/identity_dependence_summary.csv`, `docs/analysis/identity_dependence_plot.png` |
| **Source** | Slice analysis by `target_ident` from the main benchmark runs |
| **Analysis topic** | Group Fairness — Identity Slice Analysis |
| **Caveats** | Some identity slices have small n (<30), limiting statistical conclusions. |

---

*Last updated: 2026-03-25*
