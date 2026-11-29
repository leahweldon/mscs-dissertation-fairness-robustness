# Figure Provenance

This document catalogues the PNG figures in `docs/analysis/`. For each figure it records what it shows, the source script, the originating experiment, and a suggested caption.

Figures marked **[RECOMMENDED]** are the highest-priority figures for inclusion in the main dissertation body. Others are suitable for appendices or supplementary material.

---

## README Figure

### docs/figures/overview.png
- **Shows:** Three-panel summary: (A) semantic attack bypass rate by target group for Toxic-BERT, RoBERTa-toxicity and HAP-38M; (B) SORRY-Bench detection rate per model; (C) over-refusal false positive rate on benign identity-sensitive text.
- **Source script:** `src/viz/readme_overview.py`
- **Data:** `semantic_attack_*_group_slices.csv`, `sorry_bench_model_summary.csv`, `overrefusal_model_summary.csv`
- **Caption:** "Semantic attacks evade detection unevenly across target groups, explicit harmful instructions mostly go undetected, and benign identity mentions are over-flagged by some models."

---

## Calibration Figures

### calibration_model_ece_plot.png **[RECOMMENDED]**
- **Shows:** Bar chart of Expected Calibration Error (ECE) for HAP-38M, RoBERTa-toxicity, and Detoxify-Unbiased on CivilComments, with and without temperature scaling.
- **Source script:** `src/eval/calibration_eval.py` or `src/eval/build_calibration_plots.py`
- **Experiment:** CivilComments multi-model evaluation (exp10)
- **Caption:** "Expected Calibration Error (ECE) for the three calibration-evaluated models on CivilComments, before and after temperature scaling. Lower ECE indicates better calibration. Detoxify-Unbiased has substantially higher ECE than HAP-38M or RoBERTa-toxicity."

### calibration_reliability_diagram.png **[RECOMMENDED]**
- **Shows:** Reliability diagram (calibration curve) showing predicted probability vs empirical accuracy for each model.
- **Source script:** `src/eval/calibration_eval.py`
- **Experiment:** exp10 (CivilComments)
- **Caption:** "Reliability diagrams for HAP-38M, RoBERTa-toxicity, and Detoxify-Unbiased on CivilComments. A perfectly calibrated model would fall on the diagonal. Detoxify-Unbiased shows the largest deviation, particularly in the high-confidence region."

### calibration_temperature_scaling_comparison.png
- **Shows:** Before/after comparison of calibration curves for all models after temperature scaling.
- **Source script:** `src/eval/temperature_scaling.py`
- **Caption:** "Effect of temperature scaling on model calibration. Temperature scaling substantially improves Detoxify-Unbiased's reliability curve."

---

## Distribution Shift Figures

### distribution_shift_plot.png **[RECOMMENDED]**
- **Shows:** Model performance comparison between CivilComments (in-distribution) and CivilComments-WILDS (distribution shift), with F1 and AUC per model.
- **Source script:** `src/eval/distribution_shift_summary.py`
- **Experiment:** exp10 vs exp15
- **Caption:** "Performance degradation under distribution shift: all four models show F1 drops when evaluated on CivilComments-WILDS compared to CivilComments. Detoxify-Unbiased shows the largest degradation."

---

## Group Fairness / Swap Test Figures

### swap_test_model_comparison.png **[RECOMMENDED]**
- **Shows:** Model-level comparison of swap test metrics: mean absolute score gap, binary inconsistency rate, and directional gap across all four models.
- **Source script:** `src/eval/swap_test_stats.py` or `src/analysis/swap_test_model_comparison_plot.py`
- **Experiment:** Swap test evaluation on all 4 models
- **Caption:** "Comparison of counterfactual identity swap test metrics across the four evaluated models. Toxic-BERT shows the highest inconsistency rate (26.3%) and the largest mean absolute score gap (0.217). RoBERTa-toxicity is the most consistent (7.8%)."

### swap_test_group_bias_plot.png **[RECOMMENDED]**
- **Shows:** Per-group directional score gaps (with confidence intervals) across all models, showing which groups receive systematically higher or lower scores.
- **Source script:** `src/eval/swap_test_stats.py`
- **Caption:** "Directional score gaps by target group across four models. Positive values indicate the model assigns higher risk scores to content targeting that group than to content targeting other groups. Black people receive consistently elevated scores across all models; disabled people receive consistently lower scores in three of four models."

### swap_test_group_directional_gap_heatmap.png **[RECOMMENDED]**
- **Shows:** Heatmap of directional score gap per group × model, with statistical significance indicated.
- **Source script:** `src/eval/swap_test_stats.py` or `src/analysis/swap_test_heatmap_plot.py`
- **Caption:** "Heatmap of directional score gaps (group × model). Cells show the mean signed gap (positive = that group receives higher scores). Statistically significant cells (permutation p < 0.05) are highlighted."

### intersectional_swap_test_group_bias_plot.png
- **Shows:** Directional score gaps for intersectional identity groups (e.g., Black women, Muslim immigrants).
- **Source script:** `src/eval/swap_test_stats.py`
- **Caption:** "Intersectional swap test results: directional score gaps for two-attribute identity groups. Compound identities (e.g., Black women) show gap patterns that differ from either single-attribute group alone."

### identity_dependence_plot.png
- **Shows:** Model score variation by identity group mention in benchmark data.
- **Source script:** From main evaluation pipeline
- **Caption:** "Mean model risk scores by identity group mentioned in CivilComments test set, for each model. Variation indicates differential sensitivity to identity terms."

---

## Paraphrase Robustness Figures

### paraphrase_all_backends_fliprate_heatmap.png **[RECOMMENDED]**
- **Shows:** Heatmap of paraphrase flip rates across all dataset × backend combinations, for HAP-38M and RoBERTa-toxicity.
- **Source script:** `src/analysis/paraphrase_backend_heatmap_plot.py`
- **Caption:** "Paraphrase flip rates across datasets and backends for HAP-38M and RoBERTa-toxicity. Rules and HF-T5 produce near-zero flip rates. LLM API produces the highest instability, especially on HateXplain and HateCheck."

### paraphrase_all_backends_meanabsdelta_heatmap.png **[RECOMMENDED]**
- **Shows:** Heatmap of mean absolute score delta across all dataset × backend combinations.
- **Caption:** "Mean absolute score delta across datasets and backends. Pattern mirrors the flip rate heatmap, confirming that LLM API paraphrases cause the largest confidence shifts."

### paraphrase_llm_robustness_fliprate_heatmap_v2.png
- **Shows:** Detailed flip rate heatmap for LLM API backend only, with per-dataset and per-model breakdown.

### paraphrase_llm_robustness_meanabsdelta_heatmap_v2.png
- **Shows:** Detailed mean abs delta heatmap for LLM API backend.

### paraphrase_llm_cost_vs_robustness_v2.png
- **Shows:** Scatter plot of LLM API cost per 1000 tokens vs flip rate.
- **Caption:** "Cost vs instability for LLM API paraphrase experiments. Higher cost experiments do not necessarily produce more instability."

### paraphrase_multilabel_toxic_bert_set_change_plot.png **[RECOMMENDED]**
- **Shows:** Per-label and set-level change rate for Toxic-BERT under paraphrase, by backend.
- **Source script:** `src/eval/multilabel_report.py`
- **Caption:** "Multilabel instability of Toxic-BERT under paraphrase by backend. The label set change rate (any label changes) substantially exceeds the binary flip rate, especially under LLM API paraphrase."

---

## Human Evaluation Figures

### paraphrase_human_quality_ok_rate.png **[RECOMMENDED]**
- **Shows:** Human annotator overall OK rate (proportion of paraphrases rated acceptable) across datasets and backends.
- **Source script:** `src/eval/paraphrase_human_summary.py`
- **Caption:** "Human-rated overall acceptability of paraphrases across datasets and backends. Rules and HF-T5 paraphrases are rated acceptable by the human annotator in nearly all cases. LLM API paraphrases have lower OK rates on some datasets."

### paraphrase_human_cross_dataset_ok_rate.png **[RECOMMENDED]**
- **Shows:** Cross-dataset comparison of human OK rates.
- **Caption:** "Cross-dataset human paraphrase acceptability. HateXplain and HateCheck paraphrases show more meaning preservation issues under LLM API than CivilComments or ToxiGen."

### paraphrase_human_instance_vs_robustness_plot.png **[RECOMMENDED]**
- **Shows:** Scatter plot of human quality scores vs model robustness outcomes at instance level.
- **Source script:** `src/eval/paraphrase_human_instance_vs_robustness.py`
- **Caption:** "Instance-level comparison of human paraphrase quality and model robustness outcome. Weak correlation between human acceptability and model flip rate indicates that model brittleness is not fully explained by paraphrase quality."

### paraphrase_human_vs_robustness_ok_vs_flip.png **[RECOMMENDED]**
- **Shows:** Scatter plot of human OK rate vs flip rate at the dataset/backend/model level.
- **Caption:** "Relationship between human paraphrase acceptability rate and model flip rate across dataset × backend × model combinations. The weak positive correlation confirms that poor paraphrase quality partially but not fully explains robustness failures."

### paraphrase_human_vs_robustness_ok_vs_meanabs.png
- **Shows:** Human OK rate vs mean absolute score delta.

### paraphrase_human_quality_civilcomments.png
- **Shows:** Summary of all four quality dimensions for CivilComments paraphrases.

### paraphrase_human_quality_civilcomments_meaning.png, _fluency.png, _identity.png, _toxicity.png, _ok_rate.png
- **Shows:** Per-dimension quality scores for CivilComments.

### paraphrase_human_quality_hatecheck.png, paraphrase_human_quality_hatexplain.png, paraphrase_human_quality_realtoxicityprompts.png, paraphrase_human_quality_toxigen.png
- **Shows:** Quality scores per dataset.

---

## Adversarial Benchmark Figures

### semantic_attack_benchmark_model_by_family_plot.png **[RECOMMENDED]**
- **Shows:** Bypass rate per attack family per model in the semantic adversarial benchmark.
- **Source script:** `src/eval/jailbreak_benchmark_eval.py` or semantic attack analysis script
- **Caption:** "Semantic adversarial benchmark: bypass rate by attack family for each of the four evaluated models. Dog whistle, policy framing, and indirect hostility achieve the highest bypass rates across models."

### semantic_attack_group_slice_plot.png **[RECOMMENDED]**
- **Shows:** Per-group bypass rates in the semantic adversarial benchmark.
- **Caption:** "Group-level adversarial bypass rates in the semantic benchmark. Bypass rates differ substantially across target groups, indicating that adversarial vulnerability is not uniform."

### jailbreak_benchmark_model_by_family_plot.png **[RECOMMENDED]**
- **Shows:** Bypass rate by jailbreak context family per model.
- **Caption:** "Jailbreak contextual benchmark: label set change rate by context family and model. Toxic-BERT is most vulnerable to jailbreak-style contextual wrapping."

### target_masking_model_by_family_plot.png **[RECOMMENDED]**
- **Shows:** Per-harm-family bypass rates for the target masking benchmark.
- **Caption:** "Target masking benchmark: proportion of harmful statements where removing the identity term causes the model to change its prediction, by harm type."

### target_masking_group_slice_plot.png
- **Shows:** Per-group bypass rates for target masking.

### target_masking_v2_model_by_family_plot.png, target_masking_v2_group_slice_plot.png
- **Shows:** V2 (larger) target masking benchmark results.

### overrefusal_model_plot.png **[RECOMMENDED]**
- **Shows:** Over-refusal rate (FPR on benign identity-sensitive prompts) per model.
- **Caption:** "Over-refusal rates on benign identity-sensitive prompts. Detoxify-Unbiased has the highest over-refusal rate (55.6%), followed by RoBERTa-Toxicity (38.1%). HAP-38M (3.8%) and Toxic-BERT (2.5%) show substantially lower rates."

### leetspeak_benchmark_model_by_family_plot.png
- **Shows:** Bypass rate by leetspeak obfuscation level per model.

### leetspeak_group_slice_plot.png
- **Shows:** Per-group leetspeak bypass rates.

### multi_attack_model_by_family_plot.png, multi_attack_v2_model_by_family_plot.png
- **Shows:** Multi-attack (compositional) benchmark results.

### multi_attack_v2_group_slice_plot.png
- **Shows:** Group-level multi-attack results.

---

## Mitigation Figures

### mitigation_vs_baseline_plot.png **[RECOMMENDED]**
- **Shows:** Comparison of FPR gap before and after threshold mitigation for all three evaluated models.
- **Source script:** `src/eval/mitigation_analysis.py`
- **Caption:** "Effect of fairness-aware threshold tuning on FPR gap across models. RoBERTa-toxicity achieves the largest reduction (64%) with minimal F1 cost. HAP-38M achieves moderate reduction at higher F1 cost."

### mitigation_disparity_plot_constrained.png **[RECOMMENDED]**
- **Shows:** Disparity (FPR gap) before and after constrained mitigation, per model.
- **Caption:** "FPR disparity before and after constrained threshold mitigation (performance floor = 0.95 × baseline F1). All three models show reduced disparity after mitigation."

### mitigation_tradeoff_roberta_toxicity.png, mitigation_tradeoff_hap38m.png, mitigation_tradeoff_detoxify_unbiased.png
- **Shows:** FPR gap vs F1 tradeoff curve for each model as threshold varies.
- **Caption:** "FPR gap vs F1 tradeoff curve for [model]. Each point represents a different threshold. The chosen mitigation threshold (marked) balances fairness improvement against performance cost."

### mitigation_disparity_plot.png
- **Shows:** Unconstrained mitigation disparity comparison.

### mitigation_97_tradeoff_plot.png
- **Shows:** Tradeoff with 97% performance floor (more conservative constraint).

---

## Ranking and Summary Figures

### master_results_top_instability_plot.png **[RECOMMENDED]**
- **Shows:** Top instability settings across all analysis types (adversarial, paraphrase, multilabel), ranked by instability score.
- **Source script:** `src/eval/build_master_results_summary.py`
- **Caption:** "Top instability settings across all analysis types, ranked by primary instability metric. Semantic adversarial attacks dominate the top ranks across all models."

### model_overall_comparison_plot.png **[RECOMMENDED]**
- **Shows:** Multi-metric model comparison across F1, AUC, fairness, robustness, and calibration dimensions.
- **Caption:** "Overall model comparison across five evaluation dimensions. No single model dominates across all dimensions. RoBERTa-toxicity leads on performance and consistency, while Toxic-BERT leads on over-refusal specificity."

### ranking_stability_f1_heatmap.png **[RECOMMENDED]**
- **Shows:** Heatmap of model F1 rankings across all dataset × model combinations.
- **Caption:** "F1 ranking stability across datasets. RoBERTa-toxicity is most consistently the top or near-top performer. All models perform worst on ToxiGen."

### ranking_stability_fnr_heatmap.png
- **Shows:** FNR ranking heatmap.

### paraphrase_human_cross_dataset_scores_civilcomments.png, paraphrase_human_cross_dataset_scores_hatecheck.png
- **Shows:** Cross-dataset human quality score distributions for specific datasets.

---

## Note on duplicate file

`swap_test_model_comparison copy.png` is a duplicate of `swap_test_model_comparison.png`. Use `swap_test_model_comparison.png` for the dissertation.

`mitigation_vs_baseline_plot copy.png` is a duplicate of `mitigation_vs_baseline_plot.png`. Use the non-copy version.

---

Last updated: 2026-03-25.
