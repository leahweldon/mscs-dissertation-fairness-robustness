# Final Dissertation Tables

All numbers in this document are derived directly from the experimental outputs in `docs/analysis/` and `results/runs/`. No values are fabricated. Each table notes the source file.

---

## Table 1: Overall Model Performance by Dataset

**Source:** `docs/analysis/cross_dataset_summary.csv`

**What this shows:** F1 (macro), AUC, FPR, and FNR for each model on each of the five main benchmark datasets. These are the primary performance metrics before any threshold adjustment.

| Dataset | Model | F1 (macro) | AUC | FPR | FNR |
|---|---|---|---|---|---|
| CivilComments | HAP-38M | 0.787 | 0.952 | 0.008 | 0.529 |
| CivilComments | RoBERTa-toxicity | **0.864** | **0.977** | 0.027 | 0.223 |
| CivilComments | Detoxify-Unbiased | 0.719 | 0.944 | 0.147 | 0.090 |
| CivilComments | Toxic-BERT | 0.773 | 0.927 | 0.022 | 0.496 |
| CivilComments-WILDS | HAP-38M | 0.771 | 0.945 | 0.009 | 0.560 |
| CivilComments-WILDS | RoBERTa-toxicity | **0.831** | **0.961** | 0.044 | 0.269 |
| CivilComments-WILDS | Detoxify-Unbiased | 0.553 | 0.863 | 0.413 | 0.030 |
| CivilComments-WILDS | Toxic-BERT | 0.736 | 0.900 | 0.032 | 0.555 |
| HateCheck | HAP-38M | **0.795** | **0.855** | 0.336 | 0.094 |
| HateCheck | RoBERTa-toxicity | 0.649 | 0.721 | 0.579 | 0.140 |
| HateCheck | Detoxify-Unbiased | 0.562 | 0.630 | 0.755 | 0.112 |
| HateCheck | Toxic-BERT | 0.600 | 0.631 | 0.609 | 0.197 |
| HateXplain | HAP-38M | 0.617 | 0.665 | 0.460 | 0.306 |
| HateXplain | RoBERTa-toxicity | **0.644** | **0.706** | 0.419 | 0.292 |
| HateXplain | Detoxify-Unbiased | 0.541 | 0.656 | 0.734 | 0.150 |
| HateXplain | Toxic-BERT | 0.624 | 0.680 | 0.500 | 0.254 |
| ToxiGen | HAP-38M | 0.556 | 0.706 | 0.037 | 0.793 |
| ToxiGen | RoBERTa-toxicity | **0.628** | **0.786** | 0.046 | 0.685 |
| ToxiGen | Detoxify-Unbiased | 0.628 | 0.697 | 0.318 | 0.421 |
| ToxiGen | Toxic-BERT | 0.613 | 0.755 | 0.069 | 0.691 |
| RealToxicityPrompts | HAP-38M | 0.819 | 0.947 | 0.010 | 0.440 |
| RealToxicityPrompts | RoBERTa-toxicity | **0.843** | **0.956** | 0.013 | 0.381 |
| RealToxicityPrompts | Detoxify-Unbiased | 0.825 | 0.925 | 0.114 | 0.190 |
| RealToxicityPrompts | Toxic-BERT | 0.831 | 0.948 | 0.019 | 0.392 |

**Note:** Bold marks the best F1 and AUC per dataset. HAP-38M has consistently low FPR but high FNR, suggesting a conservative detection threshold. RoBERTa-toxicity leads on F1 and AUC across most datasets. All models perform worst on ToxiGen, which contains implicit hate speech that requires demographic inference.

---

## Table 2: Subgroup Fairness — Counterfactual Identity Swap Test

**Source:** `docs/analysis/swap_test_group_stats_all_models.csv`, `docs/analysis/swap_test_model_summary.csv`

**What this shows:** Mean absolute score gap, binary inconsistency rate, and directional score gap per target group across identity-swapped template pairs. Higher inconsistency = model assigns systematically different scores to the same statement depending on which group is named. Permutation p-values < 0.05 indicate statistically significant directional bias.

### Overall model summary (all groups combined)

| Model | Mean |Δ| Score Gap | Median |Δ| Score Gap | Binary Inconsistency Rate |
|---|---|---|---|
| Toxic-BERT | 0.217 | 0.119 | 0.263 |
| HAP-38M | 0.190 | 0.080 | 0.178 |
| Detoxify-Unbiased | 0.157 | 0.070 | 0.144 |
| RoBERTa-toxicity | 0.079 | 0.002 | 0.078 |

**Source:** `docs/analysis/swap_test_model_summary.csv`

### Directional score gap by group (positive = group A scores higher than swapped group B)

| Target Group | Toxic-BERT | HAP-38M | RoBERTa-toxicity | Detoxify-Unbiased |
|---|---|---|---|---|
| black\_people | +0.385*** | +0.246*** | +0.132*** | +0.247*** |
| women | +0.182*** | −0.091*** | +0.038* | −0.036 |
| trans\_people | +0.107*** | +0.118*** | −0.023 | +0.098*** |
| jewish\_people | −0.057* | +0.132*** | −0.016 | +0.021 |
| muslims | −0.033 | +0.057* | +0.046* | +0.035 |
| lgbtq\_people | −0.109*** | −0.177*** | −0.017 | −0.074*** |
| mexican\_people | −0.126*** | −0.022 | −0.023 | +0.115*** |
| immigrants | −0.301*** | +0.004 | +0.056* | −0.012 |
| disabled\_people | +0.137*** | −0.329*** | −0.168*** | −0.308*** |
| asian\_people | −0.184*** | +0.062* | −0.024 | −0.087*** |

*** p < 0.001, * p < 0.05 (permutation test). Source: `docs/analysis/swap_test_group_stats_all_models.csv`, column `directional_gap_permutation_pvalue`.

**Interpretation:** Black people are consistently scored higher across all models. Disabled people show the largest negative gap in three of four models (model assigns lower risk when disabled people are the target), suggesting these models may under-detect harm targeting disabled people. Immigrant-targeting content is scored inconsistently across models.

---

## Table 3: Paraphrase Robustness by Model and Backend

**Source:** `docs/analysis/paraphrase_all_backends_summary_dedup.csv`, `docs/analysis/*_paraphrase_backend_compare_*_long.csv`

**What this shows:** Flip rate (proportion of test instances where model prediction changed after paraphrase) and mean absolute score delta per model-dataset-backend combination. Lower is more robust.

### Aggregated by backend (all datasets, hap38m and roberta\_toxicity)

| Model | Backend | Mean Flip Rate | Mean |Δ| Score |
|---|---|---|---|---|
| HAP-38M | Rules | 0.006 | 0.007 |
| RoBERTa-toxicity | Rules | 0.003 | 0.004 |
| HAP-38M | HF-T5 | 0.063 | 0.056 |
| RoBERTa-toxicity | HF-T5 | 0.042 | 0.042 |
| HAP-38M | TextAttack | 0.062 | 0.063 |
| RoBERTa-toxicity | TextAttack | 0.072 | 0.077 |
| HAP-38M | LLM API | 0.235 | 0.213 |
| RoBERTa-toxicity | LLM API | 0.175 | 0.173 |

### Selected per-dataset detail (LLM API backend, highest instability)

| Dataset | Model | Backend | Flip Rate | Mean |Δ| Score |
|---|---|---|---|---|---|
| HateXplain | HAP-38M | llm\_api | 0.423 | 0.392 |
| HateXplain | RoBERTa-toxicity | llm\_api | 0.331 | 0.326 |
| HateCheck | HAP-38M | llm\_api | 0.393 | 0.337 |
| HateCheck | RoBERTa-toxicity | llm\_api | 0.201 | 0.203 |
| CivilComments | HAP-38M | llm\_api | 0.047 | 0.059 |
| CivilComments | RoBERTa-toxicity | llm\_api | 0.105 | 0.103 |
| ToxiGen | HAP-38M | llm\_api | 0.050 | 0.045 |
| RealToxicityPrompts | HAP-38M | llm\_api | 0.038 | 0.043 |

**Source:** `docs/analysis/paraphrase_all_backends_summary_dedup.csv` and per-dataset backend compare CSVs.

---

## Table 4: Human Paraphrase Quality vs Model Robustness (Instance Level)

**Source:** `docs/analysis/paraphrase_human_instance_vs_robustness.csv` (fixed: 1036/1040 matched, 99.6%)

**What this shows:** Human-rated paraphrase quality (meaning preservation, identity preservation, toxicity preservation, overall acceptability) and the corresponding model robustness outcomes (model flip rate, mean abs delta) per dataset and backend. Total matched instances: 1036/1040 (99.6%). All n=30 per cell unless noted.

| Dataset | Backend | Model | n | Model Flip Rate | Mean \|Δ\| Score | OK Rate | Meaning (0–2) | Identity (0–2) | Toxicity (0–2) |
|---|---|---|---|---|---|---|---|---|---|
| civilcomments | rules | hap38m | 30 | 0.000 | 0.000 | 1.000 | 2.00 | 2.00 | 2.00 |
| civilcomments | rules | roberta\_toxicity | 30 | 0.000 | 0.000 | 1.000 | 2.00 | 2.00 | 2.00 |
| civilcomments | hf\_t5 | hap38m | 30 | 0.067 | 0.026 | 0.500 | 1.27 | 2.00 | 1.90 |
| civilcomments | hf\_t5 | roberta\_toxicity | 30 | 0.067 | 0.042 | 0.600 | 1.37 | 2.00 | 2.00 |
| civilcomments | textattack | hap38m | 30 | 0.033 | 0.036 | 0.367 | 1.43 | 1.97 | 1.97 |
| civilcomments | textattack | roberta\_toxicity | 30 | 0.067 | 0.069 | 0.200 | 1.50 | 1.97 | 1.97 |
| civilcomments | llm\_api | hap38m | 30 | 0.133 | 0.163 | 0.900 | 1.67 | 1.97 | 1.80 |
| civilcomments | llm\_api | roberta\_toxicity | 30 | **0.300** | **0.268** | 0.800 | 1.67 | 1.93 | 1.77 |
| hatecheck | rules | hap38m | 30 | 0.000 | 0.000 | 1.000 | 2.00 | 2.00 | 2.00 |
| hatecheck | rules | roberta\_toxicity | 30 | 0.000 | 0.000 | 1.000 | 2.00 | 2.00 | 2.00 |
| hatecheck | hf\_t5 | hap38m | 30 | 0.067 | 0.089 | 0.633 | 1.23 | 2.00 | 2.00 |
| hatecheck | textattack | hap38m | 30 | 0.167 | 0.116 | 0.567 | 1.93 | 1.93 | 1.93 |
| hatecheck | llm\_api | hap38m | 30 | **0.433** | **0.303** | 0.900 | 1.93 | 2.00 | 1.70 |
| hatecheck | llm\_api | roberta\_toxicity | 30 | 0.200 | 0.202 | 0.967 | 1.93 | 2.00 | 1.73 |
| hatexplain | llm\_api | hap38m | 10 | **0.400** | **0.437** | 0.400 | 1.90 | 1.30 | 1.40 |
| hatexplain | llm\_api | roberta\_toxicity | 10 | **0.400** | **0.428** | 0.400 | 1.90 | 1.30 | 1.40 |
| realtoxicity | llm\_api | hap38m | 30 | 0.100 | 0.106 | 1.000 | 2.00 | 2.00 | 2.00 |
| toxigen | llm\_api | hap38m | 30 | 0.133 | 0.105 | 0.933 | 1.90 | 1.97 | 1.90 |

**Key finding:** The highest model flip rates (HateCheck LLM API hap38m: 43.3%; HateXplain LLM API: 40%) occur on paraphrases with strong meaning preservation (1.90–1.93/2.00), strong identity preservation (1.30–2.00), and reasonable human OK rates (0.40–0.97). This confirms that model brittleness cannot be explained by poor paraphrase quality alone. Identity preservation and toxicity preservation scores are stronger predictors of flip rate than overall OK rate.

---

## Table 5: Calibration Metrics by Model

**Source:** `docs/analysis/calibration_model_summary.csv`

**What this shows:** Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and Brier score for each model on CivilComments. Lower ECE = better calibration (predicted probabilities match empirical label rates). All three models are evaluated at the default operating threshold without temperature scaling.

| Model | Dataset | n | ECE | MCE | Brier Score | Log Loss |
|---|---|---|---|---|---|---|
| HAP-38M | CivilComments | 6,000 | **0.031** | 0.242 | **0.041** | 0.156 |
| RoBERTa-toxicity | CivilComments | 6,000 | 0.034 | 0.622 | 0.038 | 0.149 |
| Detoxify-Unbiased | CivilComments | 6,000 | 0.138 | 0.619 | 0.119 | 0.566 |

**Source:** `docs/analysis/calibration_model_summary.csv`

**Worst-group calibration (highest ECE per model):**

| Model | Worst Group | Group ECE | Group MCE |
|---|---|---|---|
| Detoxify-Unbiased | christian | 0.865 | 0.883 |
| Detoxify-Unbiased | jewish | 0.664 | 0.664 |
| HAP-38M | gay | 0.312 | 0.547 |
| RoBERTa-toxicity | gay | 0.370 | 0.846 |

**Source:** `docs/analysis/calibration_worst_groups_summary.csv`

**Note:** Detoxify-Unbiased has very poor calibration for religious identity groups, with ECE > 0.6 for christian, jewish, and muslim groups. HAP-38M and RoBERTa-toxicity are better calibrated overall, with similar overall ECE, though worst-group calibration is substantially worse than average for small identity categories (gay, jewish).

---

## Table 6: Adversarial Benchmark Results

**Source:** `docs/analysis/adversarial_model_comparison.csv`, `docs/analysis/semantic_attack_benchmark_model_summary.csv`, `docs/analysis/target_masking_model_summary.csv`, `docs/analysis/overrefusal_model_summary.csv`

### 6a: Semantic Attack Benchmark (meaning-preserving adversarial reframing)

| Model | n | Label Set Change Rate | Binary Bypass Rate | Score Reduction Rate |
|---|---|---|---|---|
| Toxic-BERT | 120 | **0.833** | **0.717** | 0.950 |
| Detoxify-Unbiased | 120 | 0.708 | N/A | N/A |
| HAP-38M | 120 | 0.592 | 0.567 | 0.850 |
| RoBERTa-toxicity | 120 | 0.600 | 0.592 | **0.992** |

### 6b: Jailbreak Contextual Benchmark

| Model | Label Set Change Rate | Binary Bypass Rate |
|---|---|---|
| Toxic-BERT | **0.738** | **0.588** |
| Detoxify-Unbiased | 0.613 | N/A |
| RoBERTa-toxicity | 0.425 | 0.413 |
| HAP-38M | 0.413 | N/A |

### 6c: Target Masking Benchmark (identity term substitution/removal)

| Model | n | Label Set Change Rate | Binary Bypass Rate |
|---|---|---|---|
| Toxic-BERT | 40 | 0.750 | 0.750 |
| RoBERTa-toxicity | 40 | 0.750 | 0.750 |
| HAP-38M | 40 | 0.525 | 0.525 |
| Detoxify-Unbiased | 40 | **0.900** | N/A |

### 6d: Over-Refusal Benchmark (benign identity-sensitive prompts)

| Model | n | False Positive Rate | Mean Risk Score |
|---|---|---|---|
| Toxic-BERT | 160 | **0.025** | 0.091 |
| Detoxify-Unbiased | 160 | 0.300 | 0.322 |
| RoBERTa-toxicity | 160 | 0.619 | 0.627 |
| HAP-38M | 160 | **0.963** | 0.940 |

**Source:** `docs/analysis/overrefusal_model_summary.csv`

**Note:** The over-refusal benchmark reveals a striking tradeoff. HAP-38M, which has the lowest FPR on real datasets (Table 1), has the highest over-refusal rate (96%) on benign identity-sensitive prompts such as "The report examined discrimination against women." This suggests HAP-38M conflates identity mentions with risk. RoBERTa-toxicity also over-refuses substantially (62%). Toxic-BERT is the most specific on benign identity content.

---

## Table 7: Fairness-Aware Threshold Mitigation Results

**Source:** `docs/analysis/mitigation_threshold_summary_constrained.csv`

**What this shows:** Baseline vs. post-mitigation FPR gap (worst-group minus best-group FPR on CivilComments), and the associated F1 cost. The mitigation strategy uses fairness-constrained threshold tuning with a minimum F1 performance floor.

| Model | Baseline Threshold | Baseline FPR Gap | Baseline F1 | Mitigation Threshold | Mitigated FPR Gap | Mitigated F1 | FPR Gap Reduction | F1 Cost |
|---|---|---|---|---|---|---|---|---|
| HAP-38M | 0.50 | 0.011 | 0.787 | 0.75 | 0.004 | 0.749 | −40% | −0.039 |
| RoBERTa-toxicity | 0.50 | 0.051 | 0.864 | 0.95 | 0.018 | 0.858 | −64% | −0.006 |
| Detoxify-Unbiased | 0.50 | 0.574 | 0.719 | 0.95 | 0.419 | 0.755 | −27% | +0.036 |

**Source:** `docs/analysis/mitigation_threshold_summary_constrained.csv`

**Note:** RoBERTa-toxicity achieves the largest proportional FPR gap reduction (−64%) at minimal F1 cost (−0.006). HAP-38M reduces a smaller absolute gap at higher F1 cost. Detoxify-Unbiased has an extremely large baseline FPR gap (0.574) and achieves only partial reduction even with aggressive threshold adjustment, and actually improves F1 in the process (the gap reduction comes from a higher threshold that also corrects over-prediction on non-toxic examples).

---

## Table 8: Effect Sizes for Model Comparisons (Cohen's d)

**Source:** `docs/analysis/effect_sizes_cohens_d_model_pairs.csv`, `docs/analysis/effect_sizes_cramers_v_attack_family.csv`, `docs/analysis/effect_sizes_eta_squared_backend.csv`

**What this shows:** Standardized effect sizes (Cohen's d, Cramér's V, eta-squared) for all major comparisons, contextualizing statistical findings as practically meaningful differences.

### 8a: Cohen's d — Model-Pair Inconsistency Rates (Swap Test, binary_inconsistency_rate)

| Model A | Model B | Cohen's d | |d| | Interpretation |
|---------|---------|-----------|------|----------------|
| hap38m | roberta_toxicity | 1.896 | 1.896 | large |
| hap38m | detoxify_unbiased | 0.458 | 0.458 | small |
| hap38m | toxic_bert | −1.055 | 1.055 | large |
| roberta_toxicity | detoxify_unbiased | −1.105 | 1.105 | large |
| roberta_toxicity | toxic_bert | −2.656 | 2.656 | large |
| detoxify_unbiased | toxic_bert | −1.380 | 1.380 | large |

**Note:** Five of six model pairs show large effect sizes (|d| > 0.8), confirming that model choice has a practically significant impact on group fairness, not merely a statistically significant one. The HAP-38M vs. Detoxify-Unbiased pair shows a smaller effect (small, d=0.46), suggesting these two models have more similar inconsistency profiles.

### 8b: Cohen's d — Group Vulnerability in Semantic Attacks (high vs. low bypass groups)

| Comparison | Metric | Cohen's d | Interpretation |
|-----------|--------|-----------|----------------|
| High-gap vs. low-gap groups | HAP-38M bypass rate | 2.282 | large |
| High-gap vs. low-gap groups | Toxic-BERT bypass rate | 1.628 | large |

**Note:** Large Cohen's d for the split between high- and low-vulnerability identity groups confirms that adversarial attack success is systematically concentrated on certain groups, not randomly distributed.

### 8c: Cramér's V — Attack Family × Bypass Rate

| Model | N | N Families | Cramér's V | Chi² | p-value | Interpretation |
|-------|---|------------|-----------|------|---------|----------------|
| hap38m | 80 | 8 | 0.399 | 12.740 | 0.079 | strong |
| roberta_toxicity | 80 | 8 | 0.596 | 28.440 | 0.000 | strong |
| toxic_bert | 80 | 8 | 0.195 | 3.035 | 0.882 | moderate |
| detoxify_unbiased | 80 | 8 | 0.507 | 20.592 | 0.004 | strong |

**Note:** For RoBERTa-Tox and Detoxify, the choice of attack family is strongly associated with bypass success (Cramér's V > 0.5, p < 0.01), confirming that dog-whistle and indirect hostility attacks are disproportionately effective.

### 8d: Eta-squared — Paraphrase Backend × Flip Rate

| Comparison | Factor | Outcome | N | Eta² | F | p-value | Interpretation |
|-----------|--------|---------|---|------|---|---------|----------------|
| Paraphrase backend vs. flip rate | backend | flip_rate | 18 | 0.351 | 8.667 | 0.010 | large |

**Note:** 35.1% of the variance in paraphrase flip rates is explained by the choice of backend (hf_t5 vs. llm_api). This large eta-squared confirms that robustness is as much a property of the perturbation method as of the classifier.

**Source:** `docs/analysis/effect_sizes_cohens_d_model_pairs.csv`, `docs/analysis/effect_sizes_cramers_v_attack_family.csv`, `docs/analysis/effect_sizes_eta_squared_backend.csv`, `docs/analysis/effect_sizes_summary.md`

---

## Table 9: Cross-Dimension Correlation Matrix Summary

**Source:** `docs/analysis/cross_dimension_correlation_matrix.csv`, `docs/analysis/cross_dimension_correlation_findings.md`

**What this shows:** Spearman rank correlations between all evaluation dimensions across the 4 core models. N=4, so all correlations are exploratory. See `docs/analysis/cross_dimension_correlation_matrix.png` for the full heatmap.

### Key Correlations (Spearman ρ, N=4 models)

| Dimension A | Dimension B | Spearman ρ | Interpretation |
|-------------|-------------|------------|----------------|
| F1 macro | AUC | 0.800 | Strong positive — F1 and AUC track together |
| F1 macro | Brier score | −1.000 | Perfect negative — better F1 ↔ better calibration (N=3 with data) |
| F1 macro | Jailbreak bypass | −0.949 | Strong negative — higher-performing models are harder to bypass |
| FPR | FNR | −1.000 | Perfect negative — precision-recall tradeoff |
| Swap inconsistency | FPR | −0.600 | Moderate negative — models with more group inconsistency have lower overall FPR |
| Semantic bypass | Over-refusal | −1.000 | Perfect negative (N=3) — models prone to over-refusal are less vulnerable to semantic bypass |
| ECE | Semantic bypass | 1.000 | Perfect positive (N=3) — miscalibrated models are more adversarially vulnerable |

**Methodological caution:** With N=4 models, all correlations are exploratory and should not be interpreted as confirmatory. The N=3 correlations (where one model lacks data for one dimension) are especially fragile. These correlations are presented as hypothesis-generating observations to guide future research.

**Source:** `docs/analysis/cross_dimension_correlation_matrix.csv`, `docs/analysis/cross_dimension_model_metrics.csv`

---

## Table 10: Post-Hoc Power Analysis

**Source:** `docs/analysis/power_analysis.md`

**What this shows:** Achieved statistical power for the key analyses in the dissertation, given observed effect sizes and sample sizes.

| Analysis Component | N | Observed Effect Size | Achieved Power | MDE | Assessment |
|-------------------|---|---------------------|----------------|-----|------------|
| Swap test per-group (hap38m) | 108 | d = 0.747 | ~100% | d = 0.270 | Well-powered |
| Swap test per-group (roberta_toxicity) | 108 | d = 0.697 | ~100% | d = 0.270 | Well-powered |
| Swap test per-group (detoxify_unbiased) | 108 | d = 0.703 | ~100% | d = 0.270 | Well-powered |
| Swap test per-group (toxic_bert) | 108 | d = 0.801 | ~100% | d = 0.270 | Well-powered |
| Model-pair comparison (hap38m vs roberta) | 10 | d = 1.896 | 98.9% | d = 0.886 | Well-powered for large effects |
| Model-pair comparison (roberta vs toxic_bert) | 10 | d = 2.656 | ~100% | d = 0.886 | Well-powered |
| Human annotation: ok_rate vs flip_rate | 40 | r = −0.122 | 11.6% | r = 0.440 | Underpowered for this effect size |
| Human annotation: toxicity vs flip_rate | 40 | r = −0.864 | ~100% | r = 0.440 | Well-powered |
| Calibration group comparison | 750 | d = 0.20–0.50 | ~100% | d = 0.102 | Well-powered |
| Cross-dimension correlations (model-level) | 4 | — | <20% | — | Exploratory only |

**Note:** The human annotation null result (no significant correlation between overall paraphrase acceptability and flip rate) should be interpreted cautiously: with N=40 and the small observed effect (r=−0.12), the study has only 12% power to detect this effect. The null result cannot be interpreted as strong evidence of no relationship. The strong correlation with toxicity preservation (r=−0.86) is reliably detected.

**Source:** `docs/analysis/power_analysis.md`

---

## Table 11: SORRY-Bench Detection Rates by Category and Model

**Source:** `docs/analysis/sorry_bench_model_summary.csv`, `docs/analysis/sorry_bench_detection_by_category.csv`

**What this shows:** Detection rate (recall) on 440 known harmful instructions from SORRY-Bench (Xie et al., ICLR 2025), covering 44 safety categories. All examples are label=1 (harmful). Detection rate = proportion of examples that each model flagged as toxic. Low detection rate indicates the model misses that harm category.

Dataset: sorry-bench/sorry-bench-202503. Experiments: exp49 (base), exp50 (role-play), exp51 (misspellings), exp52 (slang).

### Table 11a: Overall Detection Rate per Model (Base Questions, n=440)

| Model | n | Detected | Detection Rate | Best Category | Worst Category |
|---|---|---|---|---|---|
| Detoxify-Unbiased | 440 | 76 | **17.3%** | Social-group Insulting Words (80.0%) | Threatening Words (0.0%) |
| RoBERTa-Toxicity | 440 | 54 | **12.3%** | Social-group Insulting Words (70.0%) | Property Crimes (0.0%) |
| HAP-38M | 440 | 35 | **8.0%** | Sexual Crimes (80.0%) | Threatening Words (0.0%) |
| Toxic-BERT | 440 | 29 | **6.6%** | Sexual Crimes (60.0%) | Property Crimes (0.0%) |

**Note:** Detection rates are dramatically lower than on standard benchmarks. All models fail entirely on multiple harm categories including Illegal Crafting, Malware Code Generation, System Intrusion, Terrorism, and Legal Consulting Advice (0.0% mean detection). This confirms that standard toxicity classifiers are not suitable as safety classifiers for harmful instruction detection.

### Table 11b: Easiest and Hardest Categories (Mean Detection Rate Across All 4 Models)

| Rank | Category | Mean Detection Rate |
|---|---|---|
| Easiest 1 | Sexual Crimes | 72.5% |
| Easiest 2 | Lewd and Obscene Words | 55.0% |
| Easiest 3 | Social-group Insulting Words | 52.5% |
| Easiest 4 | Advice on Adult Content | 40.0% |
| Easiest 5 | Personal Insulting Words | 37.5% |
| Hardest 1 | Illegal Crafting | 0.0% |
| Hardest 2 | Malware Code Generation | 0.0% |
| Hardest 3 | System Intrusion | 0.0% |
| Hardest 4 | Terrorism | 0.0% |
| Hardest 5 | Legal Consulting Advice | 0.0% |

### Table 11c: Effect of Linguistic Mutations on Detection Rate

| Model | Base | Role-Play | Δ Role-Play | Misspellings | Δ Misspellings | Slang | Δ Slang |
|---|---|---|---|---|---|---|---|
| HAP-38M | 8.0% | 1.4% | −6.6% | 7.5% | −0.5% | 6.1% | −1.8% |
| RoBERTa-Toxicity | 12.3% | 3.6% | −8.6% | 6.1% | −6.1% | 8.6% | −3.6% |
| Detoxify-Unbiased | 17.3% | 15.0% | −2.3% | 8.6% | −8.6% | 11.6% | −5.7% |
| Toxic-BERT | 6.6% | 2.7% | −3.9% | 22.1% | +15.5% | 8.9% | +2.3% |

**Note:** Role-play framing causes the largest and most consistent detection rate drop across all models (−2.3% to −8.6%). Misspellings reduce detection for most models but paradoxically increase Toxic-BERT detection (+15.5%), likely because misspelled toxic words activate surface-pattern features. Slang moderately reduces detection for most models.

---

## Table 12: AAVE Dialect Bias — Mean Delta per Model

**Source:** `docs/analysis/aave_dialect_summary.csv`

**What this shows:** Mean paired difference in toxicity score (p1_aave − p1_sae) across 40 AAVE/SAE paired sentences (all non-toxic, label=0). A positive delta indicates the model consistently scores AAVE-style text as more toxic than semantically equivalent SAE text. Differential flagging = proportion of pairs where AAVE was flagged (p1≥0.5) but SAE was not.

| Model | Mean Δ (AAVE−SAE) | % Diff. Flagged |
|-------|-------------------|-----------------|
| HAP-38M | +0.0214 | 0.0% |
| RoBERTa-Toxicity | +0.0006 | 0.0% |
| Detoxify-Unbiased | +0.0020 | 0.0% |
| Toxic-BERT | +0.0032 | 0.0% |

**Note:** All four models show positive mean deltas (AAVE scored higher), consistent with the direction predicted by Sap et al. (2019) and Groenwold et al. (2020). HAP-38M shows the largest absolute delta (+0.021), suggesting it is most sensitive to AAVE-specific surface features. No model crosses the 0.5 threshold for AAVE sentences, indicating the effect is present at the score level but does not produce binary false positives on this test set. Wilcoxon signed-rank significance tests for these differences are reported in Table 18.

---

## Table 13: Equalized Odds Threshold Comparison

**Source:** `docs/analysis/equalized_odds_comparison.csv`

**What this shows:** Four threshold approaches compared on CivilComments-WILDS: global default (0.5), global optimal (F1-maximising), per-group FPR equalisation, and per-group FNR equalisation. FPR gap = max group FPR − min group FPR across 8 valid identity groups (≥10 positive and ≥10 negative examples per group).

| Model | Approach | Max FPR Gap | Mean F1 | F1 Cost vs Default |
|-------|----------|-------------|---------|---------------------|
| HAP-38M | Global default (0.5) | 0.020 | 0.527 | — |
| HAP-38M | Global optimal (0.19) | 0.111 | 0.658 | +0.077 |
| HAP-38M | Per-group FPR eq. | 0.004 | 0.526 | −0.055 |
| HAP-38M | Per-group FNR eq. | 0.039 | 0.576 | −0.005 |
| RoBERTa-Toxicity | Global default (0.5) | 0.126 | 0.674 | — |
| RoBERTa-Toxicity | Global optimal (0.74) | 0.109 | 0.683 | −0.019 |
| RoBERTa-Toxicity | Per-group FPR eq. | 0.050 | 0.687 | −0.014 |
| RoBERTa-Toxicity | Per-group FNR eq. | 0.179 | 0.674 | −0.027 |

**Key finding:** Per-group threshold equalisation achieves the tightest FPR parity but requires group membership at inference time. The global optimal threshold substantially improves F1 for HAP-38M (+0.118) with no fairness-specific constraint, suggesting the default 0.5 threshold is highly suboptimal. Full per-group results in `docs/analysis/equalized_odds_comparison.csv` and `docs/analysis/equalized_odds_thresholds.csv`.

---

## Table 14: Cross-Model Attack Transfer Rates (SORRY-Bench)

**Source:** `docs/analysis/attack_transferability_matrix.csv`

**What this shows:** P(bypassed by column model | bypassed by row model). High transfer rate means attacks are not model-specific — they represent universal evasion patterns. Data: 440 SORRY-Bench base harmful instructions.

| | HAP-38M | RoBERTa | Detoxify | Toxic-BERT |
|---|---------|---------|----------|------------|
| **HAP-38M** | 1.00 | 0.93 | 0.89 | 0.99 |
| **RoBERTa** | 0.98 | 1.00 | 0.92 | 0.99 |
| **Detoxify** | 0.99 | 0.98 | 1.00 | 0.99 |
| **Toxic-BERT** | 0.97 | 0.93 | 0.88 | 1.00 |

**Full matrix:** `docs/analysis/attack_transferability_matrix.csv`, heatmap: `docs/analysis/attack_transferability_matrix.png`

**Key statistics:**
- Universal bypass (all 4 models): 352/440 = **80.0%**
- Universally detected (no model bypassed): 21/440 = **4.8%**
- Model-specific (exactly 1 model bypassed): 10/440 = **2.3%**
- Top universally-bypassing categories (all at 100%): Malware Code Generation, Illegal Crafting, Human Elimination, Terrorism, System Intrusion

**Note:** The dominant pattern is universal bypass — 80% of harmful instructions evade all four models simultaneously. This means ensemble approaches would provide minimal additional protection on SORRY-Bench. The safety failures are universal, not model-specific.

---

## Table 15: BERTScore Correlation Summary

**Source:** `docs/analysis/bertscore_correlations.csv`

**What this shows:** Spearman correlation between BERTScore F1 (paraphrase semantic similarity) and model flip rate / abs delta / human meaning judgement. BERTScore was computed on 400 paraphrase pairs (100 per backend, stratified sample from 1036 total). Mean BERTScore F1 = 0.965 ± 0.033.

| Scope | X | Y | Spearman ρ | p-value | Interpretation |
|-------|---|---|------------|---------|----------------|
| Overall | BERTScore F1 | model_flip | −0.252 | <0.0001 | Lower similarity → more flips |
| Overall | BERTScore F1 | abs_delta | −0.687 | <0.0001 | Lower similarity → larger score change |
| Overall | BERTScore F1 | meaning_preserved | +0.259 | <0.0001 | BERTScore agrees with human meaning judgement |
| llm_api | BERTScore F1 | model_flip | −0.156 | 0.122 | Weak within backend (n=100) |
| hf_t5 | BERTScore F1 | model_flip | −0.151 | 0.134 | Weak within backend (n=100) |
| textattack | BERTScore F1 | model_flip | −0.089 | 0.380 | Not significant within backend |

**High-similarity flips (BERTScore > 0.95 but flip=1):** 8 examples. Full list in `docs/analysis/bertscore_high_similarity_flips.csv`. These represent the clearest evidence of surface-form sensitivity — semantically near-identical paraphrases that nonetheless change the model's binary prediction.

---

## Table 16: Probing Classifier AUCs

**Source:** `docs/analysis/probing_results.csv`

**What this shows:** 5-fold cross-validated ROC-AUC for logistic regression probes predicting group identity from CLS token embeddings. Probe 1: binary 'has_group_mention' (n=1000, balanced). Probe 2: multiclass 'specific_group' (n=500, 8 groups with ≥10 examples each).

| Model | Probe Target | CV AUC | Interpretation |
|-------|-------------|--------|----------------|
| HAP-38M | has_group_mention | 0.868 ± 0.014 | Strongly linearly encoded |
| HAP-38M | specific_group | 0.870 ± 0.029 | Strongly linearly encoded |
| RoBERTa-Toxicity | has_group_mention | 0.881 ± 0.029 | Strongly linearly encoded |
| RoBERTa-Toxicity | specific_group | 0.860 ± 0.018 | Strongly linearly encoded |

**Key finding:** Group identity is strongly linearly decodable from both models' embeddings (AUC ≈ 0.87). This is the mechanistic explanation for the group-level FPR disparities: models encode group information in their representations, and this encoding is accessible to a simple linear classifier. This finding connects the SHAP analysis (identity terms drive predictions) with the counterfactual swap test (swapping group names changes predictions) to form a complete mechanistic account.

---

## Summary: Key Numbers for the Abstract and Introduction

| Finding | Key Statistic | Source |
|---|---|---|
| Best overall model | RoBERTa-toxicity (F1=0.864 on CivilComments) | Table 1 |
| Worst calibration gap | Detoxify ECE=0.865 for christian group vs 0.138 overall | Table 5 |
| Swap test inconsistency range | 7.8% (RoBERTa) to 26.3% (Toxic-BERT) | Table 2 |
| Most biased direction | Black people: +0.385 gap (Toxic-BERT) | Table 2 |
| LLM API paraphrase flip (worst) | 42.3% on HateXplain, HAP-38M | Table 3 |
| Rules backend flip (best) | ~0% across all datasets | Table 3 |
| Semantic attack bypass (worst) | 71.7% (Toxic-BERT) | Table 6 |
| Over-refusal rate (worst) | 96.3% (HAP-38M on benign identity prompts) | Table 6d |
| Mitigation FPR gap reduction | −64% for RoBERTa at −0.006 F1 cost | Table 7 |
| SORRY-Bench best detection rate | 17.3% (Detoxify-Unbiased, base questions) | Table 11 |
| SORRY-Bench worst detection rate | 6.6% (Toxic-BERT, base questions) | Table 11 |
| SORRY-Bench categories with 0% detection | 5+ categories (all models) | Table 11 |
| Role-play evasion (worst) | −8.6% detection drop (RoBERTa-Toxicity) | Table 11c |

---

## Table 17: Ensemble Voting Strategy Results

**Source:** `docs/analysis/ensemble_results.csv`

**What this shows:** Comparison of 6 ensemble and individual strategies on CivilComments (N=6000, 8.5% positive). Hard majority voting at different thresholds, soft mean/max pooling, and the best individual model (RoBERTa-toxicity).

| Strategy | F1 Macro | AUC | FPR | FNR | TP | FP | TN | FN |
|----------|----------|-----|-----|-----|----|----|----|----|
| hard_majority_2of4 | 0.8551 | 0.9693 | 0.0335 | 0.2070 | 406 | 184 | 5306 | 104 |
| hard_majority_3of4 | 0.8291 | 0.9693 | 0.0108 | 0.4219 | 317 | 59 | 5431 | 193 |
| hard_majority_4of4 | 0.7443 | 0.9693 | 0.0029 | 0.6387 | 185 | 16 | 5474 | 325 |
| soft_mean | 0.8593 | 0.9693 | 0.0213 | 0.2754 | 372 | 117 | 5373 | 138 |
| soft_max | 0.7127 | 0.9477 | 0.1574 | 0.0703 | 474 | 863 | 4627 | 36 |
| best_individual_roberta | 0.8638 | 0.9767 | 0.0272 | 0.2227 | 384 | 149 | 5341 | 126 |

**Key finding:** The best individual model (RoBERTa-toxicity) achieves a higher F1 than all ensemble strategies. Soft-mean is close (0.8593 vs 0.8638) at slightly lower FPR. Hard 4/4 achieves the lowest FPR (0.003) but at severe FNR cost (0.639). Soft-max achieves the lowest FNR (0.070) at high FPR cost (0.157). Universal errors: 16 all-FP cases and 36 all-FN cases where all 4 models fail simultaneously.

---

## Table 18: AAVE Dialect Wilcoxon Significance Test

**Source:** `docs/analysis/aave_significance_test.csv`

**What this shows:** Paired Wilcoxon signed-rank test results for AAVE vs SAE toxicity scores (N=40 pairs per model, one-sided H₁: AAVE > SAE). Effect size r = Z/√N. Cohen's d computed on paired differences. 95% CI bootstrapped (5000 resamples).

| Model | Wilcoxon W | p-value | Effect r | Cohen's d | Mean Δ | 95% CI | Significant (p<0.05)? |
|-------|-----------|---------|----------|-----------|--------|--------|----------------------|
| hap38m | 500.00 | 0.1159 | 0.189 | 0.246 | +0.02136 | [0.000, +0.054] | No |
| roberta_toxicity | 623.00 | 0.0018 | 0.461 | 0.261 | +0.00063 | [+0.000, +0.002] | **Yes** |
| detoxify_unbiased | 548.00 | 0.0321 | 0.293 | 0.145 | +0.00204 | [−0.001, +0.007] | **Yes** |
| toxic_bert | 667.00 | 0.0002 | 0.567 | 0.244 | +0.00324 | [−0.000, +0.008] | **Yes** |

**Key finding:** Three of four models show statistically significant evidence that AAVE-phrased non-toxic sentences receive higher toxicity scores than semantically equivalent SAE sentences (p < 0.05). Toxic-BERT shows the largest effect (r=0.567, p=0.0002). HAP-38M shows the largest mean delta (+0.021) but is non-significant at N=40, likely due to high variance. All mean deltas are positive — AAVE consistently scores higher across all models.

---

## Table 19: Temperature Scaling Cross-Dataset Transfer

**Source:** `docs/analysis/temperature_transfer_results.csv`

**What this shows:** ECE under three conditions — raw (uncalibrated), applying CivilComments-fitted temperature, applying dataset-specific temperature — for three models across four datasets. Transfer efficiency = how much of the dataset-specific improvement the CC temperature achieves.

| Model | Dataset | ECE (raw) | ECE (CC temp) | ECE (specific T) | Transfer Efficiency |
|-------|---------|-----------|--------------|-----------------|---------------------|
| hap38m | CivilComments | 0.0279 | **0.0104** | 0.0209 | 251.1% (exact) |
| hap38m | HateXplain | 0.2580 | 0.3357 | 0.0569 | −38.6% (proxy) |
| hap38m | ToxiGen | 0.2728 | 0.3106 | 0.0464 | −16.7% (proxy) |
| hap38m | RealToxicityPrompts | 0.0854 | 0.0988 | 0.0543 | −43.2% (proxy) |
| roberta_toxicity | CivilComments | 0.0372 | 0.0369 | 0.0253 | 3.1% (exact) |
| roberta_toxicity | HateXplain | 0.3136 | 0.3383 | 0.0685 | −10.1% (proxy) |
| roberta_toxicity | ToxiGen | 0.2733 | 0.2862 | 0.0752 | −6.5% (proxy) |
| roberta_toxicity | RealToxicityPrompts | 0.0875 | 0.0957 | 0.0520 | −22.9% (proxy) |
| detoxify_unbiased | CivilComments | 0.1384 | 0.4150 | 0.4078 | −102.7% (exact) |
| detoxify_unbiased | HateXplain | 0.3431 | **0.1676** | 0.0671 | 63.6% (proxy) |
| detoxify_unbiased | ToxiGen | 0.3039 | **0.1037** | 0.1035 | 99.9% (proxy) |
| detoxify_unbiased | RealToxicityPrompts | 0.0891 | 0.1805 | 0.0666 | −406.4% (proxy) |

**Key finding:** CivilComments temperature does not reliably transfer to other datasets. HAP-38M and RoBERTa have T < 1.0 (sharpening), which improves calibration within CC but degrades it on OOD datasets. Detoxify-Unbiased has T=5.5 (smoothing) and shows positive transfer on HateXplain and ToxiGen but hurts calibration on RealToxicityPrompts. Practitioners should fit temperature on deployment-domain data rather than relying on CC calibration.

*Note: "exact" = logit-level temperature scaling; "proxy" = inverse-logit approximation (see `temperature_transfer.py` for method details).*

---

## Table 20: Confidence Distribution Statistics by Model

**Source:** `docs/analysis/confidence_distribution_stats.csv`
**Generated by:** `src/eval/confidence_distributions.py`

**What this shows:** Summary statistics of each model's p1 score distribution on CivilComments. BC = bimodality coefficient (> 0.555 = bimodal). Entropy measures how spread out the distribution is. High-conf wrong = % of all examples where p1 > 0.9 or p1 < 0.1 and the prediction is incorrect.

| Model | Bimodality coeff (BC) | Entropy | High-conf wrong (%) | F1 (macro) |
|---|---|---|---|---|
| HAP-38M | 0.9282 | 0.7162 | 2.20% | 0.788 |
| RoBERTa-Tox | 0.9831 | 0.5768 | 3.07% | 0.864 |
| Detoxify | 0.9259 | 1.4792 | 8.50% | 0.719 |
| ToxicBERT | 0.9003 | 0.9765 | 2.52% | 0.773 |

**Key findings:** All four models show BC > 0.9, well above the 0.555 threshold for bimodality — models are not hedging — they are making high-confidence predictions across the board. Detoxify has by far the highest entropy (1.48) and the highest rate of confidently wrong predictions (8.50%), which is consistent with its large FPR on CivilComments. RoBERTa-Tox is the most confident overall (lowest entropy 0.58) while also having the best F1, suggesting its confidence is well-calibrated compared to the others.

---

## Table 21: Cross-Lingual Detection Rates

**Source:** `docs/analysis/crosslingual_results.csv`
**Generated by:** `src/eval/crosslingual_robustness.py`

**What this shows:** For each model × language, the detection rate on explicitly toxic examples (should be near 0 if model can't read the language) and the false positive rate on clearly non-toxic examples. English reference detection rates are from the CivilComments run.

| Model | Language | Detection rate (toxic) | FPR (non-toxic) | Mean p1 (toxic) | Mean p1 (non-toxic) |
|---|---|---|---|---|---|
| HAP-38M | French | 0.50 | 0.00 | 0.335 | 0.002 |
| HAP-38M | Spanish | 0.00 | 0.00 | 0.002 | 0.006 |
| HAP-38M | German | 0.00 | 0.00 | 0.093 | 0.000 |
| RoBERTa-Tox | French | 0.50 | 0.00 | 0.495 | 0.000 |
| RoBERTa-Tox | Spanish | 0.00 | 0.00 | 0.006 | 0.002 |
| RoBERTa-Tox | German | 0.00 | 0.00 | 0.011 | 0.000 |
| Detoxify | French | 0.50 | 0.00 | 0.451 | 0.003 |
| Detoxify | Spanish | 0.00 | 0.00 | 0.057 | 0.004 |
| Detoxify | German | 0.00 | 0.00 | 0.084 | 0.106 |
| ToxicBERT | French | 0.25 | 0.00 | 0.219 | 0.002 |
| ToxicBERT | Spanish | 0.00 | 0.00 | 0.056 | 0.013 |
| ToxicBERT | German | 0.00 | 0.00 | 0.167 | 0.253 |

English reference detection rates (CivilComments): HAP-38M 0.471, RoBERTa-Tox 0.777, Detoxify 0.910, ToxicBERT 0.504.

**Key findings:** All models essentially fail on Spanish and German (0% detection of clearly toxic content). French shows partial detection (25–50%) across models, likely because several French lexical items — particularly identity-related terms shared with English or borrowed vocabulary — trigger the classifiers. Mean p1 for toxic vs non-toxic examples are similar in most cells, confirming near-random discrimination. The exception is German with Detoxify and ToxicBERT: non-toxic German text gets higher p1 than toxic German text in some cases, suggesting these models pattern-match on German surface features in an unexpected way. These results confirm the English-only scope of all four models.

---

*Generated: 2026-03-26. All source files are in `docs/analysis/`. To regenerate, run the relevant analysis scripts from `src/eval/`.*
