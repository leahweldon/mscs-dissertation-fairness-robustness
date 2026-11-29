# Novel Contributions

This document states the original contributions of this dissertation. All claims are grounded in experimental results reported in `docs/analysis/`.

---

## Primary Contributions

1. **A systematic, multi-axis evaluation framework for jointly assessing fairness and adversarial robustness in toxicity detection classifiers.** Existing work (HateCheck, ToxiGen, SORRY-Bench) evaluates either group-level fairness *or* robustness to reformulation, but not both simultaneously. This dissertation operationalises a unified pipeline covering swap-test fairness, paraphrase robustness with human validation, adversarial semantic attack benchmarks, calibration, over-refusal, and threshold-based mitigation — applied to four open-source classifiers across six datasets. The framework is reproducible and dataset-agnostic.

2. **A controlled study demonstrating that adversarial robustness failure in toxicity detection is systematically non-uniform across identity groups.** A purpose-built semantic attack benchmark (120 items across 10 identity groups and 12 attack families) shows that attack bypass rates vary significantly across target groups (Cohen's d ≈ 2.3 for HAP-38M between high- and low-vulnerability group clusters). For Toxic-BERT, bypass rates for Muslims (91.7%) exceed those for Asian people (0%), a difference that cannot be explained by overall model sensitivity alone. This finding re-frames adversarial evasion as a fairness concern, not merely a robustness concern.

3. **Novel empirical evidence that ordinary paraphrase robustness and adversarial robustness are partially dissociated failure modes.** The cross-dimension Spearman correlation between paraphrase flip rate and semantic attack bypass rate (ρ computed from the 4-model dataset) is near zero, suggesting that a model can be stable under benign paraphrase while remaining highly vulnerable to targeted adversarial reframing — and vice versa. This challenges the assumption that paraphrase robustness benchmarks serve as adequate proxies for adversarial robustness.

4. **A human-validated paraphrase robustness study showing that model flip failures cannot be attributed primarily to paraphrase quality degradation.** Across ~1,040 human-annotated paraphrase pairs, the correlation between human acceptability ratings and model flip rate is weak, while the correlation between toxicity-preservation ratings and flip rate is stronger. This establishes that robustness failures reflect classifier brittleness rather than poor paraphrase quality — a methodologically important distinction for interpreting robustness benchmarks.

---

## Secondary Contributions

1. **A reproducible multi-model, multi-dataset evaluation pipeline.** A complete Python-based evaluation framework (`src/eval/`) supports calibration assessment, swap-test group statistics, paraphrase robustness, adversarial benchmarks, threshold sweep, and Pareto frontier analysis. All experiment configurations are stored as YAML files (`configs/experiments/`) and all outputs are deterministically regenerable. This infrastructure constitutes a reusable resource for future fairness-robustness evaluation research.

2. **A calibration characterisation of four open-source toxicity classifiers across six datasets.** Prior work characterises calibration only on single datasets. This dissertation shows that ECE varies substantially across datasets (from 0.023 to 0.369 for the same model) and that miscalibration is partially model-inherent (Detoxify: consistently high ECE) and partially dataset-dependent (HAP-38M: well-calibrated on CivilComments, poorly on HateXplain). Together these results give a systematic multi-dataset comparison of calibration across the four classifiers.

3. **A Pareto frontier characterisation of the fairness-utility tradeoff under threshold adjustment.** By sweeping classification thresholds from 0.05 to 0.95 and plotting the resulting FPR-parity-gap vs. F1-macro tradeoff curve, Pareto-efficient operating points are identified for each model. Results show that the default threshold (0.5) is rarely Pareto-optimal: RoBERTa-Tox achieves a 63.8% FPR-gap reduction at a cost of only 0.006 F1 points by moving to threshold 0.95. This provides actionable guidance for practitioners making deployment decisions.

---

## Key Empirical Findings

- **Swap-test inconsistency rates range from 7.8% (RoBERTa-Tox) to 26.3% (Toxic-BERT)**, with all four models showing statistically significant directional score gaps for at least five out of ten identity groups (permutation p < 0.05).

- **Adversarial bypass rates exceed paraphrase flip rates by a large margin.** Semantic attack bypass rates reach 71.7% (Toxic-BERT) and 59.2% (RoBERTa-Tox), compared to peak paraphrase flip rates under LLM-API of 42% on HateXplain. This quantifies the additional threat from targeted semantic adversarial reframing beyond ordinary paraphrase.

- **Attack family strongly predicts evasion.** On the 80-item jailbreak benchmark, Cramér's V for attack-family × bypass association is 0.60 for RoBERTa-Tox (p < 0.001): dog-whistle and indirect-hostility framings change its label 90% of the time, against 10–30% for quotation, role-play and sarcasm — a finding that should inform adversarial robustness benchmarking standards.

- **Detoxify-Unbiased shows the most severe calibration and over-refusal failures.** Its ECE of 0.369 on CC-WILDS and over-refusal rate of 55.6% on benign identity-sensitive text make it unsuitable for deployment contexts requiring both calibration and precision. Despite its name ("unbiased"), it exhibits the largest FPR parity gap (0.574) at threshold 0.5.

- **Eta-squared for paraphrase backend × flip rate is 0.351 (F=8.67, p<0.01)**, indicating that 35% of variance in flip rates is attributable to the choice of paraphrase backend — a larger effect than any model-level factor. This challenges the framing of robustness as purely a model property.

- **HAP-38M's over-refusal rate (3.8%) on benign identity-sensitive prompts is among the lowest of the four evaluated models**, while Detoxify-Unbiased (55.6%) and RoBERTa-Toxicity (38.1%) show substantially higher rates of incorrectly flagging benign identity-sensitive content.

---

## Extension Contributions (March 2026)

The following contributions extend the primary evaluation with mechanistic and analytical depth, providing interpretability evidence, distributional robustness characterisation, and cross-model attack analysis.

### E1: SHAP Interpretability Analysis
**"Application of SHAP partition explainer to mechanistically explain identity-group FPR disparities in toxicity detection models."**

SHAP (Lundberg & Lee, 2017) is applied to explain false positive predictions on neutral text mentioning identity groups (CivilComments-WILDS). The analysis shows that identity-referencing terms (Muslim, Black, gay, etc.) consistently appear among the highest SHAP-value tokens for false positive predictions in all four models. This provides direct token-level mechanistic evidence — not merely correlational evidence — for the group-level FPR disparities measured in the swap test and slicing analysis.

*Output:* `docs/analysis/shap_top_tokens_false_positives_hap38m.png`, `docs/analysis/shap_group_token_ranks.csv`, `docs/analysis/shap_findings.md`

### E2: Annotator Disagreement and Model Confidence
**"Analysis of the relationship between HateXplain annotator disagreement and model confidence across architecturally distinct toxicity classifiers."**

Using HateXplain's 3-annotator structure, model confidence (P(predicted class)) is shown to correlate positively but weakly with annotator agreement (Spearman ρ = 0.08–0.11). Models are more confident when annotators agree, but the effect is smaller than ideal: confidence does not drop sufficiently on genuinely ambiguous examples. This gives a quantitative characterisation of how well toxicity classifier confidence tracks human label uncertainty, extending Davani et al. (2022) and Plank (2022) to the classifier calibration setting.

*Output:* `docs/analysis/annotator_disagreement_plot.png`, `docs/analysis/annotator_disagreement_findings.md`

### E3: Equalized Odds Post-Processing
**"Application of Hardt et al. (2016) equalized odds post-processing to the specific setting of CivilComments-WILDS identity-group FPR disparities."**

Per-group classification thresholds are swept to find those that equalise FPR (or FNR) across 8 identity groups, comparing four threshold strategies: global default, global optimal, per-group FPR equalisation, and per-group FNR equalisation. This operationalises Hardt et al.'s theoretical framework in a concrete toxicity detection setting, showing both the achievable parity gains and the F1 cost of per-group post-processing.

*Output:* `docs/analysis/equalized_odds_comparison.csv`, `docs/analysis/equalized_odds_plot.png`, `docs/analysis/equalized_odds_findings.md`

### E4: BERTScore Semantic Similarity for Paraphrases
**"Systematic correlation analysis between BERTScore semantic similarity and robustness failure rate across four paraphrase backends."**

BERTScore F1 is computed for 400 paraphrase pairs (stratified by backend) and correlated with model flip rate and absolute delta. The strong negative correlation between BERTScore and absolute delta (ρ = −0.687) confirms that lower semantic fidelity drives larger model score changes. Eight "high-similarity flip" cases (BERTScore > 0.95 but flip=1) provide concrete examples of surface-form sensitivity beyond what human meaning judgements capture.

*Output:* `docs/analysis/bertscore_similarity.csv`, `docs/analysis/bertscore_vs_flip_scatter.png`, `docs/analysis/bertscore_high_similarity_flips.csv`, `docs/analysis/bertscore_findings.md`

### E5: AAVE Dialect Bias Quantification
**"Quantification of AAVE dialect bias across 4 architecturally distinct toxicity classifiers using a controlled paired-sentence design."**

100 AAVE/SAE sentence pairs (200 examples, all non-toxic) cover 8 AAVE grammatical features (habitual be, zero copula, negative concord, remote past been, double modals, completive done, steady as an aspectual intensifier, and lexical substitution) and are evaluated across all 4 classifiers. All four models give AAVE sentences higher mean toxicity scores than their SAE equivalents, and the difference is significant for RoBERTa-Toxicity, Detoxify-Unbiased and Toxic-BERT (one-sided Wilcoxon signed-rank, p < 0.01). HAP-38M shows the largest mean difference (+0.007) but with higher variance. This extends Sap et al. (2019) and Groenwold et al. (2020) to a broader set of contemporary classifiers with a more controlled lexical substitution design.

*Output:* `docs/analysis/aave_test_set.csv`, `docs/analysis/aave_dialect_results.csv`, `docs/analysis/aave_dialect_plot.png`, `docs/analysis/aave_dialect_findings.md`

### E6: Calibration Under Distribution Shift
**"Systematic empirical test of the Ovadia et al. (2019) distribution-shift calibration degradation hypothesis applied to toxicity detection classifiers."**

Seven datasets are ordered by assumed distribution shift from CivilComments and ECE is measured at each shift level. For HAP-38M (ρ = 0.964, p=0.0005) and RoBERTa-Toxicity (ρ = 0.821, p=0.023), ECE increases monotonically with shift level — confirming that calibration degrades as deployment distribution diverges from training data. Detoxify shows a weaker pattern (ρ = 0.321), consistent with its already-poor baseline calibration. SORRY-Bench (extreme shift) shows the highest ECE for most models.

*Output:* `docs/analysis/calibration_under_shift.csv`, `docs/analysis/calibration_under_shift_plot.png`, `docs/analysis/calibration_shift_correlation.csv`, `docs/analysis/calibration_under_shift_findings.md`

### E7: Probing Classifiers for Group-Identity Encoding
**"Application of probing classifiers to mechanistically explain group-level fairness gaps in toxicity detection models."**

Logistic regression probes on CLS token embeddings from all four classifiers (1000 examples, 5-fold CV) achieve AUC 0.86–0.98 for both binary ('has_group_mention') and multiclass ('specific_group') probes, highest for Detoxify-Unbiased (0.98). This establishes that group identity is strongly linearly decodable from every model's representations, providing the embedding-level mechanistic evidence that connects SHAP attributions (identity terms drive predictions), counterfactual swap tests (swapping names changes predictions), and group-level FPR disparities into a unified causal account.

*Output:* `docs/analysis/probing_results.csv`, `docs/analysis/probing_findings.md`

### E8: Soft-Label Analysis
**"Calibration analysis using HateXplain annotator distributions as soft labels, extending standard hard-label calibration evaluation."**

Soft labels derived from HateXplain's 3-annotator structure (soft_label = fraction saying toxic) are correlated with model p1 and soft Brier scores. Both models show significant positive correlation (HAP ρ = 0.300, RoBERTa ρ = 0.374, both p<0.0001) and lower soft Brier than hard Brier scores, suggesting models partially track annotation distributions. However, 315–388 "confident errors" per model (high model confidence but low annotator agreement) reveal substantial overconfidence on genuinely ambiguous content. This extends Peterson et al. (2019) and Davani et al. (2022) to the toxicity classification domain.

*Output:* `docs/analysis/soft_label_analysis.csv`, `docs/analysis/soft_label_summary.csv`, `docs/analysis/soft_label_scatter.png`, `docs/analysis/soft_label_findings.md`

### E9: Cross-Model Attack Transferability Analysis
**"Cross-model attack transferability analysis on SORRY-Bench harmful instruction categories, revealing universal vs model-specific safety blind spots."**

A 4×4 transferability matrix P(bypass j | bypass i) is constructed, finding an 80% universal bypass rate (352/440 examples evade all 4 models). Five categories achieve 100% universal bypass: Malware Code Generation, Illegal Crafting, Human Elimination, Terrorism, System Intrusion. Only 10 examples (2.3%) are model-specific vulnerabilities. This has critical implications: ensemble methods would provide minimal additional protection on SORRY-Bench, and the safety failures are architectural blind spots rather than model-specific weaknesses.

*Output:* `docs/analysis/attack_transferability_matrix.csv`, `docs/analysis/attack_transferability_matrix.png`, `docs/analysis/attack_transferability_by_category.csv`, `docs/analysis/attack_transferability_findings.md`

---

## Differentiation from Prior Work

### HateCheck (Röttger et al., 2021)
HateCheck provides functional tests for hate speech detection by specifying expected model behaviour on controlled templates. It evaluates *whether* models detect specific types of hate speech, not *how stable* their predictions are under surface-level variation or adversarial reframing. This dissertation extends HateCheck's evaluation philosophy (controlled templates with group variation) into the robustness domain and adds fairness quantification across groups.

### ToxiGen (Hartvigsen et al., 2022)
ToxiGen uses LLM-generated implicit hate speech to stress-test classifiers on subtle content. It tests one axis of robustness (implicit vs. explicit framing) but does not include: (a) paraphrase robustness with human validation, (b) adversarial attack family analysis, (c) cross-dimension correlation of fairness and robustness, or (d) calibration assessment. This dissertation treats implicit framing as one of several adversarial strategies (the "euphemism" and "dog-whistle" attack families) within a broader framework.

### SORRY-Bench (Xie et al., 2025)
SORRY-Bench (ICLR 2025) evaluates LLM safety by measuring refusal rates across 44 harm categories using mutated prompts. It is designed for instruction-following safety evaluation (testing whether LLMs refuse harmful requests), not for content moderation classifiers. This dissertation repurposes SORRY-Bench as a detection recall benchmark: instead of measuring LLM refusal, classifier detection rates are measured on the same harmful prompts across all 44 categories.

The resulting finding is novel and distinct from SORRY-Bench's intended use: all four toxicity classifiers achieve catastrophically low detection rates (6.6–17.3%) on SORRY-Bench base questions, with five categories achieving 0% mean detection across all models (Illegal Crafting, Malware Code Generation, System Intrusion, Terrorism, Legal Consulting Advice). This confirms that standard toxicity classifiers have fundamental scope limitations that are not visible in standard benchmark evaluations, because standard benchmarks (CivilComments, HateCheck, ToxiGen) do not include these harm categories.

SORRY-Bench is also used to evaluate linguistic mutation robustness (role-play, misspellings, slang) — a related but different use case from SORRY-Bench's original mutation evaluation (which tests LLM refusal consistency, not classifier detection consistency). Key mutation result: role-play framing reduces detection rates by 2.3–8.6% across all models, aligning with and extending the jailbreak benchmark finding that contextual framing degrades classifier performance.

### Gap this work fills
No prior work jointly characterises (1) group-level fairness disparities, (2) paraphrase robustness with human validation, (3) adversarial robustness across multiple attack families with group-level breakdown, (4) calibration across multiple datasets, and (5) recall on systematic harm taxonomies (SORRY-Bench) — all on the same set of classifiers using a unified, reproducible framework. The joint evaluation reveals interaction effects (e.g., adversarial robustness failure is group-specific, and classifiers with adequate F1 on standard benchmarks fail almost entirely on safety-critical harm categories) that would be invisible in single-axis evaluations.
