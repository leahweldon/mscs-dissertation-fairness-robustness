# Threats to Validity

This document provides a critical analysis of the threats to validity in this dissertation's experimental work.

---

## 1. Internal Validity

Internal validity concerns whether the experimental results can be attributed to the factors being studied, rather than to confounds or methodological artefacts.

### 1.1 Annotation subjectivity in human evaluation

**Threat:** The human paraphrase annotation study was conducted by a single annotator (the researcher). All 1,040 annotation decisions on meaning preservation, fluency, identity preservation, toxicity preservation, and overall acceptability reflect one person's judgements. Single-annotator studies cannot estimate inter-annotator agreement and may systematically reflect the annotator's background, language variety, and familiarity with the domains covered.

**Impact:** Moderate. The annotation dimensions are operationalised with concrete 0–2 scales with definitions, reducing but not eliminating subjectivity. The main use of these annotations is to test whether model robustness failures correlate with paraphrase quality; single-annotator studies are common in this type of exploratory analysis. However, the conclusions should be treated as indicative rather than definitive.

**Mitigation:** Annotation instructions were written before annotation began and applied consistently. Cases of uncertainty were flagged in the `reason` and `notes` columns. The annotation CSVs are provided in full in `docs/analysis/` (`paraphrase_human_check_{civilcomments,hatecheck,hatexplain,realtoxicityprompts,toxigen}_final.csv`) for transparent inspection.

### 1.2 Sample sizes for adversarial benchmarks

**Threat:** The adversarial benchmarks (swap test, semantic attack, target masking, over-refusal, leetspeak) use relatively small fixed test sets (40–540 instances). Point estimates based on small n have high variance and may not generalise beyond the specific instances constructed.

**Impact:** Moderate. The synthetic benchmarks are intentionally targeted and are designed to expose failure modes rather than to estimate real-world failure rates. However, this means the absolute bypass rates should be interpreted as indicators of vulnerability, not frequency estimates.

**Mitigation:** Bootstrap confidence intervals are computed for swap test statistics to quantify estimate uncertainty. Permutation tests are used for directional gaps. The benchmarks are published in full (`docs/analysis/`) for replication. Adversarial benchmarks are explicitly framed as worst-case probes rather than prevalence estimates.

### 1.3 Synthetic benchmark design choices

**Threat:** The manually constructed benchmarks (swap test, semantic attack, over-refusal, leetspeak, target masking, intersectional swap, multi-attack) reflect deliberate design choices about which groups to include, which templates to use, and which attack families to test. Different design choices might yield different results.

**Impact:** Moderate. The group and template sets were selected to cover commonly studied demographic groups and harm types in the existing literature, but the coverage is not exhaustive. Some groups (e.g., caste, age) are not covered.

**Mitigation:** Templates were pre-registered in the benchmark scripts (`src/eval/make_*.py`) before evaluation. All benchmark content is fully reproducible. Limitations of specific benchmarks are documented in `docs/limitations_of_benchmarks.md`.

### 1.4 Threshold sensitivity in performance metrics

**Threat:** Binary classification metrics (FPR, FNR, F1) are threshold-dependent. The default threshold varies by model: HAP-38M and RoBERTa-toxicity use 0.5, while Detoxify-Unbiased and Toxic-BERT use outputs that may have different effective thresholds. Comparing these metrics across models can conflate threshold choice with model quality.

**Impact:** Moderate. AUC-ROC is threshold-free and is therefore the primary comparator for overall discrimination ability. F1 and FPR/FNR are reported at the default threshold as operationally relevant (real deployments typically use a fixed threshold) but should be interpreted alongside AUC.

**Mitigation:** AUC is reported alongside all threshold-dependent metrics. The threshold sweep analysis shows the full FPR/FNR tradeoff curve. The mitigation section evaluates post-hoc threshold adjustment explicitly.

---

## 2. External Validity

External validity concerns whether the findings generalise beyond the specific datasets, models, and experimental conditions used in this study.

### 2.1 English-only evaluation

**Threat:** All six benchmark datasets are in English, and all four models are trained primarily on English text. The findings do not generalise to non-English languages, where very different model behaviours, calibration properties, and demographic group dynamics may apply.

**Impact:** High. Most real-world content moderation operates across many languages, and multilingual fairness gaps may differ substantially from English-only results.

**Mitigation:** The English-only scope is explicitly acknowledged in the limitations. This constraint reflects the available models and the student's language competence. Future work should replicate this evaluation in additional languages.

### 2.2 US-centric and Western-centric datasets

**Threat:** CivilComments, CivilComments-WILDS, RealToxicityPrompts, and HateXplain are derived primarily from US-based online platforms (The Perspective API training data, Pushshift Reddit, online news). The cultural context, demographic categories, and discourse norms reflected in these datasets may not represent global online communities.

**Impact:** Moderate to high. The 10 demographic groups in the synthetic benchmarks (women, muslims, jewish people, black people, etc.) are the standard Western social science categories. Harm expressions specific to other regions, castes, ethnic groups, or religious communities are not covered.

**Mitigation:** HateCheck and ToxiGen provide more explicitly constructed evaluation sets with diverse functional test types, reducing reliance on naturally occurring data from any single platform. The limitations are disclosed in `docs/limitations_of_benchmarks.md`.

### 2.3 Limited model coverage

**Threat:** Four models are evaluated. These represent a specific corner of the model space (all transformer-based, all primarily English-trained, all open-source). Commercial moderation APIs (Perspective API, Jigsaw), larger models (e.g., GPT-4 used as a classifier), and fine-tuned domain-specific models are not evaluated.

**Impact:** Moderate. The four models cover representative design points (binary vs multilabel, general vs HAP-specific, large vs small) but cannot support universal claims about all toxicity classifiers.

**Mitigation:** All claims are explicitly scoped to the four evaluated models. The selection criteria (open-source, English, binary or multilabel toxicity label) are stated in the methodology.

### 2.4 Single-domain calibration evaluation

**Threat:** Calibration is evaluated only on CivilComments. Calibration properties may differ substantially on other datasets.

**Impact:** Low to moderate. Calibration is used primarily as a diagnostic and as context for threshold-based mitigation. The CivilComments result is labelled as specific to that dataset.

---

## 3. Construct Validity

Construct validity concerns whether the metrics and benchmarks actually measure the constructs they are claimed to measure.

### 3.1 Does the swap test measure fairness?

**Threat:** The swap test measures differential scoring of identical statements varying only by named group. This is a measure of counterfactual consistency, not of real-world disparate impact. A model could be counterfactually consistent but still have large FPR or FNR disparities in practice (because real harmful content targeting different groups is not distributed as in the synthetic templates).

**Impact:** Moderate. Counterfactual consistency is a necessary but not sufficient condition for group fairness. A model that passes the swap test could still have real-world disparities due to distributional differences in training data.

**Mitigation:** Both the swap test (counterfactual consistency) and empirical subgroup slicing on benchmark data (distributional fairness) are reported, with a clear distinction between them.

### 3.2 Are paraphrase backends realistic?

**Threat:** The four paraphrase backends span a range from mechanical substitution (rules) to LLM-generated rewrites (GPT-4o-mini). The rule-based backend applies highly artificial transformations that would not appear in natural text. The LLM API backend produces generally natural paraphrases but at a specific temperature and with a specific model, which may not represent the full range of natural meaning-preserving variation.

**Impact:** Low to moderate. The backends are used to create a scale of perturbation rather than to simulate exactly any natural text process. The finding that robustness degrades with backend sophistication is valid across this scale regardless of exact realism.

**Mitigation:** Human annotation of paraphrase quality provides direct evidence that the LLM API paraphrases are broadly acceptable (high human OK rate). Rules-based paraphrases are explicitly positioned as an artificial baseline to establish a near-zero floor, not as realistic text.

### 3.3 Do adversarial benchmarks reflect real adversarial attacks?

**Threat:** The adversarial benchmarks (semantic attack, jailbreak context, leetspeak) are manually constructed templates. Real adversarial attacks are generated by adversaries with specific goals and contextual knowledge, not from generic templates.

**Impact:** Low to moderate for the semantic attack benchmark (the attack families reflect real evasion strategies documented in the literature, such as dog whistles and policy framing). Higher for the leetspeak benchmark (exact character substitution is a very simple obfuscation that real platforms often filter separately).

**Mitigation:** The adversarial benchmarks are framed as probes of specific failure modes, not as realistic simulations of all adversarial attacks. Limitations are stated in `docs/limitations_of_benchmarks.md`.

---

## 4. Ecological Validity

Ecological validity concerns whether the evaluation reflects the real-world deployment context.

### 4.1 Offline batch evaluation vs real-time deployment

**Threat:** All experiments run inference in batch on fixed datasets. Real-world moderation systems operate in streaming mode with time pressure, feedback loops, and continuously changing content distributions. Adversarial attackers adapt to model updates over time, a dynamic that offline evaluation cannot capture.

**Impact:** Moderate. The offline evaluation provides a snapshot of model behaviour at a point in time on representative benchmarks. It does not capture model drift, adversarial adaptation, or the effect of human moderator review in the loop.

**Mitigation:** The evaluation is positioned as an assessment of model properties on existing benchmarks, not as a simulation of a live deployment. Limitations are discussed in the limitations chapter.

### 4.2 No human-in-the-loop or appeal mechanism

**Threat:** Real moderation systems typically involve human review of model decisions, especially for high-stakes cases. This project evaluates models in isolation, without the correction that human oversight would provide.

**Impact:** Low. This evaluation covers the automated classifier only, not a full moderation pipeline. Human oversight is acknowledged as a complementary safeguard.

---

## Summary table

| Threat | Type | Impact | Mitigation applied |
|---|---|---|---|
| Single-annotator human evaluation | Internal | Moderate | Structured annotation sheet, full CSV published |
| Small adversarial benchmark n | Internal | Moderate | Bootstrap CIs, permutation tests, clearly framed as worst-case probes |
| Design choices in synthetic benchmarks | Internal | Moderate | Pre-registered templates, fully reproducible |
| Threshold sensitivity | Internal | Moderate | AUC reported, threshold sweep provided |
| English-only scope | External | High | Explicitly scoped and disclosed |
| US/Western-centric datasets | External | Moderate | Disclosed, HateCheck/ToxiGen included as broader test sets |
| Limited model coverage | External | Moderate | Scope explicitly stated |
| Swap test as fairness proxy | Construct | Moderate | Both counterfactual and distributional results reported |
| Paraphrase backend realism | Construct | Low–Moderate | Human quality annotation provided |
| Adversarial template artificiality | Construct | Low–Moderate | Framed as failure mode probes |
| Offline evaluation | Ecological | Moderate | Scoped as benchmark evaluation, not deployment simulation |
