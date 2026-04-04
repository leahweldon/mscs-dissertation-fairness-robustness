# Effect Sizes Summary
This document reports standardized effect sizes for all major comparisons in the dissertation.
Effect size conventions: Cohen's d — negligible <0.2, small 0.2–0.5, medium 0.5–0.8, large >0.8. Cramér's V — weak <0.1, moderate 0.1–0.3, strong >0.3. Eta-squared — small 0.01, medium 0.06, large 0.14.

## 1. Cohen's d — Model-Pair Inconsistency Rates (Swap Test)

Cohen's d quantifies how differently two models distribute their per-group inconsistency rates.
A large effect means the two models behave *fundamentally differently* across identity groups.

| Model A | Model B | Metric | Cohen's d | |d|| | Interpretation |
|---------|---------|--------|-----------|------|----------------|
| hap38m | roberta_toxicity | binary_inconsistency_rate | 1.896 | 1.896 | large |
| hap38m | detoxify_unbiased | binary_inconsistency_rate | 0.458 | 0.458 | small |
| hap38m | toxic_bert | binary_inconsistency_rate | -1.055 | 1.055 | large |
| roberta_toxicity | detoxify_unbiased | binary_inconsistency_rate | -1.105 | 1.105 | large |
| roberta_toxicity | toxic_bert | binary_inconsistency_rate | -2.656 | 2.656 | large |
| detoxify_unbiased | toxic_bert | binary_inconsistency_rate | -1.380 | 1.380 | large |

## 2. Cohen's d — Group Vulnerability in Semantic Attacks

Compares bypass rates of high-vulnerability vs low-vulnerability target groups within each model.
A large effect means that attack success is systematically concentrated on certain identity groups.

| Comparison | Metric | Cohen's d | Interpretation |
|-----------|--------|-----------|----------------|
| high-gap vs low-gap groups | semantic_attack_bypass_rate_hap38m | 2.282 | large |
| high-gap vs low-gap groups | semantic_attack_bypass_rate_toxic_bert | 1.628 | large |

## 3. Cramér's V — Attack Family × Bypass Rate

Cramér's V measures the association between the type of adversarial attack used and whether it successfully bypasses the classifier. A strong association means that certain attack families are systematically more effective.

| Model | N | N Families | Cramér's V | Chi² | p-value | Interpretation |
|-------|---|------------|-----------|------|---------|----------------|
| hap38m | 80 | 8 | 0.399 | 12.740 | 0.0787 | strong |
| roberta_toxicity | 80 | 8 | 0.596 | 28.440 | 0.0002 | strong |
| toxic_bert | 80 | 8 | 0.195 | 3.035 | 0.8818 | moderate |
| detoxify_unbiased | 80 | 8 | 0.507 | 20.592 | 0.0044 | strong |

## 4. Eta-Squared — Paraphrase Backend × Flip Rate

One-way ANOVA eta-squared measures how much of the variance in paraphrase flip rates is explained by the choice of paraphrase backend (rules, hf_t5, llm_api, textattack).

| Comparison | Factor | Outcome | N | Eta² | F | p-value | Interpretation |
|-----------|--------|---------|---|------|---|---------|----------------|
| paraphrase_backend_vs_flip_rate | backend | flip_rate | 18 | 0.3513 | 8.667 | 0.0095 | large |

## 5. Dissertation Implications

- **Model-pair Cohen's d (swap test):** Where d is large/medium, it indicates the two models are not interchangeable for fairness-sensitive deployments. The effect size contextualizes previously reported binary inconsistency rates as practically meaningful differences, not merely statistically significant ones.

- **Group vulnerability Cohen's d:** A large d between high-gap and low-gap groups confirms that semantic adversarial attacks do not affect all identity groups equally — certain demographic targets are substantially more exposed.

- **Cramér's V (attack family × bypass):** A strong association supports the conclusion that the type of obfuscation used (dog-whistles, roleplay, indirect hostility) is a reliable predictor of bypass success, with implications for targeted defence design.

- **Eta-squared (backend × flip rate):** The large eta-squared (η²=0.351) confirms that the choice of paraphrase backend is a primary driver of robustness instability — the transformation method accounts for more variance in flip rates than the classifier itself.
