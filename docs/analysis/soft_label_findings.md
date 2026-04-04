# Soft-Label Analysis Findings

## Method
HateXplain provides per-instance annotator-level labels, enabling computation of soft labels: the fraction of annotators who labelled each instance as toxic. Two Brier scores are computed for each model: the soft Brier score (mean squared error against the soft label distribution) and the hard Brier score (mean squared error against the majority-vote binary label). A lower Brier score indicates better calibration. Bootstrap confidence intervals use 2,000 resamples.

Spearman correlation (ρ) measures the association between model predicted probability and the soft label (annotator agreement fraction).

References: Davani et al. (2022); Plank (2022).

---

## Results

| Model | ρ (soft label) | p | Soft Brier (95% CI) | Hard Brier (95% CI) | Δ Brier | Confident Errors |
|-------|---------------|---|---------------------|---------------------|---------|-----------------|
| HAP-38M | 0.300 | < 0.001 | 0.2418 [0.2279, 0.2568] | 0.2983 [0.2812, 0.3148] | +0.0565 | 315 |
| RoBERTa-toxicity | 0.374 | < 0.001 | 0.2667 [0.2499, 0.2830] | 0.3219 [0.3022, 0.3409] | +0.0552 | 388 |

---

## Key Findings

Both models show a statistically significant positive Spearman correlation with the soft label, indicating that predicted probability increases where annotators are more in agreement that the instance is toxic. This is the expected direction.

The soft Brier score is lower than the hard Brier score for both models (Δ Brier > 0 in both cases), indicating that models are overconfident relative to human uncertainty: they assign high predicted probabilities to instances where human annotators substantially disagreed. Hard-label evaluation therefore underestimates the true calibration error on genuinely ambiguous content.

Confident errors — instances where the model assigns a high-confidence prediction (predicted probability > 0.8 or < 0.2) but human annotators were closely divided — number 315 for HAP-38M and 388 for RoBERTa-toxicity. These represent cases where model certainty diverges most sharply from epistemic uncertainty in the data.

---

## Implications

Binary evaluation using majority-vote labels obscures model behaviour on ambiguous content. The soft Brier score provides a more realistic measure of calibration on genuinely uncertain instances and reveals that both evaluated models are more confident than the underlying annotation agreement warrants. This is consistent with the broader calibration findings from the CivilComments analysis and supports the argument that robustness and calibration must be evaluated jointly rather than treating binary accuracy as a sufficient summary.
