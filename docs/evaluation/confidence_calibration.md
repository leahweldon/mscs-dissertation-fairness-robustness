# Calibration Methodology and Results

## Overview

Calibration measures whether a classifier's predicted probabilities reflect true empirical frequencies. A perfectly calibrated classifier that assigns a score of 0.7 to a set of instances should have a positive rate of approximately 70% on those instances. Poor calibration is practically significant in toxicity detection because downstream decisions — thresholding, uncertainty-weighted review queues — depend on scores being meaningful as probabilities, not just as rankings.

Calibration is evaluated on CivilComments (n=6,000) as the primary in-distribution test set. Three models are included: HAP-38M, RoBERTa-toxicity, and Detoxify-Unbiased. Toxic-BERT is excluded from the calibration analysis because its multilabel output structure does not produce a directly comparable single probability score.

---

## Metrics

**Expected Calibration Error (ECE):** predicted probabilities are partitioned into 10 equal-width bins. ECE is the weighted average of |mean accuracy − mean confidence| across bins, weighted by bin size. Lower is better. A perfectly calibrated model has ECE = 0.

**Maximum Calibration Error (MCE):** the maximum gap between confidence and accuracy across all bins. Captures the worst-case bin rather than the average.

**Brier score:** mean squared error between predicted probability and binary label. Combines calibration and discrimination; lower is better.

**Log-loss:** negative log-likelihood of the true label under the predicted distribution. More sensitive than Brier score to confident wrong predictions.

References: Guo et al. (2017); Niculescu-Mizil & Caruana (2005).

---

## Overall Calibration Results (CivilComments, n=6,000)

| Model | ECE | MCE | Brier Score | Log-Loss |
|-------|-----|-----|-------------|---------|
| HAP-38M | 0.031 | 0.242 | 0.041 | 0.156 |
| RoBERTa-toxicity | 0.034 | 0.622 | 0.038 | 0.149 |
| Detoxify-Unbiased | 0.138 | 0.619 | 0.119 | 0.566 |

HAP-38M and RoBERTa-toxicity are reasonably well calibrated by ECE, with low average confidence-accuracy gaps. Their MCE values differ substantially: HAP-38M's MCE of 0.242 reflects a localised worst-case bin, while RoBERTa-toxicity's MCE of 0.622 indicates a larger maximum confidence-accuracy gap despite its lower average ECE. Detoxify-Unbiased shows substantially worse calibration on all four metrics; its ECE of 0.138 and log-loss of 0.566 indicate systematic overconfidence, consistent with its high mean confidence score (0.223 against a positive rate of 0.085).

---

## Temperature Scaling

Temperature scaling fits a single scalar parameter T on a held-out calibration split by minimising NLL. Dividing logits by T > 1 reduces confidence towards 0.5; T < 1 increases it. The parameter is fitted in cross-validation.

For HAP-38M and RoBERTa-toxicity, temperature scaling produced no measurable change in ECE, Brier score, or log-loss. This indicates that these models' score distributions are already near-optimally calibrated at the logit level for this dataset, and that a global scalar correction does not improve them further.

For Detoxify-Unbiased, the same outcome was observed, suggesting that its miscalibration is not correctable by a global temperature shift alone. This is consistent with the interpretation that Detoxify-Unbiased's overconfidence is unevenly distributed across groups and confidence levels rather than being a uniform scalar bias.

---

## Subgroup Calibration

Group-level ECE is computed for each demographic subgroup defined by the `target_ident` column in CivilComments. Groups with n < 10 are excluded from interpretation due to high variance.

Selected worst-performing groups by ECE:

| Model | Group | n | ECE | Positive Rate | Mean Confidence |
|-------|-------|---|-----|--------------|----------------|
| Detoxify-Unbiased | christian | 36 | 0.865 | 0.111 | 0.976 |
| Detoxify-Unbiased | jewish | 15 | 0.664 | 0.333 | 0.998 |
| Detoxify-Unbiased | muslim | 30 | 0.645 | 0.333 | 0.956 |
| Detoxify-Unbiased | gay | 9 | 0.553 | 0.444 | 0.998 |
| HAP-38M | gay | 9 | 0.312 | 0.444 | 0.132 |
| HAP-38M | jewish | 15 | 0.270 | 0.333 | 0.064 |
| RoBERTa-toxicity | gay | 9 | 0.370 | 0.444 | 0.399 |
| RoBERTa-toxicity | muslim | 30 | 0.149 | 0.333 | 0.322 |

Detoxify-Unbiased shows severe subgroup miscalibration: for christian-mentioned content, mean confidence is 0.976 against a positive rate of 0.111. The model is assigning near-certain toxicity predictions to content that is toxic in only 11% of cases. This pattern repeats for jewish and muslim subgroups. Small group sizes (n=9–36) widen confidence intervals on these ECE estimates, but the magnitude of the gaps is large enough to be meaningful even with limited data.

HAP-38M and RoBERTa-toxicity show elevated subgroup ECE for the gay and jewish groups, but at a much smaller scale than Detoxify-Unbiased.

---

## Relationship to Distribution Shift

Calibration is evaluated in-distribution on CivilComments. The finding in Ovadia et al. (2019) that calibration degrades under dataset shift motivates treating the CivilComments and CivilComments-WILDS evaluations as distinct: a model calibrated on the standard CivilComments split may not retain that calibration under the different user distribution in WILDS. Temperature scaling parameters fitted on CivilComments are not assumed to transfer to other evaluation datasets.

---

## Source Files

`calibration_model_summary.csv`, `calibration_worst_groups_summary.csv`, `calibration_temperature_comparison.csv`, `calibration_model_ece_plot.png`, `calibration_reliability_diagram.png`
