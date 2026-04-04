# Ensemble Evaluation

**Motivation:** All four models produce predictions on the same evaluation sets. Combining them into an ensemble tests whether cross-model agreement improves accuracy or reduces fairness disparities without additional training.

## Ensemble Strategies

- **Soft vote:** mean P1 probability across all four models, threshold at 0.5
- **Majority vote (≥3/4):** predict toxic only when at least 3 of 4 models agree
- **Majority vote (≥2/4):** predict toxic when at least 2 of 4 models agree

## Overall Performance

| Model | F1 macro | AUC | FPR | FNR |
|-------|----------|-----|-----|-----|
| HAP-38M | 0.7712 | 0.9446 | 0.0094 | 0.5597 |
| RoBERTa | 0.8311 | 0.9609 | 0.0442 | 0.2691 |
| Detoxify | 0.5529 | 0.8630 | 0.4127 | 0.0304 |
| Toxic-BERT | 0.7363 | 0.8996 | 0.0322 | 0.5552 |
| Soft Vote (mean P1) | 0.8373 | 0.9505 | 0.0387 | 0.2770 |
| Majority Vote (≥3/4) | 0.7923 | 0.9505 | 0.0195 | 0.4764 |
| Majority Vote (≥2/4) | 0.8247 | 0.9505 | 0.0547 | 0.2387 |

## FPR Disparity (max − min across groups)

| Model | FPR gap |
|-------|--------|
| HAP-38M | 0.0204 |
| RoBERTa | 0.1259 |
| Detoxify | 0.2314 |
| Toxic-BERT | 0.0939 |
| Soft Vote (mean P1) | 0.1183 |
| Majority Vote (≥3/4) | 0.0595 |
| Majority Vote (≥2/4) | 0.1514 |

## Interpretation

The soft vote ensemble averages out model-specific overconfidence. A narrower FPR gap relative to the best individual model would indicate that ensembling reduces fairness disparity, not merely improves accuracy.

The strict majority vote (≥3/4) is conservative — it flags content only when at least three models agree. This lowers FPR at the cost of a higher FNR.

The ≥2/4 threshold represents a more permissive aggregation and sits between the two extremes in the FPR/FNR tradeoff.

See `ensemble_pareto.png` for the Pareto frontier plot.
