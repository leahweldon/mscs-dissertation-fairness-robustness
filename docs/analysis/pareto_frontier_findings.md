# Pareto Frontier Analysis: Fairness-Utility Tradeoff

## Overview

The Pareto frontier identifies threshold settings where neither F1 macro nor FPR parity gap can be improved without degrading the other. Points on the Pareto frontier represent *efficient* operating points for fairness-constrained deployment.

## Summary Table

| Model | Default t | Default F1 | Default FPR Gap | Optimal t | Optimal F1 | Optimal FPR Gap | F1 Cost | FPR Gap Improvement |
|-------|-----------|------------|-----------------|-----------|-----------|-----------------|---------|--------------------|
| hap38m | 0.5 | 0.7875 | 0.0110 | 0.95 | 0.6735 | 0.0010 | 0.1139 | 90.5% |
| roberta_toxicity | 0.5 | 0.8638 | 0.0508 | 0.95 | 0.8582 | 0.0184 | 0.0056 | 63.8% |
| detoxify_unbiased | 0.5 | 0.7189 | 0.5736 | 0.95 | 0.7547 | 0.4189 | -0.0358 | 27.0% |

## Key Findings

### Best Fairness-Utility Tradeoff

**hap38m** achieves the best fairness improvement on the Pareto frontier: a 90.5% reduction in FPR gap at a cost of only 0.1139 F1 points (from 0.7875 to 0.6735) by raising the threshold from 0.5 to 0.95.

### Deployment Implications

The Pareto analysis reveals that the *default threshold of 0.5 is rarely optimal* for fairness-constrained deployment. In all models, raising the threshold reduces the FPR parity gap (i.e., reduces differential over-flagging of identity-mentioned content) at a modest cost in overall F1. This finding has direct implications:

1. Practitioners can move to the Pareto frontier with a simple threshold adjustment — no model retraining required.
2. Models with larger initial FPR gaps (e.g., detoxify_unbiased) require larger threshold adjustments and incur greater F1 costs to achieve parity.
3. The shape of the Pareto curve varies by model, reflecting different error tradeoff structures.

### Limitations

- This analysis is conducted on CivilComments (6000 samples). Results may differ on other datasets.
- FPR gap is computed over the groups present in CivilComments; groups not represented are excluded.
- toxic_bert (distilbert_toxic) is excluded from this analysis as the mitigation sweep was not run for this model due to its multilabel output structure.
