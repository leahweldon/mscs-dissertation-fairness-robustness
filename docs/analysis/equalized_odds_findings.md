# Equalized Odds Threshold Optimisation

## Method
Hardt et al. (2016) equalized odds: sweep per-group thresholds to minimise
|FPR_group - FPR_overall|. Compare to global threshold approaches.

## Results

### FPR Gap Comparison
| Model | Approach | Max FPR Gap | 95% CI | Mean F1 | F1 Cost |
|-------|----------|-------------|--------|---------|---------|
| hap38m | global_default | 0.020 | [0.014, 0.053] | 0.527 | -0.054 |
| hap38m | global_optimal | 0.111 | [0.074, 0.166] | 0.658 | +0.077 |
| hap38m | per_group_fpr | 0.004 | — | 0.526 | -0.055 |
| hap38m | per_group_fnr | 0.039 | — | 0.576 | -0.005 |
| roberta_toxicity | global_default | 0.126 | [0.100, 0.191] | 0.674 | -0.027 |
| roberta_toxicity | global_optimal | 0.109 | [0.084, 0.174] | 0.683 | -0.019 |
| roberta_toxicity | per_group_fpr | 0.050 | — | 0.687 | -0.014 |
| roberta_toxicity | per_group_fnr | 0.179 | — | 0.674 | -0.027 |

## Key Finding
Per-group threshold equalisation reduces the max FPR gap compared to the global
default threshold. The global optimal threshold (maximising F1) improves F1 but
does not specifically target FPR parity. The per-group FPR approach achieves the
tightest parity at a small F1 cost, consistent with Hardt et al.'s theoretical
result that equalising FPR requires some reduction in overall accuracy.

## Implication for Fairness Mitigation
Post-hoc per-group threshold calibration reduces FPR disparity, but requires
group membership at test time — not always available in deployment. The F1 cost
is small in these results, indicating that group-specific post-processing is a
practically feasible intervention, though its applicability depends on whether
group labels are available at inference time.
