# Subgroup Calibration vs Fairness Correlation

This analysis addresses whether per-group ECE is consistently correlated with per-group FPR and FNR, and whether poor calibration on a group predicts worse fairness outcomes for that group.

**Data:** Per-group ECE from `calibration_worst_groups_summary.csv`; per-group FPR/FNR from CivilComments-WILDS slice analysis.

## Correlation Results

| Model | Metric | N groups | Spearman ρ | p-value | 95% CI | Significant |
|-------|--------|----------|------------|---------|--------|-------------|
| Detoxify | ECE vs FPR | 7 | -0.250 | 0.589 | [-1.000, 0.647] | No |
| Detoxify | ECE vs FNR | 7 | -0.612 | 0.144 | [nan, nan] | No |
| HAP-38M | ECE vs FPR | 7 | 0.107 | 0.819 | [-0.647, 1.000] | No |
| HAP-38M | ECE vs FNR | 7 | -0.143 | 0.760 | [-1.000, 0.647] | No |
| RoBERTa | ECE vs FPR | 7 | 0.393 | 0.383 | [-0.556, 0.887] | No |
| RoBERTa | ECE vs FNR | 7 | -0.714 | 0.071 | [-1.000, 0.068] | No |

## Rank Consistency (Kendall's W)

Kendall's W across all models for per-group ECE rankings: **W = 0.788** (p = 0.0153, significant).

W ranges from 0 (no agreement) to 1 (perfect agreement). A W > 0.7 indicates strong agreement across models on which groups are consistently worst-calibrated.

See `subgroup_ece_heatmap.png` for the visual representation of per-group ECE across models.


## Interpretation

A positive Spearman rho for ECE vs FPR means groups with higher calibration error also tend to have higher false positive rates. This would suggest that miscalibration is a mechanism through which fairness disparities arise: the model is both overconfident and over-flagging on the same groups.

A positive rho for ECE vs FNR would suggest that poorly calibrated groups are also more likely to have their genuinely toxic content missed.

Where correlations are not significant, calibration error and fairness disparities appear to be independent failure modes. In that case, fixing calibration alone would not be expected to improve fairness.

The Kendall's W result answers the 'consistently different' question: if W is high and significant, the same groups are consistently worst-calibrated across all four models, which would suggest a data-level explanation rather than a model-specific one.

Note: group counts per model are small (6--10 groups), which limits statistical power. These results should be interpreted as directional evidence rather than definitive claims.
