# Cross-Dimension Correlation Findings

## Data Summary

Analysis based on 4 models: hap38m, roberta_toxicity, detoxify_unbiased, toxic_bert.
Spearman rank correlations (appropriate for small N). With N=4 models all p-values should be treated as exploratory only.

**Available metrics per model:**

- hap38m: f1_macro, auc, fpr, fnr, swap_inconsistency, swap_abs_gap, paraphrase_flip_rate, ece, brier_score, log_loss, semantic_bypass_rate, jailbreak_bypass_rate, overrefusal_rate
- roberta_toxicity: f1_macro, auc, fpr, fnr, swap_inconsistency, swap_abs_gap, paraphrase_flip_rate, ece, brier_score, log_loss, semantic_bypass_rate, jailbreak_bypass_rate, overrefusal_rate
- detoxify_unbiased: f1_macro, auc, fpr, fnr, swap_inconsistency, swap_abs_gap, ece, brier_score, log_loss, semantic_bypass_rate, jailbreak_bypass_rate, overrefusal_rate
- toxic_bert: f1_macro, auc, fpr, fnr, swap_inconsistency, swap_abs_gap, semantic_bypass_rate, jailbreak_bypass_rate, overrefusal_rate

## Correlation Matrix

Full matrix saved to `cross_dimension_correlation_matrix.csv`.

## Key Findings

### Calibration vs fairness (ECE × swap inconsistency)

ρ = -0.500, p=0.667 (N=3 models).

### Utility vs over-flagging (F1 × FPR)

ρ = -0.400, p=0.600 (N=4 models).

### Over-refusal vs swap inconsistency

ρ = -0.800, p=0.200 (N=4 models).

### Jailbreak vs semantic bypass

ρ = 0.400, p=0.600 (N=4 models).

## Methodological Note

N=4 is too small for reliable inference. Spearman ρ with N=4 has wide CIs and p-values are not interpretable. All results should be treated as exploratory. Group-level analyses (N=40) are more reliable.
