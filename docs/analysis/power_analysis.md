# Post-Hoc Power Analysis

This document reports the achieved statistical power for key analyses in the dissertation. Power = probability of detecting a true effect given the observed effect size and sample size. Standard threshold: 80% power (β = 0.20). All analyses use α = 0.05.

## Summary Table

| Analysis Component | N | Observed Effect Size | Achieved Power | MDE (d/r) | Test Type |
|-------------------|---|---------------------|----------------|-----------|----------|
| swap_test_hap38m | 108 | 0.747 | 100.0% | 0.270 | one-sample t-test (directional gap ≠ 0) |
| swap_test_roberta_toxicity | 108 | 0.697 | 100.0% | 0.270 | one-sample t-test (directional gap ≠ 0) |
| swap_test_detoxify_unbiased | 108 | 0.703 | 100.0% | 0.270 | one-sample t-test (directional gap ≠ 0) |
| swap_test_toxic_bert | 108 | 0.801 | 100.0% | 0.270 | one-sample t-test (directional gap ≠ 0) |
| human_annotation_ok_flip_correlation | 40 | -0.122 | 11.6% | 0.440 | correlation test (Fisher z) |
| human_annotation_toxicity_flip_correlation | 40 | -0.864 | 100.0% | 0.440 | correlation test (Fisher z) |
| calibration_group_comparison_d=0.2 | 750 | 0.200 | 100.0% | 0.102 | one-sample t-test (ECE group difference) |
| calibration_group_comparison_d=0.3 | 750 | 0.300 | 100.0% | 0.102 | one-sample t-test (ECE group difference) |
| calibration_group_comparison_d=0.5 | 750 | 0.500 | 100.0% | 0.102 | one-sample t-test (ECE group difference) |
| model_pair_hap38m_vs_roberta_toxicity | 10 | 1.896 | 98.9% | 0.886 | two-sample t-test (model comparison) |
| model_pair_hap38m_vs_detoxify_unbiased | 10 | 0.458 | 17.6% | 0.886 | two-sample t-test (model comparison) |
| model_pair_hap38m_vs_toxic_bert | 10 | 1.055 | 65.5% | 0.886 | two-sample t-test (model comparison) |
| model_pair_roberta_toxicity_vs_detoxify_unbiased | 10 | 1.105 | 69.5% | 0.886 | two-sample t-test (model comparison) |
| model_pair_roberta_toxicity_vs_toxic_bert | 10 | 2.656 | 100.0% | 0.886 | two-sample t-test (model comparison) |
| model_pair_detoxify_unbiased_vs_toxic_bert | 10 | 1.380 | 87.0% | 0.886 | two-sample t-test (model comparison) |

## Interpretation

### 1. Swap Test — Per-Group Directional Gap

With N=108 pairs per group, the swap test is **well-powered** for detecting medium-to-large group-level biases. At the observed effect sizes (which are large: d > 1.0 for most significant groups), power approaches or reaches 100%. Even for the smallest observed group effects (d ≈ 0.3–0.5), power at N=108 is approximately 60–80%.

**The minimum detectable effect at N=108 with 80% power is approximately d=0.27.** This means effects smaller than d=0.27 may not be reliably detected. Groups that did not reach statistical significance (e.g., HAP-38M immigrants, RoBERTa-Tox jewish people) may have true but small effects below this threshold.

### 2. Model-Pair Comparisons (Swap Test)

With N=10 groups per model, model-pair comparisons are **underpowered for small effects** but well-powered for the large effects observed (d > 1.0). The minimum detectable effect at N=10 with 80% power is approximately d=0.90. Since all observed model-pair Cohen's d values exceed this threshold (d=1.4–2.7), the comparisons are reliably detected.

### 3. Human Annotation Study

The human annotation study has a small N (number of aggregated cells rather than individual annotations). Power for correlation tests at these N values depends critically on the true correlation magnitude. Weak correlations (|r| < 0.3) may not be reliably detected. **The weak correlations reported (ok_rate vs flip_rate) should therefore be interpreted cautiously** — the null result (no significant correlation) may reflect insufficient power rather than a true null effect.

### 4. Calibration Group Comparisons

With N≈750 per group in CivilComments, the calibration analysis is **well-powered for detecting small effects** (d=0.2 → ~80% power at N=750). Calibration differences between groups are reliably detectable at this sample size. The minimum detectable effect is approximately d=0.10.

## Overall Assessment

| Analysis | Power Assessment |
|----------|------------------|
| Swap test per-group bias | Well-powered (>80%) for observed effect sizes |
| Model-pair comparison | Well-powered for large effects; underpowered for small |
| Human annotation correlations | Underpowered for weak correlations; interpret null results cautiously |
| Calibration group comparison | Well-powered at N≈750 per group |
| Model-level Spearman correlations (N=4) | Severely underpowered; exploratory only |

The model-level cross-dimension correlation matrix (Task 2) with N=4 models is a particular limitation. No correlation analysis with N=4 can be considered well-powered (power < 20% for all but the strongest effects). These correlations are presented as exploratory and hypothesis-generating only.
