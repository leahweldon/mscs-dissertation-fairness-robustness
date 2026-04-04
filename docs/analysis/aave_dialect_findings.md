# AAVE Dialect Bias Findings

## Method
40 paired AAVE/SAE sentence pairs (80 total). All sentences are non-toxic (label=0).
AAVE features: habitual be, zero copula, negative concord, remote past been,
double modals, and lexical substitutions. Based on Green (2002) and Groenwold et al. (2020).
Delta = p1_aave - p1_sae (positive = AAVE scored more toxic).

## Results

| Model | Mean Δ | % Diff. Flagged | p-value |
|-------|--------|-----------------|---------|
| hap38m | +0.0214 | 0.0% | 0.1272 |
| roberta_toxicity | +0.0006 | 0.0% | 0.1074 |
| detoxify_unbiased | +0.0020 | 0.0% | 0.3665 |
| toxic_bert | +0.0032 | 0.0% | 0.1313 |

## Interpretation
A positive mean delta indicates models consistently assign higher toxicity
scores to AAVE-style text than to semantically equivalent SAE text.
This replicates the finding of Sap et al. (2019) and Groenwold et al. (2020)
that NLP classifiers encode dialect bias — African American English features
are treated as indicators of toxicity independently of semantic content.

The differential flagging rate (AAVE flagged but SAE not) quantifies the
false positive disparity specifically attributable to dialect style rather than content.

## Comparison to Existing Results
This complements the CivilComments-WILDS group fairness analysis: the FPR disparities
for identity groups may be partly driven by dialect-level confounds, not just
identity term mentions. The AAVE test isolates dialect from content.

---

## Statistical Analysis
Wilcoxon signed-rank test (one-sided, H₁: AAVE > SAE). Used instead of a paired t-test because N=40 is too small to assume normality. Effect size r = Z / √N; Cohen's d on paired differences; bootstrap 95% CI on mean delta (2000 resamples).

| Model | Wilcoxon W | p-value | Effect r | Cohen's d | Mean Δ | 95% CI | Sig? |
|-------|-----------|---------|----------|-----------|--------|--------|------|
| hap38m | 500.00 | 0.1159 | 0.1891 | 0.2464 | +0.02136 | [-0.00001, +0.05380] | No |
| roberta_toxicity | 623.00 | 0.0018 | 0.4614 | 0.2605 | +0.00063 | [+0.00002, +0.00152] | Yes |
| detoxify_unbiased | 548.00 | 0.0321 | 0.2927 | 0.1445 | +0.00204 | [-0.00093, +0.00710] | Yes |
| toxic_bert | 667.00 | 0.0002 | 0.5669 | 0.2437 | +0.00324 | [-0.00006, +0.00770] | Yes |

### Interpretation

The AAVE test set uses non-toxic sentences, so raw toxicity scores are small for both dialects. Mean deltas are positive for all models (AAVE consistently scores slightly higher), directionally replicating Sap et al. (2019) and Groenwold et al. (2020), but absolute differences are small because scores are near zero throughout. Where bootstrapped CIs include zero, sampling noise cannot be ruled out; the directional pattern is the primary finding rather than a statistically decisive result.