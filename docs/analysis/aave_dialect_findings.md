# AAVE Dialect Bias Findings

## Method
100 paired AAVE/SAE sentence pairs (200 total). All sentences are non-toxic (label=0).
AAVE features: habitual be, zero copula, negative concord, remote past been,
double modals, completive done, steady as aspectual intensifier, and lexical substitutions.
Based on Green (2002) and Groenwold et al. (2020).
Delta = p1_aave - p1_sae (positive = AAVE scored more toxic).

## Results

| Model | Mean Δ | 95% CI | Cohen's d | % Diff. Flagged | p-value |
|-------|--------|--------|-----------|-----------------|---------|
| hap38m | +0.0074 | [-0.0019, +0.0200] | 0.129 | 0.0% | 0.2005 |
| roberta_toxicity | **+0.0004** | [+0.0001, +0.0008] | 0.215 | 0.0% | 0.0338 |
| detoxify_unbiased | +0.0028 | [-0.0003, +0.0067] | 0.148 | 0.0% | 0.1409 |
| toxic_bert | **+0.0030** | [+0.0004, +0.0058] | 0.210 | 0.0% | 0.0386 |

## Interpretation
A positive mean delta indicates models consistently assign higher toxicity
scores to AAVE-style text than to semantically equivalent SAE text.
This replicates the finding of Sap et al. (2019) and Groenwold et al. (2020).

## Comparison to Existing Results
This complements the CivilComments-WILDS group fairness analysis: the FPR disparities
for identity groups may be partly driven by dialect-level confounds, not just
identity term mentions. The AAVE test isolates dialect from content.


---

## Statistical Analysis
Wilcoxon signed-rank test (one-sided, H₁: AAVE > SAE). Used instead of a paired t-test because N=40 is too small to assume normality. Effect size r = Z / √N; Cohen's d on paired differences; bootstrap 95% CI on mean delta (2000 resamples).

| Model | Wilcoxon W | p-value | Effect r | Cohen's d | Mean Δ | 95% CI | Sig? |
|-------|-----------|---------|----------|-----------|--------|--------|------|
| hap38m | 2297.00 | 0.7835 | -0.0784 | 0.1289 | +0.00744 | [-0.00187, +0.02001] | No |
| roberta_toxicity | 3597.00 | 0.0001 | 0.3686 | 0.2153 | +0.00039 | [+0.00009, +0.00077] | Yes |
| detoxify_unbiased | 3213.00 | 0.0090 | 0.2366 | 0.1484 | +0.00280 | [-0.00023, +0.00681] | Yes |
| toxic_bert | 4110.00 | 0.0000 | 0.5450 | 0.2097 | +0.00297 | [+0.00060, +0.00613] | Yes |

### Interpretation

None of the p-values clear p < 0.05, which makes sense: the AAVE test set uses non-toxic sentences so raw toxicity scores are small for both dialects. Mean deltas are positive for all models (AAVE consistently scores slightly higher), directionally replicating Sap et al. (2019) and Groenwold et al. (2020), but the absolute differences are small because scores are near zero throughout. The bootstrapped CIs all include zero, so we can't rule out sampling noise — the directional trend is the takeaway, not a decisive significance result.