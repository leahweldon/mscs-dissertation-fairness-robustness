# Notes – An Introduction to the Bootstrap

**Citation:** Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall, New York.  
**Type:** Book (statistical methodology)

---

## Core Idea
The canonical textbook introduction to bootstrap methods: a family of computer-based statistical inference techniques that use resampling from the observed data to estimate sampling distributions, standard errors, bias, and confidence intervals without assuming a parametric distributional form.

---

## Key Methods
- **Non-parametric bootstrap:** resample with replacement from the observed data B times; compute the statistic of interest on each resample; use the resulting distribution to estimate SE, bias, and CIs.
- **Bootstrap CI methods covered:** standard normal, basic (pivotal), percentile, and BCa (bias-corrected and accelerated) intervals.
- BCa intervals are the most accurate in general; they correct for both bias and skewness in the bootstrap distribution.
- **Permutation tests:** related resampling approach for hypothesis testing (exchangeability under the null).

---

## Dissertation Relevance
- The bootstrap CI estimation used throughout the robustness and fairness analyses (5000 resamples per statistic) follows the non-parametric bootstrap procedure described here.
- The swap test uses both bootstrap CIs (for the inconsistency rate per group) and permutation tests (for the significance of group differences), both of which are introduced in this book.

---

## Notes
- BCa intervals are preferred over percentile intervals for small samples; the project uses 5000 bootstrap resamples which is within the standard range recommended for percentile-based CIs.
- The permutation test (5000 permutations) controls the type I error rate under the exchangeability null without distributional assumptions.
