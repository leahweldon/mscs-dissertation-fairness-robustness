# Paper Notes – Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing

**Citation:** Benjamini, Y., & Hochberg, Y. (1995). *Journal of the Royal Statistical Society: Series B (Methodological)*, 57(1), 289–300.  
**Link:** https://doi.org/10.1111/j.2517-6161.1995.tb02031.x  
**Type:** Journal article (statistical methodology)

---

## Core Idea
Introduces the Benjamini-Hochberg (BH) procedure for controlling the False Discovery Rate (FDR) — the expected proportion of false positives among all rejected hypotheses. Proposes FDR as a more appropriate multiple testing criterion than the family-wise error rate (FWER, controlled by Bonferroni) in large-scale hypothesis testing, where FWER is overly conservative.

---

## Key Methods
- **FDR definition:** E[V/R], where V is the number of false rejections and R is the total number of rejections (V/R = 0 when R = 0).
- **BH procedure:** sort p-values p_(1) ≤ ... ≤ p_(m); find the largest k such that p_(k) ≤ (k/m) × α; reject all hypotheses 1, ..., k.
- Proof that BH controls FDR at level α × (m₀/m) under independence, where m₀ is the number of true null hypotheses.

---

## Results / Findings
- BH controls FDR at the nominal level under independence and under certain positive dependence conditions (PRDS).
- BH achieves substantially higher power than Bonferroni correction when many hypotheses are true alternatives.
- Simulation studies confirm FDR control and power gains across realistic multiple testing scenarios.

---

## Dissertation Relevance
- The BH procedure is applied to the permutation p-values from the swap test to correct for multiple comparisons across group pairs and models. Controlling FDR rather than FWER is appropriate here because a moderate number of false positives is acceptable, and FWER correction would be excessively conservative given the number of tests.

---

## Useful Resources
- DOI: https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

---

## Notes
- The BH procedure assumes independence or positive dependence between test statistics. Where dependence structure is unknown, the Benjamini-Yekutieli (2001) extension controls FDR under arbitrary dependence at a slightly higher cost in power.
