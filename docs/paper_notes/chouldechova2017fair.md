# Paper Notes – Fair Prediction with Disparate Impact: A Study of Bias in Recidivism Prediction Instruments

**Citation:** Chouldechova, A. (2017). *Big Data*, 5(2), 153–163.  
**Link:** https://doi.org/10.1089/big.2016.0047  
**Type:** Journal article (theoretical + empirical)

---

## Core Idea
Proves a fundamental impossibility result: when base rates differ across groups, calibration and equalised false positive and false negative rates cannot simultaneously hold. Demonstrates the result using recidivism prediction (COMPAS), but it applies to any binary classifier with unequal base rates.

---

## Key Methods
- Algebraic derivation showing that calibration, equal FPR, and equal FNR are jointly achievable only when base rates are equal across groups.
- Empirical analysis of the COMPAS recidivism prediction tool; shows that criticisms of racial bias (unequal FPR) and the tool's defence (calibration) are both simultaneously true.

---

## Results / Findings
- The impossibility result is exact: no binary classifier can achieve all three properties (calibration, equal FPR, equal FNR) when base rates differ.
- In the COMPAS case, the Black recidivism base rate is higher, which mathematically forces the choice between equal FPR and calibration.

---

## Dissertation Relevance
- Critical for the discussion of fairness metric trade-offs in the mitigation analysis. When FPR gap is reduced via threshold adjustment, FNR gap may increase; this is not a modelling failure but a consequence of the impossibility result.
- Motivates reporting both FPR and FNR metrics rather than treating FPR parity as a complete fairness criterion.

---

## Useful Resources
- DOI: https://doi.org/10.1089/big.2016.0047

---

## Notes
- The impossibility result applies in the toxicity classification setting because base rates (natural prevalence of toxic content) differ across identity groups in all evaluation datasets used here.
- Pairs with Hardt et al. (2016): Hardt provides the post-processing method, Chouldechova explains why no method can fully satisfy all criteria simultaneously.
