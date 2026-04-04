# Paper Notes – Equality of Opportunity in Supervised Learning

**Citation:** Hardt, M., Price, E., & Srebro, N. (2016). NeurIPS 2016, pp. 3315–3323.  
**Link:** https://proceedings.neurips.cc/paper/2016/hash/9d2682367c3935defcb1f9e247a97c0d-Abstract.html  
**Type:** Conference paper (theoretical + methodology)

---

## Core Idea
Introduces the equalised odds and equality of opportunity fairness criteria for binary classifiers. Equalised odds requires equal true positive rates (TPR) and false positive rates (FPR) across groups; equality of opportunity requires only equal TPR. Provides a post-processing algorithm to enforce these criteria by adjusting classifier thresholds per group.

---

## Key Methods
- Formal definitions of equalised odds and equality of opportunity as constraints on the joint distribution of predictions, labels, and protected attributes.
- Post-processing algorithm: given a trained classifier outputting scores, derive group-specific thresholds that satisfy the fairness constraint on a held-out calibration set while minimising accuracy loss.
- Proof that the post-processing solution is optimal under the stated constraints.

---

## Results / Findings
- The post-processing approach achieves equalised odds at minimal accuracy cost when applied to well-calibrated classifiers.
- The algorithm is applicable to any binary classifier without access to the model internals, making it a practical mitigation tool.
- Demonstrates a fundamental trade-off: reducing FPR disparity may increase FNR disparity, depending on base rate differences.

---

## Dissertation Relevance
- The equalised odds objective is the theoretical basis for the fairness threshold optimisation experiments in this project (exp series covering equalized_odds_comparison.csv).
- The per-group threshold tuning approach used in the mitigation analysis directly implements the post-processing algorithm described here.

---

## Useful Resources
- NeurIPS proceedings: https://proceedings.neurips.cc/paper/2016/hash/9d2682367c3935defcb1f9e247a97c0d-Abstract.html

---

## Notes
- This paper uses "equality of opportunity" to refer to equal TPR specifically; "equalised odds" requires both equal TPR and equal FPR. The distinction matters for interpreting the mitigation results: the constrained variant in this project targets FPR gap reduction with a performance floor.
