# Paper Notes – Predicting Good Probabilities with Supervised Learning

**Citation:** Niculescu-Mizil, A., & Caruana, R. (2005). ICML 2005, pp. 625–632.  
**Link:** https://doi.org/10.1145/1102351.1102430  
**Type:** Conference paper (methodology)

---

## Core Idea
Systematic empirical study of calibration across ten supervised learning algorithms. Shows that support vector machines and boosted decision trees are the most poorly calibrated classifiers out of the box, and that Platt scaling and isotonic regression are effective post-hoc calibration methods.

---

## Key Methods
- Evaluates 10 classifiers (naive Bayes, SVMs, boosted trees, neural nets, logistic regression, etc.) on 21 binary classification tasks from the UCI repository.
- Calibration measured using reliability diagrams; no ECE metric (predates Guo et al. 2017).
- Post-hoc calibration methods compared: Platt scaling (logistic regression on raw scores) and isotonic regression (non-parametric monotone fitting).

---

## Results / Findings
- Naive Bayes is severely miscalibrated (overestimates probabilities near 0 and 1); SVMs and boosted trees are overconfident.
- Platt scaling works well for SVMs and Neural Nets; isotonic regression performs better for classifiers with non-sigmoid score distributions.
- Logistic regression is already well-calibrated and benefits less from post-hoc correction.

---

## Dissertation Relevance
- Foundational reference for the post-hoc calibration analysis. Establishes that miscalibration in classifiers is a known and measurable problem, and that temperature scaling (a parameterisation of Platt scaling) is a well-validated correction.

---

## Useful Resources
- DOI: https://doi.org/10.1145/1102351.1102430

---

## Notes
- Predates the deep learning calibration literature; the findings on Platt scaling and isotonic regression remain the standard point of comparison for modern post-hoc methods including temperature scaling.
