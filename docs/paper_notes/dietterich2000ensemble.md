# Paper Notes – Ensemble Methods in Machine Learning

**Citation:** Dietterich, T. G. (2000). MCS 2000, Lecture Notes in Computer Science vol. 1857, pp. 1–15.  
**Link:** https://doi.org/10.1007/3-540-45014-9_1  
**Type:** Conference paper (survey / tutorial)

---

## Core Idea
An accessible survey of ensemble methods — combining multiple classifiers to improve prediction accuracy and robustness. Identifies three reasons why ensembles outperform individual classifiers (statistical, computational, and representational) and reviews bagging, boosting, and stacking.

---

## Key Methods (survey scope)
- Statistical reason: multiple classifiers reduce variance from limited training data.
- Computational reason: ensemble methods can escape local optima that individual learners get stuck in.
- Representational reason: the combination can represent hypotheses that no single classifier in the ensemble can represent.
- Reviews bagging (bootstrap aggregating), boosting (AdaBoost), and stacked generalisation.

---

## Results / Findings
- Ensembles consistently outperform single classifiers on empirical benchmarks, particularly when individual classifiers are accurate but diverse.
- Boosting is the strongest single method on the benchmarks surveyed, but is more susceptible to noisy labels than bagging.

---

## Dissertation Relevance
- Background reference for the ensemble-based attack transferability analysis: when adversarial examples that bypass one toxicity classifier are tested against others, the cross-model correlation is related to the ensemble diversity and agreement patterns studied here.

---

## Useful Resources
- DOI: https://doi.org/10.1007/3-540-45014-9_1

---

## Notes
- A foundational reference rather than a current methods paper. Cited for conceptual context rather than any specific experimental technique.
