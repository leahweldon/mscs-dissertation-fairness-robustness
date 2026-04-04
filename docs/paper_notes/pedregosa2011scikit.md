# Paper Notes – Scikit-learn: Machine Learning in Python

**Citation:** Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). *Journal of Machine Learning Research*, 12, 2825–2830.  
**Link:** https://jmlr.org/papers/v12/pedregosa11a.html  
**Type:** Journal article (software / library)

---

## Core Idea
Introduces scikit-learn, a Python library providing a consistent API for supervised and unsupervised machine learning, preprocessing, model selection, and evaluation. Designed for practical use with NumPy and SciPy integration.

---

## Key Methods / Capabilities
- Covers classification, regression, clustering, dimensionality reduction, model selection, and preprocessing.
- Unified `fit` / `predict` / `transform` interface across all estimators.
- Includes tools for cross-validation, hyperparameter search, pipeline construction, and metric computation.

---

## Dissertation Relevance
- Used throughout the project for metric computation (precision, recall, F1, AUC, calibration metrics), cross-validation, and threshold optimisation in the fairness mitigation experiments.

---

## Useful Resources
- JMLR: https://jmlr.org/papers/v12/pedregosa11a.html
- Documentation: https://scikit-learn.org

---

## Notes
- Cited for methodological completeness. The specific components used include `sklearn.metrics` (for F1, AUC, ECE computation) and `sklearn.calibration` (for reliability diagram construction).
