# Paper Notes – A Unified Approach to Interpreting Model Predictions (SHAP)

**Citation:** Lundberg, S. M., & Lee, S.-I. (2017). NeurIPS 2017, pp. 4768–4777.  
**Link:** https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html  
**Type:** Conference paper (methodology)

---

## Core Idea
Introduces SHAP (SHapley Additive exPlanations), a unified framework for interpreting model predictions based on Shapley values from cooperative game theory. SHAP assigns each feature a contribution to the prediction for a specific instance, with theoretical guarantees of consistency, local accuracy, and missingness.

---

## Key Methods
- Defines additive feature attribution methods as a class and shows that SHAP is the unique member satisfying three desirable axioms: local accuracy, missingness, and consistency.
- Derives efficient computation methods: TreeSHAP for tree-based models (exact, polynomial time) and KernelSHAP for any model (approximation).
- Provides both local explanations (per-instance feature contributions) and global summaries (mean absolute SHAP value per feature).

---

## Results / Findings
- SHAP unifies several existing attribution methods (LIME, DeepLIFT, Shapley sampling) as special cases or approximations.
- TreeSHAP substantially outperforms existing methods in computational efficiency for tree ensembles.
- SHAP values are shown to be more consistent with human intuition on benchmark explanation tasks than existing methods.

---

## Dissertation Relevance
- Cited in the context of the interpretability extension analysis. SHAP provides a principled approach to identifying which input tokens drive toxicity predictions, which is relevant to understanding why certain adversarial reframings bypass classifiers.

---

## Useful Resources
- NeurIPS proceedings link above.
- GitHub: https://github.com/shap/shap

---

## Notes
- The interpretability analyses referenced in the project (probing classifiers, token masking) are complementary to SHAP; SHAP is the most widely applicable of the three and requires no model-internal access for KernelSHAP.
