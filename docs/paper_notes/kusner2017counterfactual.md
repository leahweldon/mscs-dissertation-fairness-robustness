# Paper Notes – Counterfactual Fairness

**Citation:** Kusner, M. J., Loftus, J. R., Russell, C., & Silva, R. (2017). NeurIPS 2017, pp. 4067–4077.  
**Link:** https://proceedings.neurips.cc/paper_files/paper/2017/hash/a486cd07e4ac3d270571622f4f316ec5-Abstract.html  
**Type:** Conference paper (theoretical)

---

## Core Idea
Defines counterfactual fairness using causal inference: a classifier is counterfactually fair if its prediction would remain the same in a world where the individual had a different protected attribute, all else equal. This is formalised using structural causal models (SCMs) and do-calculus.

---

## Key Methods
- A causal graph is specified over features, protected attributes, and the outcome.
- A predictor is counterfactually fair if its output distribution is the same under interventions that change the protected attribute.
- Estimation using structural equation models; the approach requires specifying a causal graph, which encodes domain assumptions.

---

## Results / Findings
- Counterfactual fairness is defined at the individual (counterfactual) level and is conceptually distinct from group fairness metrics like demographic parity and equalised odds; the paper argues that group metrics can miss individual-level unfairness even when they are satisfied.
- Demonstrated on a law school success prediction task; counterfactually fair classifiers sacrifice some accuracy relative to unconstrained models.

---

## Dissertation Relevance
- Background reference for the fairness theory landscape. The swap test used in this project implements a simplified version of counterfactual fairness testing: swapping identity terms in templates and checking whether predictions change.
- The theoretical grounding in causal inference provides a stronger motivation for the swap test than simple group parity metrics.

---

## Useful Resources
- NeurIPS proceedings link above.

---

## Notes
- Specifying a correct causal graph requires strong domain assumptions; this is the primary practical limitation of the approach. The swap test used here avoids this by testing templates rather than natural data.
