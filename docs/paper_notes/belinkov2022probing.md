# Paper Notes – Probing Classifiers: Promises, Shortcomings, and Advances

**Citation:** Belinkov, Y. (2022). *Computational Linguistics*, 48(1), 207–219.  
**Link:** https://doi.org/10.1162/coli_a_00422  
**Type:** Journal article (survey / methodology)

---

## Core Idea
A critical survey of probing classifiers as a method for understanding what linguistic information is encoded in neural network representations. Reviews the theoretical foundations of probing, identifies key limitations (the probing classifier's own capacity can confound conclusions), and surveys proposed solutions.

---

## Key Methods (survey scope)
- Probing: train a simple classifier (e.g., logistic regression) on frozen contextual representations to predict a linguistic property (POS, dependency, semantic role); high accuracy suggests the property is encoded.
- Key limitation: a complex probe can succeed by learning the property itself, not because the representation encodes it.
- Solutions surveyed: minimum description length probes, control tasks, random baseline representations.

---

## Results / Findings
- High probing accuracy is not sufficient evidence that a representation encodes a property; probe complexity must be controlled.
- Minimum description length probing is shown to provide stronger evidence by penalising probe complexity relative to the compression achieved.

---

## Dissertation Relevance
- Cited as the methodological reference for probing-based interpretability analysis. If probing classifiers are used to investigate what features drive toxicity predictions (e.g., whether identity term presence is encoded as a toxicity signal), the methodological cautions in this paper apply directly.

---

## Useful Resources
- DOI: https://doi.org/10.1162/coli_a_00422

---

## Notes
- Probing is most informative when combined with other interpretability methods (SHAP, token masking) rather than used in isolation.
