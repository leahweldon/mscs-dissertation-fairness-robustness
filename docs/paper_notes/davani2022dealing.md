# Paper Notes – Dealing with Disagreements: Looking Beyond the Majority Vote in Subjective Annotations

**Citation:** Davani, A. M., Díaz, M., & Prabhakaran, V. (2022). *Transactions of the Association for Computational Linguistics*, 10, 92–110.  
**Link:** https://doi.org/10.1162/tacl_a_00449  
**Type:** Journal article (methodology)

---

## Core Idea
Argues that majority-vote aggregation of subjective annotations (such as toxicity labels) discards valuable information about genuine disagreement. Proposes training on the full distribution of annotator labels rather than the majority label, and shows this produces better-calibrated models that are more robust to annotator perspective.

---

## Key Methods
- Compares majority-vote training against multi-annotator models that retain per-annotator labels.
- Multi-annotator model: a shared encoder with annotator-specific output heads, trained on individual labels.
- Evaluated on hate speech and offensiveness datasets; metrics include accuracy, calibration (ECE), and performance disaggregated by annotator demographic group.

---

## Results / Findings
- Training on the full annotation distribution produces models that better represent annotator disagreement and generalise better to annotators from diverse demographic backgrounds.
- Majority-vote models are systematically better calibrated for majority annotator groups but worse for minority groups.
- The approach is particularly effective for inherently subjective labels where annotator identity correlates with judgement.

---

## Dissertation Relevance
- Relevant to the human annotation study and its limitations: a single annotator's judgements (used in this project) represent one perspective on paraphrase quality and are not guaranteed to represent the judgements of diverse annotator groups.
- The finding that majority-vote labels reflect majority annotator demographics connects to the Sap et al. (2022) finding that annotator bias propagates into training data.

---

## Useful Resources
- DOI: https://doi.org/10.1162/tacl_a_00449

---

## Notes
- The multi-annotator modelling approach is not implemented in this project, but the theoretical framing motivates treating single-annotator human evaluation results with appropriate caution.
