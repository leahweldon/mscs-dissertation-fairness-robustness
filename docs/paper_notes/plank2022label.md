# Paper Notes – The "Problem" of Human Label Variation: On Ground Truth in Data, Modeling and Evaluation

**Citation:** Plank, B. (2022). EMNLP 2022, pp. 10671–10682.  
**Link:** https://doi.org/10.18653/v1/2022.emnlp-main.731  
**Type:** Conference paper (position / survey)

---

## Core Idea
Argues that human label variation (disagreement between annotators) is not simply noise or error to be eliminated — it is a meaningful signal that reflects genuine subjectivity, ambiguity, and annotator diversity. Proposes that NLP models should learn from and represent this variation rather than collapsing it to a single "ground truth" label.

---

## Key Methods (survey and position)
- Reviews NLP tasks where annotator disagreement is systematic and meaningful (toxicity, sentiment, natural language inference, named entity recognition).
- Discusses three perspectives: (1) disagreement as noise, (2) disagreement as a label distribution to model, (3) disagreement as an intrinsic property of the task.
- Surveys methods for handling disagreement: soft labels, multi-annotator models, and distributional approaches.

---

## Results / Findings
- Models trained on majority-vote labels discard useful signal and produce overconfident predictions on genuinely ambiguous instances.
- Soft-label training and multi-annotator models are more calibrated and better at predicting human disagreement patterns.
- Redefining "ground truth" as a distribution rather than a single label is both theoretically justified and practically beneficial.

---

## Dissertation Relevance
- Frames the annotation study limitations: using a single annotator collapses what may be genuine label variation into a single perspective. The weak correlations between human acceptability scores and robustness metrics may partly reflect this ambiguity.
- Supports the methodological decision to report human evaluation results descriptively rather than treating them as ground truth for model correctness.

---

## Useful Resources
- ACL Anthology: https://doi.org/10.18653/v1/2022.emnlp-main.731

---

## Notes
- Pairs well with Davani et al. (2022); both papers advocate for moving beyond majority-vote labels in subjective annotation tasks.
