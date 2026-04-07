# Paper Notes – Mitigating Unwanted Biases with Adversarial Learning

**Citation:** Zhang, B. H., Lemoine, B., & Mitchell, M. (2018). AIES 2018, pp. 335–340.  
**Link:** https://dl.acm.org/doi/10.1145/3278721.3278779  
**Type:** Conference paper (fairness / training-time mitigation)

---

## Core Idea
Proposes adversarial debiasing: a two-component training objective in which a main classifier is jointly trained with an adversary whose sole task is to predict protected group membership from the classifier's intermediate representations. The main model is penalised for making its representations informative about group identity, suppressing the encoding at source rather than correcting its downstream effects.

---

## Key Methods
- **Architecture:** main classifier + adversary sharing a representation layer; gradients from the adversary are reversed when updating the main encoder (gradient reversal).
- **Objective:** minimise task loss while maximising adversary's error on group prediction.
- **Evaluation:** income prediction and toxicity tasks on UCI Adult and Twitter datasets; fairness measured via equalised odds (FPR/FNR parity).

---

## Results / Findings
- Achieves substantial FPR parity improvements over standard ERM at modest accuracy cost.
- Effectiveness depends on adversary capacity: too weak an adversary fails to suppress group-identity encoding; too strong risks collapsing task performance.
- Does not fully eliminate group-identity information when group membership correlates strongly with task-relevant features.

---

## Dissertation Relevance
- Cited in the Literature Review (Mitigation Strategies) as the primary training-time representational debiasing approach.
- Cited in Future Work as the method motivated by the probing classifier finding that group identity is linearly encoded in model representations.
- Provides a concrete success criterion: debiasing is effective at the representational level when probing AUC approaches 0.5.

---

## Useful Resources
- ACM DL: https://dl.acm.org/doi/10.1145/3278721.3278779

---

## Notes
- Key distinction from data augmentation and threshold adjustment: operates on the representation layer rather than inputs or outputs, meaning it targets the mechanistic cause identified in the probing analysis.
- The gradient reversal trick is equivalent to the adversary objective but is more computationally convenient than explicit minimax optimisation.
