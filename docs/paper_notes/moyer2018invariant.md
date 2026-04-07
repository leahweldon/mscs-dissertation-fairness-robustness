# Paper Notes – Invariant Representations without Adversarial Training

**Citation:** Moyer, D., Gao, S., Brekelmans, R., Galstyan, A., & Ver Steeg, G. (2018). NeurIPS 2018.  
**Link:** https://proceedings.neurips.cc/paper/2018/hash/9a96a2c73c0d477ff2a6da3bf538f4f4-Abstract.html  
**Type:** Conference paper (fairness / representation learning)

---

## Core Idea
Shows that invariant representations -- embeddings from which group membership cannot be predicted above chance -- can be obtained by minimising mutual information between the learned representation and the sensitive attribute. Uses a variational upper bound on mutual information as a tractable training objective, avoiding the need for a jointly trained adversary.

---

## Key Methods
- **Objective:** adds a mutual information penalty term I(Z; S) to the standard task loss, where Z is the representation and S is the sensitive attribute.
- **Tractable bound:** mutual information is upper-bounded using a variational approximation (total correlation bound), enabling gradient-based optimisation.
- **Evaluation:** image and tabular datasets with protected attributes; invariance measured by probing accuracy for group membership from Z.

---

## Results / Findings
- Achieves representations from which group membership cannot be decoded above chance, as measured by probing classifiers.
- Demonstrates that adversarial training is not necessary to obtain invariant representations; the variational MI bound is sufficient and more stable to train.
- Fairness gains (FPR/FNR parity) are comparable to adversarial debiasing with reduced training complexity.

---

## Dissertation Relevance
- Cited in the Literature Review (Mitigation Strategies) alongside Zhang et al. (2018) as a complementary approach to representational debiasing.
- Key advantage over adversarial debiasing: can be applied as an auxiliary loss term during fine-tuning of a pre-trained encoder without modifying the training loop architecture.
- Reinforces the probing success criterion: a debiasing intervention is effective when probing AUC for group membership approaches 0.5.

---

## Useful Resources
- NeurIPS proceedings: https://proceedings.neurips.cc/paper/2018/hash/9a96a2c73c0d477ff2a6da3bf538f4f4-Abstract.html

---

## Notes
- The variational MI bound is related to the β-VAE objective; the connection to disentangled representation learning literature is noted in the paper.
- Practical advantage for toxicity classifier fine-tuning: no adversary to balance, simpler to tune, compatible with HuggingFace Trainer via a custom loss callback.
