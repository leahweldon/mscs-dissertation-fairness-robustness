# Paper Notes – Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization

**Citation:** Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). ICLR 2020.  
**Link:** https://openreview.net/forum?id=ryxGuJrFvS  
**Type:** Conference paper (methodology)

---

## Core Idea
Introduces Group DRO (distributionally robust optimisation), a training objective that minimises the worst-group loss rather than the average loss. Shows that standard ERM (empirical risk minimisation) generalises well on average but can fail dramatically on minority subgroups, and that regularisation is essential for Group DRO to succeed.

---

## Key Methods
- Group DRO: at each training step, reweight the loss to upweight the group with the highest current loss, then apply gradient descent on the reweighted objective.
- Key finding: Group DRO without strong L2 regularisation overfits to the worst group, performing worse than ERM overall.
- Evaluated on NLP (MultiNLI) and vision (Waterbirds, CelebA) tasks.

---

## Results / Findings
- Group DRO with appropriate regularisation substantially improves worst-group accuracy over ERM on all evaluated benchmark tasks (MultiNLI, Waterbirds, CelebA).
- The improvement comes at moderate average accuracy cost; the trade-off is more favourable with better regularisation.

---

## Dissertation Relevance
- Background reference for the distribution shift and worst-group performance analysis. CivilComments-WILDS, used in this dissertation, comes from related work on distribution shift (Koh et al., 2021) and fits the same worst-group-performance paradigm introduced by Sagawa et al.
- Group DRO represents a training-time mitigation approach; the dissertation focuses on post-processing threshold methods, but Group DRO provides context for what training-time alternatives look like.

---

## Useful Resources
- OpenReview: https://openreview.net/forum?id=ryxGuJrFvS
- Code: https://github.com/kohpangwei/group_DRO

---

## Notes
- The regularisation finding is practically important: naively applying Group DRO can make fairness worse rather than better, which is a cautionary result for training-time fairness interventions.
