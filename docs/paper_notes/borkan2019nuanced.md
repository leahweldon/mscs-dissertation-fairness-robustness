# Paper Notes – Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification

**Citation:** Borkan, D., Dixon, L., Sorensen, J., Thain, N., & Vasserman, L. (2019). WWW '19 Companion, pp. 491–500.  
**Link:** https://arxiv.org/abs/1903.04561  
**Type:** Conference paper (dataset + evaluation methodology)

---

## Core Idea
Introduces the CivilComments dataset and a suite of subgroup bias metrics designed to measure unintended bias in text classifiers — specifically, the tendency to assign higher toxicity scores to comments that merely mention a protected identity group.

---

## Key Methods
- **Dataset:** Civil Comments platform data; approximately 2 million comments total (1.8M train) with crowd-sourced toxicity ratings and identity group annotations covering race, religion, gender, sexual orientation, and disability.
- **Bias metrics:** Subgroup AUC, BPSN AUC (Background Positive Subgroup Negative), BNSP AUC (Background Negative Subgroup Positive), and a final aggregated bias score using a generalised mean.
- Metrics specifically isolate whether a model incorrectly associates group identity mentions with toxicity, independent of actual toxic content.

---

## Results / Findings
- Demonstrates that standard AUC can mask substantial per-group performance disparities.
- The BPSN and BNSP metrics expose distinct failure modes: over-flagging identity mentions in non-toxic text, and under-flagging toxic text targeting specific groups.

---

## Dissertation Relevance
- CivilComments is one of the primary evaluation datasets. The subgroup identity annotations enable group-level FPR/FNR analysis and calibration evaluation by demographic target.
- The bias metrics introduced here directly motivate the subgroup fairness evaluation design.

---

## Useful Resources
- arXiv: https://arxiv.org/abs/1903.04561
- Jigsaw Unintended Bias in Toxicity Classification (Kaggle) for the full dataset.
- CivilComments-WILDS version: https://wilds.stanford.edu/datasets/

---

## Notes
- The identity annotations in CivilComments are binary flags (does this comment mention the group?) not confirmed demographic information about the commenter.
- Small subgroup sizes (e.g., disability, Jewish) limit the statistical power of per-group analyses; confidence intervals are reported throughout to account for this.
