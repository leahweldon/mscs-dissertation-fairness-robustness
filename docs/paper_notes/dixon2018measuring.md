# Paper Notes – Measuring and Mitigating Unintended Bias in Text Classification

**Citation:** Dixon, L., Li, J., Sorensen, J., Thain, N., & Vasserman, L. (2018). AIES 2018, pp. 67–73.  
**Link:** https://dl.acm.org/doi/10.1145/3278721.3278729  
**Type:** Conference paper (methodology + mitigation)

---

## Core Idea
One of the earliest papers to formally define and measure unintended bias in toxicity classifiers — specifically the tendency for classifiers to assign higher toxicity scores to text that merely mentions identity groups. Proposes data augmentation as a mitigation strategy.

---

## Key Methods
- **Measurement:** evaluates how toxicity scores change when identity terms are inserted into otherwise neutral sentences (an early form of the counterfactual evaluation / swap test).
- **Dataset:** uses internal Google/Jigsaw comments data; later led to the public CivilComments release.
- **Mitigation:** synthetic data augmentation — generating new training examples by substituting identity terms in existing labelled examples to reduce false positive rates on identity mentions.

---

## Results / Findings
- Classifiers trained without bias mitigation assign significantly higher toxicity scores to neutral sentences containing identity terms (e.g., "I am gay", "I am black").
- Data augmentation substantially reduces this effect with minimal degradation in overall accuracy.

---

## Dissertation Relevance
- Provides methodological precedent for the swap test used in this project. The counterfactual template-substitution approach (swapping identity terms across templates) operationalises the same measurement principle.
- The CivilComments dataset used in this project was developed from the same data infrastructure described here.

---

## Useful Resources
- ACM DL: https://dl.acm.org/doi/10.1145/3278721.3278729

---

## Notes
- Preceded by several years the formal fairness literature on equalized odds and FPR parity; the practical framing (classifier assigns higher scores to identity mentions) maps directly onto the FPR disparity metric used in the project's fairness evaluation.
