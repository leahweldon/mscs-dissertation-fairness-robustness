# Paper Notes – Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics

**Citation:** Swayamdipta, S., Schwartz, R., Lourie, N., Wang, Y., Hajishirzi, H., Smith, N. A., & Choi, Y. (2020). EMNLP 2020, pp. 9275–9293.  
**Link:** https://aclanthology.org/2020.emnlp-main.746/  
**Type:** Conference paper (methodology)

---

## Core Idea
Introduces Dataset Cartography, a method for characterising training instances by their behaviour across training epochs: mean model confidence (whether the model tends to get it right) and variability (whether the model's confidence fluctuates). This produces a map of the dataset into easy-to-learn, hard-to-learn, and ambiguous regions.

---

## Key Methods
- Trains a model and records per-instance probability of the gold label at each epoch.
- Computes: (1) confidence — mean gold-label probability across epochs; (2) variability — standard deviation across epochs.
- Three regions: easy (high confidence, low variability), ambiguous (moderate confidence, high variability), hard (low confidence, low variability).
- Shows that training on ambiguous instances outperforms training on easy instances for out-of-distribution generalisation.

---

## Results / Findings
- Ambiguous instances are the most informative for learning; easy instances contribute little to generalisation.
- Hard instances are often mislabelled or inherently difficult; filtering them improves model performance.
- Dataset cartography identifies dataset quality issues (labelling errors, ambiguous cases) that are not visible from accuracy alone.

---

## Dissertation Relevance
- Cited in the context of dataset quality analysis. The concept of ambiguous instances maps onto the borderline cases in the paraphrase and adversarial benchmarks where model predictions are unstable — instances with high predicted-probability variability across transformations.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/2020.emnlp-main.746/
- GitHub: https://github.com/allenai/cartography

---

## Notes
- The method requires multiple training runs to compute variability; it is an analysis tool rather than a training objective. Its connection to this project is diagnostic and conceptual rather than directly methodological.
