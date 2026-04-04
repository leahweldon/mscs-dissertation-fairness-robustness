# Paper Notes – Bias in Bios: A Case Study of Semantic Representation Bias in a High-Stakes Setting

**Citation:** De-Arteaga, M., Romanov, A., Wallach, H., Chayes, J., Borgs, C., Chouldechova, A., Geyik, S., Kenthapadi, K., & Kalai, A. T. (2019). FAccT 2019, pp. 120–128.  
**Type:** Conference paper (empirical study)

---

## Core Idea
Demonstrates that occupational classification models trained on online biographies learn to encode gender as a predictive feature, leading to systematic performance disparities across occupations with gender-skewed distributions. Even when gender is not an explicit input feature, it is recoverable from learned representations.

---

## Key Methods
- Dataset: 397,340 online biographies from Common Crawl, labelled with occupation.
- Classifier: fastText and BERT models trained to predict occupation from biography text.
- Bias analysis: compares F1 per occupation broken down by inferred gender; measures the correlation between occupational gender skew and classification error disparity.
- Probing: linear classifier trained on learned representations to predict gender; high accuracy confirms gender is encoded.

---

## Results / Findings
- Performance disparities are largest for occupations with the most extreme gender imbalances (e.g., surgeon, nurse).
- Gender is recoverable from BERT representations even after explicit gender mention removal, showing that indirect proxies are sufficient for the model to encode it.
- Scrubbing gender words reduces but does not eliminate the bias.

---

## Dissertation Relevance
- Provides a canonical example of representation bias — the phenomenon underlying identity-correlated FPR/FNR disparities in toxicity classifiers. The mechanism (model learns protected attribute from surface proxies) is the same one that produces dialect-correlated prediction errors in this project.

---

## Notes
- The occupation classification setting is different from toxicity detection, but the structural finding (models encode protected attributes via proxies even without explicit features) generalises directly.
