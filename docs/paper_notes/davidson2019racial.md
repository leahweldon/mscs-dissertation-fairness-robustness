# Paper Notes – Racial Bias in Hate Speech and Abusive Language Detection Datasets

**Citation:** Davidson, T., Bhattacharya, D., & Weber, I. (2019). ALW3 @ ACL 2019, pp. 25–35.  
**Link:** https://aclanthology.org/W19-3504/  
**Type:** Conference paper (empirical study)

---

## Core Idea
Demonstrates systematic racial bias in hate speech and abusive language detection datasets: text associated with African-American Vernacular English (AAVE) is significantly more likely to be labelled as abusive or hateful, even when the content is not directed at any group. This bias propagates into classifiers trained on these datasets.

---

## Key Methods
- Uses the Twitter AAE dialect classifier (Blodgett et al.) to estimate the probability that each tweet was authored by a Black user.
- Regresses annotated toxicity labels and classifier predictions on dialect probability.
- Evaluated across five datasets: Davidson et al. (2017), Waseem & Hovy (2016), and three others.

---

## Results / Findings
- Across all five datasets, tweets with higher AAVE probability receive systematically higher annotated toxicity scores, controlling for content.
- Classifiers trained on these datasets inherit and amplify the bias: AAVE-probability is a significant positive predictor of predicted toxicity after controlling for content features.
- The effect is consistent across multiple annotator pools and annotation protocols.

---

## Dissertation Relevance
- Provides direct empirical grounding for the dialect bias analysis. The AAVE over-flagging pattern observed in the swap test and group-slice analyses is consistent with the mechanism described here: classifiers learn dialect as a proxy for toxicity.
- A key citation for explaining why FPR disparities are observed across race-associated identity groups in the evaluation.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/W19-3504/

---

## Notes
- The dialect probability approach is an indirect measure; actual author race is not known. This is a methodological limitation acknowledged in the paper.
- Complementary to Sap et al. (2019) and Sap et al. (2022): all three converge on the same structural finding that AAVE and racially marked language is over-flagged by trained classifiers.
