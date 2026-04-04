# Paper Notes – The Risk of Racial Bias in Hate Speech Detection

**Citation:** Sap, M., Card, D., Gabriel, S., Choi, Y., & Smith, N. A. (2019). ACL 2019, pp. 1668–1678.  
**Link:** https://aclanthology.org/P19-1163/  
**Type:** Conference paper (empirical study)

---

## Core Idea
Shows that hate speech detection models assign higher toxicity scores to tweets written in African-American English (AAE) than to equivalent tweets in Standard American English (SAE), when controlling for content. The paper traces this directly to bias in training data annotations, where AAE text is systematically labelled as more toxic by crowd workers.

---

## Key Methods
- Uses a dialect classifier (trained on geolocated tweets) to estimate the probability that each tweet is written in AAE.
- Analyses toxicity annotations from the Davidson et al. (2017) and Founta et al. (2018) datasets; shows that AAE probability predicts annotated toxicity.
- Evaluates three trained classifiers (LSTM, FastText, BERT) and demonstrates that all exhibit the same bias in their predictions.
- Proposes dialect priming as a potential debiasing intervention: showing annotators the demographic context of a tweet reduces the AAE penalty.

---

## Results / Findings
- Tweets estimated as AAE are up to two times more likely to be labelled as offensive or hateful than equivalent SAE tweets.
- All three evaluated classifiers replicate the annotation bias; BERT shows the smallest but still significant effect.
- Dialect priming reduces annotator bias but does not eliminate it.

---

## Dissertation Relevance
- Key empirical reference for the AAVE dialect bias analysis. The mechanism identified here (annotation bias → training data bias → model bias) is the causal chain underlying the FPR disparities observed in the group-level analysis for race-associated content.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/P19-1163/

---

## Notes
- Complementary to Davidson et al. (2019) and Sap et al. (2022); together these three papers provide converging evidence from different datasets and methods for the same structural finding.
