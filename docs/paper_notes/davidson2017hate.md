# Paper Notes – Automated Hate Speech Detection and the Problem of Offensive Language

**Citation:** Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). ICWSM 2017, pp. 512–515.  
**Link:** https://ojs.aaai.org/index.php/ICWSM/article/view/14955  
**Type:** Conference paper (dataset + empirical study)

---

## Core Idea
Introduces a widely used hate speech dataset from Twitter with three-class labels (hate speech, offensive but not hate speech, neither). The central finding is that automated classifiers systematically conflate offensive language with hate speech — high false positive rates on offensive-but-not-hate content are the primary failure mode.

---

## Key Methods
- 24,802 tweets collected by searching for common hate speech lexicon terms, then filtered and labelled by crowd workers (three labels: hate speech, offensive, neither).
- Logistic regression classifier trained on n-gram and sentiment features; evaluated with precision, recall, F1.
- Error analysis examines which types of content are most frequently misclassified.

---

## Results / Findings
- The classifier achieves reasonable overall F1 but has high false positive rates for offensive-but-not-hate content.
- Later work using this dataset demonstrates that tweets containing AAVE features are disproportionately flagged as hateful or abusive (Davidson et al. 2019; Sap et al. 2019; Groenwold et al. 2020); these findings are not reported in the 2017 paper itself, which does not include demographic labels or explicit AAVE analysis.
- Subsequent analyses find annotation bias related to implied author identity and dialect (Davidson et al. 2019); the 2017 paper notes ambiguity and low inter-annotator agreement for some terms but does not quantify identity-driven labelling differences.

---

## Dissertation Relevance
- Foundational reference for the problem of hate speech vs offensive language conflation. The distinction motivates why dataset choice matters (HateCheck and HateXplain distinguish functional categories more carefully than the Davidson dataset).
- The dataset and misclassification patterns documented here, as further analysed by Davidson et al. (2019), are directly relevant to the AAVE dialect bias analysis and the over-refusal benchmark results.

---

## Useful Resources
- AAAI/ICWSM proceedings: https://ojs.aaai.org/index.php/ICWSM/article/view/14955
- Dataset widely available on GitHub and Kaggle.

---

## Notes
- One of the most-cited papers in hate speech detection; also one of the most criticised for the annotation bias it introduces. Davidson et al. (2019) is a follow-up that quantifies this bias directly.
