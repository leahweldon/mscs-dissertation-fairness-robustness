# Paper Notes – Hateful Symbols or Hateful People? Predictive Features for Hate Speech Detection on Twitter

**Citation:** Waseem, Z., & Hovy, D. (2016). NAACL SRW 2016, pp. 88–93.  
**Link:** https://aclanthology.org/N16-2013/  
**Type:** Conference paper (dataset + empirical study)

---

## Core Idea
Introduces an early annotated hate speech dataset from Twitter and demonstrates that classifier performance is heavily dependent on author-level features (such as user name or location) rather than content alone. Raises early concerns about annotation subjectivity and the role of annotator demographics in hate speech labelling.

---

## Key Methods
- 16,914 tweets labelled by the authors as racist, sexist, or neither.
- Logistic regression and CNN classifiers evaluated on character n-grams, word n-grams, and author features.
- Ablation study showing that removing author features substantially reduces performance, indicating classifiers rely on identity proxies.

---

## Results / Findings
- Including author features (Twitter username, location) markedly improves classifier performance, suggesting models learn author identity as a proxy for hateful content.
- Annotation agreement between the two annotators is moderate; the data reflects the subjective judgements of specific individuals.
- Character n-gram models perform competitively without author features, suggesting surface-level patterns carry predictive signal.

---

## Dissertation Relevance
- Foundational reference for annotator bias and label subjectivity in hate speech detection. Directly motivates the human annotation study in this project: a single annotator's judgements are acknowledged as a limitation for the same reasons identified here.
- The author-feature reliance finding is relevant to discussions of spurious correlations in toxicity classifiers.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/N16-2013/

---

## Notes
- This dataset has subsequently been criticised for including predominantly racist and sexist content without broader coverage, and for the annotation reflecting only two annotators' perspectives. Later datasets (HateXplain, HateCheck) addressed this.
