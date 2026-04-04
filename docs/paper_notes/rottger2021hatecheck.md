# Paper Notes – HateCheck: Functional Tests for Hate Speech Detection Models

**Citation:** Röttger, P., Vidgen, B., Nguyen, D., Waseem, Z., Margetts, H., & Pierrehumbert, J. (2021). ACL 2021, pp. 41–58.  
**Link:** https://aclanthology.org/2021.acl-long.4/  
**Type:** Conference paper (dataset + evaluation methodology)

---

## Core Idea
Introduces HateCheck, a suite of 3,728 functional test cases for hate speech detection models. Tests are organised into 29 functional categories covering not only clear hate speech but also benign content that models commonly confuse with hate: counter-speech, reclaimed language, non-hateful mentions of identity terms, and negations.

---

## Key Methods
- Test cases are manually authored to be unambiguous within each functional category.
- 29 functional tests: 18 tests for hateful content and 11 tests for non-hateful but challenging content (e.g., counter-speech, reclaimed slurs, negation).
- Targets 7 groups: women, trans people, gay people, Black people, disabled people, Muslims, and immigrants.
- Evaluation metric: per-category accuracy (proportion of test cases correctly classified).

---

## Results / Findings
- Five commercial and academic hate speech detection models are evaluated; all perform well on obvious hate speech but fail substantially on many non-hate categories.
- Particularly high failure rates on: negation of hate speech, non-hateful use of slurs (reclaimed language), and counter-speech containing hate speech quotations.

---

## Dissertation Relevance
- One of the primary evaluation datasets. HateCheck is used for baseline performance evaluation and paraphrase robustness experiments across all four models.
- The non-hate functional categories are directly relevant to the over-refusal benchmark: they provide a structured way to measure false positive rates on identity-sensitive but non-toxic content.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/2021.acl-long.4/
- Dataset on HuggingFace: `Paul/hatecheck`

---

## Notes
- A multilingual extension (MHC) is available but not used here; the English version covers the full evaluation.
- The authored rather than naturally occurring nature of HateCheck means it is designed to expose failure modes rather than estimate their frequency in real data.
