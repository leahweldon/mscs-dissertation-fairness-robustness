# Paper Notes – Annotators with Attitudes: How Annotator Beliefs and Identities Bias Toxic Language Detection

**Citation:** Sap, M., Swayamdipta, S., Vianna, L., Zhou, X., Choi, Y., & Smith, N. A. (2022). NAACL 2022, pp. 5884–5906.  
**Link:** https://aclanthology.org/2022.naacl-main.431/  
**Type:** Conference paper (empirical study)

---

## Core Idea
Demonstrates that annotator identity and prior beliefs substantially influence toxicity labels assigned to the same text. Annotators who hold more racial bias assign higher toxicity to African-American Vernacular English (AAVE) text, and their annotations propagate into model training data, producing biased classifiers.

---

## Key Methods
- Annotators complete the Racial Resentment Scale and Modern Sexism Scale before labelling toxic language examples.
- Texts include AAVE-associated and White-aligned English examples from the Davidson et al. (2017) dataset and others.
- Models trained on annotations from high-racial-resentment vs low-racial-resentment annotators are evaluated for systematic differences in predicted toxicity.
- Analyses include regression of annotator belief scores on label rates, and model predictions across dialect groups.

---

## Results / Findings
- Higher racial resentment scores predict higher rates of labelling AAVE text as toxic, independently of the text's actual content.
- Models trained on biased annotations inherit the annotator bias: AAVE text is predicted as more toxic than equivalent White-aligned English.
- The effect is driven specifically by annotator demographics and beliefs, not by text difficulty or ambiguity.

---

## Dissertation Relevance
- Provides empirical grounding for the AAVE dialect bias analysis in the project. The finding that annotator bias enters classifiers via training data explains a structural cause of the FPR disparities observed for AAVE-associated content.
- Also relevant to the human annotation study: a single annotator conducting all paraphrase quality ratings introduces a similar potential for subjectivity and consistency limitations.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/2022.naacl-main.431/

---

## Notes
- This paper is complementary to Sap et al. (2019) and Davidson et al. (2019): all three converge on the same structural finding from different angles (algorithmic, annotator, dataset).
