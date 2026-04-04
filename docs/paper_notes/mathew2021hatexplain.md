# Paper Notes – HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection

**Citation:** Mathew, B., Saha, P., Yimam, S. M., Biemann, C., Goyal, P., & Mukherjee, A. (2021). AAAI 2021, vol. 35, no. 17, pp. 14867–14875.  
**Link:** https://ojs.aaai.org/index.php/AAAI/article/view/17745  
**Type:** Conference paper (dataset + evaluation)

---

## Core Idea
Introduces HateXplain, a hate speech dataset annotated with: (1) a three-class label (hate speech, offensive, normal); (2) the target community; and (3) rationale spans — the specific words or phrases that justify the label. The rationale annotations enable explainability evaluation alongside classification.

---

## Key Methods
- Source data: Twitter and Gab posts covering a wide range of identity targets.
- Annotation: three annotators per post; majority-vote label; annotators also highlight rationale tokens and identify target communities.
- 20,148 posts total; inter-annotator agreement reported via Krippendorff's alpha.
- Evaluation includes classification metrics (F1) and rationale quality metrics (PLAUSIBILITY and FAITHFULNESS scores).

---

## Results / Findings
- Standard BERT-based classifiers achieve reasonable F1 on the three-class task but produce rationales that are less plausible than human rationales.
- Models trained with rationale supervision produce better explanations without substantially sacrificing classification performance.
- Target community annotations reveal systematic differences in model performance across groups.

---

## Dissertation Relevance
- One of the primary evaluation datasets. Binary labels (hate speech + offensive vs normal) are used in the baseline performance and paraphrase robustness experiments.
- The target community annotations enable group-level slice analysis, connecting the dataset directly to the fairness evaluation component of this project.

---

## Useful Resources
- AAAI proceedings: https://ojs.aaai.org/index.php/AAAI/article/view/17745
- Dataset on HuggingFace: `hatexplain`
- GitHub: https://github.com/hate-alert/HateXplain

---

## Notes
- The three-class label (hate / offensive / normal) is collapsed to binary (hate+offensive vs normal) for consistency with the binary classifiers evaluated in this project; this decision affects which boundary cases are treated as positives.
- The rationale annotations are not used in the dissertation experiments but represent a natural avenue for interpretability analysis.
