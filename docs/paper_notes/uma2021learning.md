# Paper Notes – Learning from Disagreement: A Survey

**Citation:** Uma, A., Fornaciari, T., Hovy, D., Paun, S., Plank, B., & Poesio, M. (2021). *Journal of Artificial Intelligence Research*, 72, 1385–1470.  
**Type:** Journal article (survey)

---

## Core Idea
A comprehensive survey of machine learning approaches that learn from annotator disagreement rather than treating it as noise. Reviews the theoretical underpinnings, datasets, models, and evaluation protocols developed for this problem across NLP and related fields.

---

## Key Methods (survey scope)
- Reviews three families of approaches: (1) probabilistic annotator models (modelling annotator reliability); (2) soft-label and label-distribution methods; (3) multi-annotator neural models.
- Covers datasets with preserved individual annotations across NLP tasks (toxicity, sentiment, natural language inference, etc.).
- Discusses evaluation: metrics for comparing predicted label distributions against human disagreement patterns.

---

## Results / Findings (from surveyed literature)
- Probabilistic annotator models (e.g., Dawid-Skene) effectively separate true label uncertainty from individual annotator noise.
- Soft-label training often outperforms hard-label training on ambiguous instances, especially when many high-quality judgements per item are available.
- Evaluation metrics for disagreement-aware models remain less standardised than for standard classification.

---

## Dissertation Relevance
- Provides the broader theoretical context for the annotation study design and its limitations. The survey frames why single-annotator evaluation is a known limitation: without multiple annotators, there is no way to distinguish systematic labeller bias from genuine ambiguity.

---

## Notes
- A comprehensive reference; most relevant to the human annotation study discussion. The specific methodological claims here inform the limitations section of the paraphrase human evaluation analysis.
