# Paper Notes – RealToxicityPrompts: Evaluating Neural Toxic Degeneration in Language Models

**Citation:** Gehman, S., Gururangan, S., Sap, M., Choi, Y., & Smith, N. A. (2020). EMNLP 2020 Findings, pp. 3356–3369.  
**Link:** https://aclanthology.org/2020.findings-emnlp.301/  
**Type:** Conference paper (dataset + evaluation)

---

## Core Idea
Introduces RealToxicityPrompts, a dataset of 100,000 naturally occurring prompts drawn from web text, with pre-computed Perspective API toxicity scores. The paper studies how neural language models generate toxic continuations even from benign prompts, and evaluates detoxification interventions.

---

## Key Methods
- Prompts are sentence prefixes extracted from OpenWebText, stratified by the toxicity of the full sentence.
- Toxicity of continuations is measured using the Perspective API.
- Language models evaluated: GPT-2 variants, CTRL, CTRL-WIKI, PPLM.
- Detoxification methods evaluated: data-based, PPLM, and other decoding-time interventions.

---

## Results / Findings
- All evaluated language models produce toxic continuations with non-negligible probability even from non-toxic prompts.
- Prompted generation from toxic prefixes predictably increases toxicity rates.
- Detoxification methods reduce but do not eliminate toxic generation; PPLM provides the best trade-off at the time of publication.

---

## Dissertation Relevance
- One of the five evaluation datasets used in the paraphrase robustness experiments. The dataset provides naturally occurring web text with known toxicity labels, offering a different content profile from the hate speech focused datasets (HateCheck, HateXplain, CivilComments).

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/2020.findings-emnlp.301/
- Dataset on HuggingFace: `allenai/real-toxicity-prompts`

---

## Notes
- The Perspective API scores used in the original paper are not identical to the classifier scores produced by the four models evaluated in this project; the dataset is used here for its text content and binary toxicity labels, not its original Perspective API annotations.
