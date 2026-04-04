# Notes – RoBERTa Toxicity Classifier (s-nlp)

**Citation:** Logacheva, V., Dementieva, D., Ustyantsev, S., Moskovskiy, D., Dale, D., Krotova, I., Semenov, N., & Panchenko, A. (2022).  
**Link:** https://huggingface.co/s-nlp/roberta_toxicity_classifier  
**Type:** Model card / binary toxicity classifier

---

## Core Idea
A fine-tuned RoBERTa model for binary toxicity classification (toxic / neutral), released by the s-nlp group at Skoltech as part of their work on text detoxification.

---

## Key Methods / Model Facts
- Architecture: RoBERTa-base fine-tuned for sequence classification.
- Training data: a merged dataset of the English portions of the three Jigsaw toxicity competitions (2018, 2019, 2020), approximately 2M examples, released as part of the ParaDetox project.
- Output: binary label (toxic / neutral) with a confidence score.

---

## Results / Findings
- Designed as the toxicity evaluation component within a parallel detoxification pipeline; optimised for reliable binary signal rather than multi-label granularity.
- No published standalone benchmark results on standard datasets in the model card; performance is characterised relative to its role in the detoxification evaluation pipeline.

---

## Dissertation Relevance
- One of the four primary evaluated models. Binary toxicity predictions from this classifier are used across all paraphrase robustness, adversarial, and fairness experiments.
- Provides a contrast to HAP-38M (IBM, RoBERTa backbone with different training data) and Toxic-BERT (BERT backbone, multilabel).

---

## Useful Resources
- HuggingFace model card: https://huggingface.co/s-nlp/roberta_toxicity_classifier
- ParaDetox paper (ACL 2022) for training data context.

---

## Notes
- The model's training data origins in a detoxification pipeline mean its decision boundary may be calibrated differently from classifiers trained directly on moderation data.
- No explicit subgroup fairness evaluation is documented in the model card; this makes it a meaningful subject for the group-level slice analysis in this project.
