# Notes – Toxic-BERT

**Citation:** Unitary. (2019).  
**Link:** https://huggingface.co/unitary/toxic-bert  
**Type:** Model card / multilabel toxicity classifier

---

## Core Idea
A BERT-base model fine-tuned on the Jigsaw Toxic Comment Classification Challenge dataset for multilabel toxicity detection. Released by Unitary AI as a lightweight, widely used baseline for toxic content classification.

---

## Key Methods / Model Facts
- Architecture: BERT-base-uncased fine-tuned for multilabel sequence classification.
- Training data: Jigsaw Toxic Comment Classification Challenge (Wikipedia talk page comments).
- Output labels: toxic, severe_toxic, obscene, threat, insult, identity_hate.
- Predictions are produced per label as independent sigmoid probabilities (not softmax).

---

## Results / Findings
- Achieves competitive performance on the Jigsaw Toxic Comment Classification Challenge.
- As a BERT-base model it is smaller and faster than RoBERTa-based alternatives, at some cost to accuracy on harder examples.

---

## Dissertation Relevance
- One of the four primary evaluated models. The multilabel output enables both binary robustness experiments (using the `toxic` label) and fine-grained multilabel stability analysis.
- The Jigsaw training data origin (Wikipedia talk pages) differs substantially from the evaluation datasets used in this project (HateCheck, CivilComments, HateXplain), making cross-domain generalisation a natural line of analysis.

---

## Useful Resources
- HuggingFace model card: https://huggingface.co/unitary/toxic-bert
- Jigsaw Toxic Comment Classification Challenge (Kaggle) for training data context.

---

## Notes
- In some project files this model is referred to as `distilbert_toxic`; this is a labelling inconsistency — the model is `unitary/toxic-bert` (BERT, not DistilBERT).
- The multilabel structure means the binary flip rate understates true label instability; the multilabel paraphrase analysis directly addresses this.
