# Notes – Detoxify (Unbiased Variant)

**Citation:** Hanu, L., & Unitary team. (2020).  
**Link:** https://github.com/unitaryai/detoxify  
**Type:** Model card / multilabel toxicity classifier

---

## Core Idea
A family of multilabel toxicity classifiers released by Unitary AI. The unbiased variant (`unitary/unbiased-toxic-roberta`) was specifically trained to reduce unintended bias against identity group mentions, using the Jigsaw Unintended Bias in Toxicity Classification dataset.

---

## Key Methods / Model Facts
- Architecture: RoBERTa fine-tuned for multilabel classification.
- Training data: Jigsaw Unintended Bias in Toxicity Classification dataset (Civil Comments corpus with identity annotations).
- Output labels: toxic, severe_toxic, obscene, threat, insult, identity_hate.
- Three model variants: Original (BERT, Jigsaw Toxic Comment Classification), Unbiased (RoBERTa, Jigsaw Unintended Bias), and Multilingual.

---

## Results / Findings
- The unbiased variant was trained with identity-group-aware loss weighting to reduce false positive rates on sentences mentioning protected attributes without harmful intent.
- Performance is competitive on the Jigsaw leaderboard; the unbiased objective trades some raw accuracy for improved group fairness.

---

## Dissertation Relevance
- One of the four primary evaluated models. In all experiments a projection from the multilabel output is used to derive a binary toxicity score (the `toxic` label probability).
- The explicit bias-mitigation training objective makes this classifier a particularly interesting subject for the fairness and calibration analyses: the question is whether the stated bias-reduction carries over to the evaluation datasets used here.

---

## Useful Resources
- GitHub repository: https://github.com/unitaryai/detoxify
- Jigsaw Unintended Bias in Toxicity Classification dataset (Kaggle).

---

## Notes
- The multilabel output provides an opportunity to examine fine-grained label stability (see multilabel paraphrase analysis in this project), in addition to the binary robustness experiments shared with the other three models.
- The projection from multilabel to binary is a methodological choice that requires documentation; small changes in the `toxic` score may not reflect changes in other active labels.
