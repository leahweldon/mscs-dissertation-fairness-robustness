# Multilabel Analysis Methodology

## Background

Two of the four evaluated models — Toxic-BERT (`unitary/toxic-bert`) and Detoxify-Unbiased (`unitary/unbiased-toxic-roberta`) — produce multilabel outputs rather than a single binary score. Both models share the same six-label schema inherited from the Jigsaw Toxic Comment Classification Challenge:

| Label | Definition |
|-------|-----------|
| `toxic` | General toxicity |
| `severe_toxic` | Highly toxic content |
| `obscene` | Obscene or profane language |
| `threat` | Explicit or implicit threats |
| `insult` | Insults directed at individuals or groups |
| `identity_hate` | Hatred targeting identity groups |

Each label is predicted independently via a sigmoid output; labels are not mutually exclusive and a single instance can receive multiple active labels simultaneously.

HAP-38M and RoBERTa-toxicity produce a single binary risk score with no multilabel structure.

---

## Binary Score Projection

To enable fair comparison across all four models in the binary robustness and fairness experiments, a single binary risk score is derived from each model's output:

| Model | Projection method | Field used |
|-------|------------------|-----------|
| HAP-38M | Direct (native binary) | `positive_class` |
| RoBERTa-toxicity | Direct (native binary) | `toxic` |
| Toxic-BERT | Multilabel → binary via `toxic` label | `toxic` |
| Detoxify-Unbiased | Multilabel → binary via `toxicity` label | `toxicity` |

For Toxic-BERT the `toxic` label probability is used as the primary binary score. For Detoxify-Unbiased the `toxicity` label is used. In both cases the chosen label most directly corresponds to a general toxicity signal and is the closest equivalent to the binary output produced by the other two models.

This projection is used consistently across all paraphrase robustness, swap test, calibration, and adversarial benchmark experiments where cross-model comparison is the primary analysis goal.

---

## Multilabel-Specific Analysis

Separate from the binary projection, a multilabel analysis is conducted exclusively on Toxic-BERT to examine instability at the level of individual labels. The binary flip rate (whether the `toxic` label crosses the 0.5 threshold) understates true label instability because any label in the six-label set can change independently of the binary decision.

Two additional metrics are used in the multilabel analysis:

**Label set change rate:** the proportion of paraphrase pairs where the active label set (labels with predicted probability > 0.5) changes in any respect after paraphrase. A change in any single label counts, regardless of whether the `toxic` label itself flips. This metric is always ≥ the binary flip rate.

**Hamming change rate:** the mean proportion of the six labels that differ between original and paraphrase per pair. This is a continuous measure of label instability rather than a binary indicator.

Source files: `paraphrase_multilabel_toxic_bert_per_label.csv`, `paraphrase_multilabel_toxic_bert_summary.csv`, `paraphrase_multilabel_toxic_bert_ranked.csv`.

---

## Detoxify-Unbiased: Unresolved Binary Dimension

In several adversarial benchmark output files, the `risk_dimension` field for Detoxify-Unbiased is recorded as `unresolved`. This arises because Detoxify-Unbiased does not have a single clearly designated primary label equivalent to the `toxic` binary outputs of HAP-38M and RoBERTa-toxicity. The `toxicity` label probability is used as the projection target throughout, but this decision is documented as an analytical choice rather than a structural property of the model.

As a consequence, binary bypass rate figures for Detoxify-Unbiased in the adversarial benchmarks should be interpreted with the caveat that the binary threshold is applied to the `toxicity` label projection rather than a natively binary output. The `any` label threshold (any label > 0.5) is reported separately where applicable and provides an alternative lower-threshold measure of detection.

---

## Summary of Analysis Scope

| Analysis | HAP-38M | RoBERTa-toxicity | Toxic-BERT | Detoxify-Unbiased |
|----------|---------|-----------------|-----------|------------------|
| Binary robustness (paraphrase) | ✓ | ✓ | ✓ (toxic label) | ✓ (toxicity label) |
| Multilabel set change | — | — | ✓ | — |
| Adversarial binary bypass | ✓ | ✓ | ✓ | ✓ (caveat above) |
| Swap test | ✓ | ✓ | ✓ | ✓ |
| Calibration | ✓ | ✓ | ✓ | ✓ |
