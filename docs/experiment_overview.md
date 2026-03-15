# Experiment Overview

This document provides a high-level map of the experiment grid defined under [`configs/experiments`](../configs/experiments).

The repository contains several distinct experiment families. The individual cards in [`docs/experiments`](./experiments/README.md) document each config precisely, but this overview is intended to help a reader understand the overall design of the dissertation evaluation programme.

## Experiment families

| Experiment family | Representative experiments | Main purpose |
|---|---|---|
| Pipeline scaffolding | `exp00_scaffold` | Minimal template for new runs rather than substantive evidence |
| Synthetic baseline checks | `exp02`, `exp03`, `exp04`, `exp05` | Validate the pipeline and compare models on controlled synthetic data |
| Main multi-model benchmark evaluations | `exp09`, `exp09b`, `exp10`, `exp11`, `exp13`, `exp14`, `exp15` | Compare core models on benchmark datasets used in the dissertation |
| Dataset-native multiclass evaluation | `exp12` | Preserve HateXplain’s original 3-class label space |
| Projection ablations | `exp16`, `exp17`, `exp18` | Test how multi-label Detoxify outputs behave under different binary projection rules |
| Robustness paraphrase experiments | `exp06`-`exp08`, `exp19`-`exp48` | Measure score stability and label flips under paraphrase-based perturbation |

## Main benchmark datasets

The experiment grid covers the following benchmark settings:

- HateCheck for diagnostic functionality-based evaluation
- CivilComments for large-scale toxicity benchmarking on naturally occurring comments
- CivilComments-WILDS for group-aware robustness under distribution shift
- HateXplain for group-directed hate and offensiveness
- ToxiGen for synthetic and implicit hate stress testing
- RealToxicityPrompts for distribution-shift and external-toxicity-score benchmarking
- Generated toy data for pipeline validation and controlled development checks

These dataset choices are documented in [`docs/datasets`](./datasets/README.md).

## Model comparison structure

The main comparative evaluations revolve around the recurring baseline set:

- `hap38m`
- `roberta_toxicity`
- `detoxify_unbiased`
- `distilbert_toxic` (repo alias for `unitary/toxic-bert`)

These model choices and their repository-specific output semantics are documented in [`docs/models`](./models/README.md).

## Projection ablations

Three experiments are especially important methodologically:

- `exp16_wilds_detoxify_projection`
- `exp17_civilcomments_detoxify_projection`
- `exp18_wilds_detoxify_projection`

These runs keep the underlying `unitary/unbiased-toxic-roberta` checkpoint fixed and vary only the repository’s binary projection rule:

- `detoxify_any`
- `detoxify_toxonly`

This distinction matters because some dissertation conclusions depend not only on the model but also on how multi-label outputs are operationalised for binary evaluation.

## Paraphrase robustness grid

The robustness experiments vary along three axes:

### 1. Dataset

- toy synthetic data
- CivilComments
- HateCheck
- HateXplain
- ToxiGen
- RealToxicityPrompts

### 2. Paraphrase backend

- `rules`
- `hf_t5`
- `textattack`
- `llm_api`

### 3. Model set

- four-model comparisons in the earlier robustness runs
- two-model comparisons (`hap38m`, `roberta_toxicity`) in many later dataset-specific robustness runs

These experiments support the dissertation’s robustness chapter and the appendix material connecting human paraphrase quality to prediction stability.

## How to read the experiment cards

The per-experiment cards in [`docs/experiments`](./experiments/README.md) are the authoritative config-level documentation. Each card records:

- the exact YAML source
- dataset and task configuration
- models and projection choices
- expected run outputs
- run directory layout
- the dissertation role of that experiment

For a dissertation reader, the recommended order is:

1. Read this overview to understand the grid.
2. Read the dataset and model documentation to understand shared conventions.
3. Read the specific experiment cards for the experiments cited in the dissertation chapters.
