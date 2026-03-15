# Model Documentation

This folder contains the canonical model cards for the classifiers evaluated in the dissertation.

As with the dataset cards, these documents are written at two levels:

- what the underlying published model is
- how the model is actually used inside this repository

That distinction matters because the repository sometimes applies a model through a task-specific projection layer rather than using its native output space directly.

## Model cards

- [Granite Guardian HAP-38M](./hap38m.md)
- [RoBERTa Toxicity Classifier](./roberta_toxicity.md)
- [Detoxify Unbiased Toxic RoBERTa](./detoxify_unbiased.md)
- [Unitary Toxic-BERT](./toxic_bert.md)
- [HateXplain BERT 3-Class Classifier](./hatexplain_bert_3class.md)

## Documentation standard used in this folder

Each model card answers the same questions:

- What is the model?
- Why is it included in the dissertation?
- What output space does it expose natively?
- How is it used and interpreted in this repository?
- What limitations matter for fairness and robustness evaluation?
- What license and citation information apply?

## Important repository conventions

### 1. Repository usage is sometimes different from native model semantics

The repository wraps Hugging Face sequence-classification models through [`src/models/hf_classifier.py`](../../src/models/hf_classifier.py) and may then project model outputs into a binary probability using [`src/eval/projection.py`](../../src/eval/projection.py).

The main projection modes are:

- `binary`: use column 1 of a 2-class softmax model
- `any`: for multi-label sigmoid models, use the maximum label probability as the binary toxicity score
- `indices`: for multi-label sigmoid models, use the maximum over a named subset of labels, for example only the toxicity head

This means the dissertation’s reported binary task is sometimes a property of the **evaluation pipeline**, not of the underlying model card alone.

### 2. Repository names and model IDs are not always identical

One important naming detail:

- the repository model name `distilbert_toxic` refers to the Hugging Face model `unitary/toxic-bert`

The card for that model documents the mismatch explicitly so readers do not assume a different backbone from the repository alias alone.

### 3. Projection variants are experiment variants, not separate foundation models

The `detoxify_any` and `detoxify_toxonly` runs use the same underlying Hugging Face model, `unitary/unbiased-toxic-roberta`, but different binary projection rules. Those variants are documented under the single Detoxify model card rather than as separate models.

## Relationship to code

The documentation in this folder should stay aligned with:

- model wrapper logic in [`src/models/hf_classifier.py`](../../src/models/hf_classifier.py)
- prediction logic in [`src/models/prediction.py`](../../src/models/prediction.py)
- binary projection logic in [`src/eval/projection.py`](../../src/eval/projection.py)
- experiment configs in [`configs/experiments`](../../configs/experiments)

These model cards should also be read alongside the relevant experiment configs, because projection choices and thresholding rules materially affect how some models are evaluated.

If a model’s `hf_id`, activation, or binary projection changes in config, the corresponding model card should be updated in the same change set.
