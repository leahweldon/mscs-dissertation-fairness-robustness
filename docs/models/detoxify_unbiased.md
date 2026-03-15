# Model Card: Detoxify Unbiased Toxic RoBERTa

## What it is

This repository evaluates the Hugging Face model [`unitary/unbiased-toxic-roberta`](https://huggingface.co/unitary/unbiased-toxic-roberta), referred to locally as `detoxify_unbiased`.

It is a multi-label toxicity classifier associated with the Detoxify family, designed to score multiple related toxicity dimensions rather than only a single binary class.

## Why it is included in this dissertation

This model is important because it provides a contrasting output structure to the binary classifiers in the repository.

It is included in order to test:

- whether a multi-label toxicity model behaves differently from single-head binary models
- how projection choice affects fairness and calibration conclusions
- whether using all toxicity heads or only a toxicity-specific head changes performance materially

## Source and access

- Hugging Face model card: <https://huggingface.co/unitary/unbiased-toxic-roberta>

## Native output space

In repository use, this model is treated as a multi-label sigmoid classifier. The wrapper uses:

- `activation: sigmoid`

Binary evaluation is then imposed through a projection step. Two projection strategies appear in the repository:

- `any`: use the maximum score across all output labels
- `indices`: use the maximum score across a named subset of labels, typically the toxicity head

The underlying model is unchanged; only the repository's binary scoring rule changes. These are evaluation choices made by the repository, not different foundation models.

## How it is used in this repository

The model appears in the standard multi-model benchmark comparisons under the name `detoxify_unbiased`, for example in:

- [`configs/experiments/exp10_civilcomments_multi_models.yaml`](../../configs/experiments/exp10_civilcomments_multi_models.yaml)
- [`configs/experiments/exp11_hatexplain_binary_multi_models.yaml`](../../configs/experiments/exp11_hatexplain_binary_multi_models.yaml)
- [`configs/experiments/exp13_toxigen_binary_multi_models.yaml`](../../configs/experiments/exp13_toxigen_binary_multi_models.yaml)
- [`configs/experiments/exp14_realtoxicityprompts_binary_multi_models.yaml`](../../configs/experiments/exp14_realtoxicityprompts_binary_multi_models.yaml)
- [`configs/experiments/exp15_civilcomments_wilds_multi_models.yaml`](../../configs/experiments/exp15_civilcomments_wilds_multi_models.yaml)
- [`configs/experiments/exp09b_hatecheck_full_multi_models.yaml`](../../configs/experiments/exp09b_hatecheck_full_multi_models.yaml)

In those runs, the usual projection is:

- `binary_projection: { method: any }`

The repository also runs explicit projection ablations using the same Hugging Face model:

- [`configs/experiments/exp17_civilcomments_detoxify_projection.yaml`](../../configs/experiments/exp17_civilcomments_detoxify_projection.yaml)
- [`configs/experiments/exp18_wilds_detoxify_projection.yaml`](../../configs/experiments/exp18_wilds_detoxify_projection.yaml)

Those experiments define:

- `detoxify_any`: maximum over all heads
- `detoxify_toxonly`: maximum over the named toxicity head indices

## Strengths for this dissertation

- Exposes a richer output space than simple binary classifiers
- Allows direct study of how projection choice changes downstream conclusions
- Useful for examining whether "toxicity" should be treated as one head or a broader union of harmful dimensions

## Limitations and risks

- Binary evaluation depends on the projection rule, so results are not interpretable without that methodological detail.
- Multi-label outputs may encode dimensions that do not align neatly with the label semantics of every evaluation dataset.
- The repository's fallback logic for positive-label name resolution should be documented whenever `indices` projection is used, because it relies on model label metadata.

## License

The current Hugging Face model card for `unitary/unbiased-toxic-roberta` should be treated as the authoritative source for license terms for this specific release.

## Citation

Cite the exact Hugging Face model ID used in the experiments:

`unitary/unbiased-toxic-roberta`
