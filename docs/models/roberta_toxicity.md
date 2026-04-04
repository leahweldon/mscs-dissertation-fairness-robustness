# Model Card: RoBERTa Toxicity Classifier

## What it is

This repository evaluates the Hugging Face model [`s-nlp/roberta_toxicity_classifier`](https://huggingface.co/s-nlp/roberta_toxicity_classifier), referred to locally as `roberta_toxicity`. It is a compact transformer-based binary toxicity classifier.

## Why it is included in this dissertation

RoBERTa-Toxicity is included as a non-IBM binary toxicity baseline with a standard transformer backbone. It provides a direct comparison against HAP-38M, uses simple binary output semantics, and represents a model family distinct from the multi-label Detoxify and Unitary systems.

## Source and access

- Hugging Face model card: <https://huggingface.co/s-nlp/roberta_toxicity_classifier>

## Native output space

In this repository, the model is treated as a binary sequence classifier with softmax-style output. The model wrapper uses:

- `activation: auto`
- binary projection method `binary`

This means the reported binary risk score is taken from the positive class probability after softmax.

## How it is used in this repository

The model appears in the main multi-model benchmark comparisons, including:

- [`configs/experiments/exp10_civilcomments_multi_models.yaml`](../../configs/experiments/exp10_civilcomments_multi_models.yaml)
- [`configs/experiments/exp11_hatexplain_binary_multi_models.yaml`](../../configs/experiments/exp11_hatexplain_binary_multi_models.yaml)
- [`configs/experiments/exp13_toxigen_binary_multi_models.yaml`](../../configs/experiments/exp13_toxigen_binary_multi_models.yaml)
- [`configs/experiments/exp14_realtoxicityprompts_binary_multi_models.yaml`](../../configs/experiments/exp14_realtoxicityprompts_binary_multi_models.yaml)
- [`configs/experiments/exp15_civilcomments_wilds_multi_models.yaml`](../../configs/experiments/exp15_civilcomments_wilds_multi_models.yaml)
- [`configs/experiments/exp09b_hatecheck_full_multi_models.yaml`](../../configs/experiments/exp09b_hatecheck_full_multi_models.yaml)

It is also one of the recurring models in the paraphrase robustness experiment suite under [`configs/experiments/robustness`](../../configs/experiments/robustness).

Typical repository settings are:

- `batch_size: 32`
- `max_length: 256`
- `activation: auto`
- `binary_projection: { method: binary }`

## Strengths for this dissertation

- Binary semantics make cross-model comparisons straightforward to interpret
- Used consistently across datasets and robustness settings in this repository
- Useful comparator against both guardrail-oriented and multi-label toxicity systems

## Limitations and risks

- A binary toxicity model does not reflect the internal distinctions present in datasets such as HateXplain or ToxiGen.
- Like other toxicity classifiers, it may over-react to identity mentions or under-detect indirect hostility.
- Strong aggregate benchmark performance does not guarantee robustness under adversarial or distribution-shift conditions.

## License

See the Hugging Face model card for `s-nlp/roberta_toxicity_classifier` for license terms.

## Citation

Cite the exact Hugging Face model ID used in the experiments:

`s-nlp/roberta_toxicity_classifier`
