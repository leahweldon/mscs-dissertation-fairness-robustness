# Model Card: RoBERTa Toxicity Classifier

## What it is

This repository evaluates the Hugging Face model [`s-nlp/roberta_toxicity_classifier`](https://huggingface.co/s-nlp/roberta_toxicity_classifier), referred to locally as `roberta_toxicity`.

It is used as a compact transformer baseline for toxicity classification and robustness comparison.

## Why it is included in this dissertation

The model is included because it gives the dissertation a non-IBM binary toxicity baseline with a standard transformer backbone and straightforward output semantics.

It is useful here because it provides:

- a direct comparison against HAP-38M
- a binary classifier with simple evaluation logic
- a model family distinct from the multi-label Detoxify/Unitary systems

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

- Straightforward binary semantics, which make comparisons easy to interpret
- Repeated use across datasets and robustness settings in this repository
- Useful comparator against both guardrail-oriented and multi-label toxicity systems

## Limitations and risks

- A binary toxicity model may not reflect the internal distinctions present in datasets such as HateXplain or ToxiGen.
- Like other toxicity classifiers, it may over-react to identity mentions or under-detect indirect hostility.
- A good aggregate benchmark score does not guarantee robustness under adversarial or distribution-shift conditions.
- If the Hugging Face loader emits warnings about unused pooler weights during initialization, that is expected for many sequence-classification checkpoints and does not by itself invalidate evaluation.

## License

The current Hugging Face model card for `s-nlp/roberta_toxicity_classifier` should be treated as the authoritative source for license terms for this specific release.

## Citation

Cite the exact Hugging Face model ID used in the experiments:

`s-nlp/roberta_toxicity_classifier`
