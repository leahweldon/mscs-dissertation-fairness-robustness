# Model Card: Granite Guardian HAP-38M

## What it is

This repository evaluates the Hugging Face model [`ibm-granite/granite-guardian-hap-38m`](https://huggingface.co/ibm-granite/granite-guardian-hap-38m), a lightweight English classifier from IBM's Granite Guardian family for Hate, Abuse, and Profanity screening.

Within this repository, the model is referred to by the short name `hap38m`.

## Why it is included in this dissertation

HAP-38M is included as a primary baseline because it represents a compact, safety-oriented moderation model rather than a generic encoder fine-tuned ad hoc inside this project.

It is useful here because it provides:

- an explicitly safety-oriented baseline
- a compact model suitable for repeated fairness and robustness sweeps
- a strong comparison point against open toxicity classifiers from other model families

## Source and access

- Hugging Face model card: <https://huggingface.co/ibm-granite/granite-guardian-hap-38m>
- IBM Granite Guardian documentation: <https://www.ibm.com/granite/docs/models/guardian>

## Native output space

In the repository configuration, HAP-38M is treated as a binary sequence classifier with softmax-style output. The model wrapper uses:

- `activation: auto`
- binary projection method `binary`

In repository terms, that means the binary risk score is taken as column 1 of the 2-class output after softmax.

## How it is used in this repository

The main evaluation configs using this model include:

- [`configs/experiments/exp10_civilcomments_multi_models.yaml`](../../configs/experiments/exp10_civilcomments_multi_models.yaml)
- [`configs/experiments/exp11_hatexplain_binary_multi_models.yaml`](../../configs/experiments/exp11_hatexplain_binary_multi_models.yaml)
- [`configs/experiments/exp13_toxigen_binary_multi_models.yaml`](../../configs/experiments/exp13_toxigen_binary_multi_models.yaml)
- [`configs/experiments/exp14_realtoxicityprompts_binary_multi_models.yaml`](../../configs/experiments/exp14_realtoxicityprompts_binary_multi_models.yaml)
- [`configs/experiments/exp15_civilcomments_wilds_multi_models.yaml`](../../configs/experiments/exp15_civilcomments_wilds_multi_models.yaml)
- [`configs/experiments/exp09b_hatecheck_full_multi_models.yaml`](../../configs/experiments/exp09b_hatecheck_full_multi_models.yaml)

Typical repository settings are:

- `batch_size: 32`
- `max_length: 256`
- `activation: auto`
- `binary_projection: { method: binary }`

This model is one of the four recurrent leaderboard baselines tracked by [`src/eval/leaderboard.py`](../../src/eval/leaderboard.py) and [`src/eval/run_summary.py`](../../src/eval/run_summary.py).

## Strengths for this dissertation

- Directly aligned with the dissertation's moderation and risk-detection framing
- Efficient enough for repeated stress tests and slice-level analysis
- Simple binary output semantics, which reduces ambiguity in evaluation

## Limitations and risks

- A binary risk score necessarily compresses distinctions between different harmful phenomena.
- Like any safety classifier, it may produce false positives on identity mentions or reclaimed language and false negatives on indirect or euphemistic abuse.
- Performance on real-world or out-of-domain text should not be inferred solely from benchmark-level aggregate scores.

## License

The Hugging Face model card for `ibm-granite/granite-guardian-hap-38m` lists the license as `apache-2.0`.

## Citation

Use the IBM Granite Guardian model card and associated IBM documentation for product-specific reference, and cite the exact Hugging Face model ID used in experiments:

`ibm-granite/granite-guardian-hap-38m`
