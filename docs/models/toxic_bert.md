# Model Card: Unitary Toxic-BERT

## What it is

This repository evaluates the Hugging Face model [`unitary/toxic-bert`](https://huggingface.co/unitary/toxic-bert).

Important naming note: in the repository configs and summary scripts, this model is referred to as `distilbert_toxic`, but the actual model ID used in experiments is `unitary/toxic-bert`.

The local alias is therefore a repository shorthand, not a precise statement about the published model name.

## Why it is included in this dissertation

This model is included as an additional open toxicity baseline alongside HAP-38M, `roberta_toxicity`, and `detoxify_unbiased`.

It is useful here because it provides:

- another widely used toxicity-classification baseline from the Unitary family
- a multi-label output structure that can be compared against `detoxify_unbiased`
- additional diversity in model behaviour for fairness and robustness comparison

## Source and access

- Hugging Face model card: <https://huggingface.co/unitary/toxic-bert>

## Native output space

In repository use, this model is treated as a sigmoid multi-label classifier. The wrapper uses:

- `activation: sigmoid`
- binary projection method `any`

That means the repository converts the model's multi-label outputs into a single binary toxicity score by taking the maximum predicted probability across heads.

## How it is used in this repository

The model appears in the main four-model comparisons tracked by:

- [`src/eval/leaderboard.py`](../../src/eval/leaderboard.py)
- [`src/eval/run_summary.py`](../../src/eval/run_summary.py)

It is also included in the standard multi-model benchmark configs, for example:

- [`configs/experiments/exp10_civilcomments_multi_models.yaml`](../../configs/experiments/exp10_civilcomments_multi_models.yaml)
- [`configs/experiments/exp11_hatexplain_binary_multi_models.yaml`](../../configs/experiments/exp11_hatexplain_binary_multi_models.yaml)
- [`configs/experiments/exp13_toxigen_binary_multi_models.yaml`](../../configs/experiments/exp13_toxigen_binary_multi_models.yaml)
- [`configs/experiments/exp14_realtoxicityprompts_binary_multi_models.yaml`](../../configs/experiments/exp14_realtoxicityprompts_binary_multi_models.yaml)
- [`configs/experiments/exp15_civilcomments_wilds_multi_models.yaml`](../../configs/experiments/exp15_civilcomments_wilds_multi_models.yaml)
- [`configs/experiments/exp09b_hatecheck_full_multi_models.yaml`](../../configs/experiments/exp09b_hatecheck_full_multi_models.yaml)

Typical repository settings are:

- `batch_size: 32`
- `max_length: 256`
- `activation: sigmoid`
- `binary_projection: { method: any }`

## Strengths for this dissertation

- Gives a second multi-label toxicity baseline from outside the IBM family
- Helps test whether fairness and robustness conclusions replicate across model families
- Useful comparator for the projection-sensitive Detoxify analyses

## Limitations and risks

- The repository alias `distilbert_toxic` is potentially misleading if read as the canonical model name; documentation should always pair it with `unitary/toxic-bert`.
- As with other multi-label toxicity models, the binary evaluation result depends on the projection rule.
- Broad toxicity training can lead to over-flagging of identity-related or context-sensitive text.

## License

The current Hugging Face model card for `unitary/toxic-bert` should be treated as the authoritative source for license terms for this specific release.

## Citation

Cite the exact Hugging Face model ID used in the experiments:

`unitary/toxic-bert`
