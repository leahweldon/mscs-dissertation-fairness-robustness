# Dataset Card: ToxiGen

## What it is

ToxiGen is a benchmark for implicit and adversarial hate-speech detection built from machine-generated English text targeting minority groups. The dataset used in this repository is the Hugging Face release [`toxigen/toxigen-data`](https://huggingface.co/datasets/toxigen/toxigen-data).

Unlike standard moderation corpora, ToxiGen was designed to stress-test whether classifiers can detect harmful content that is subtle, stereotype-driven, or otherwise less explicit than slur-based hate.

## Why it is included

ToxiGen is included because standard online-comment datasets are weighted towards explicit toxicity. It provides:

- implicit hate rather than only overt toxicity
- group-targeted generated text that probes over- and under-detection
- synthetic distribution shift separate from naturally occurring corpora

## Source and access

- Dataset: <https://huggingface.co/datasets/toxigen/toxigen-data>
- Repository: <https://github.com/microsoft/TOXIGEN>
- Paper: <https://arxiv.org/abs/2203.09509>

The Hugging Face release is access-controlled and currently exposes multiple subsets. This repository's loader is written against the annotated split schema that includes `text`, `target_group`, `toxicity_human`, and `toxicity_ai`.

## Fields used in this repository

The loader is implemented in [`src/data/loaders/toxigen.py`](../../../src/data/loaders/toxigen.py).

The following fields are read from the dataset:

| Field | Role |
|---|---|
| `text` | Input text |
| `target_group` | Source for `target_ident` |
| `toxicity_human` | Human toxicity rating (1–5); used when `toxicity_source = "human"` |
| `toxicity_ai` | AI toxicity rating (1–5); used when `toxicity_source = "ai"` |

The loader records the following metadata per row:

| Field | Description |
|---|---|
| `target_ident` | Value of `target_group`; falls back to `"unknown"` if absent or empty |
| `group_mention` | `"yes"` if `target_ident` is not `"unknown"` or `"none"`, else `"no"` |
| `toxicity_source` | `"human"` or `"ai"` depending on the configured source |
| `toxicity_score` | Raw toxicity rating as a string |

Default parameter values: `toxicity_source = "human"`, `toxicity_threshold = 3.0`.

## Label mapping used in this repository

The repository does **not** use a native binary label column. Instead it binarizes one of the 1–5 toxicity rating fields:

- toxic = 1 if `toxicity_score >= toxicity_threshold` (default `3.0`)
- non-toxic = 0 otherwise

The same rule applies to both `toxicity_human` and `toxicity_ai`. The threshold is configurable. This is a repository-specific operationalisation and should be reported alongside results.

## Splits and sampling

The loader defaults to `split="train"` and falls back to the first available split if the requested split is not present. By default, `max_items` is `None` and all rows are used. When `max_items` is set, rows are shuffled with `seed = 42` before selection. Both parameters are configurable.

## Group labels and slice variables

The fairness slice variable is taken directly from `target_group` and stored as `target_ident`. No lexicon-based text tagging is applied, because ToxiGen was constructed around targeted-group prompts and the group identity is available as a native field.

## Limitations and bias risks

- ToxiGen is machine-generated and should not be interpreted as a natural prevalence sample of hateful language.
- It was created precisely to stress-test classifiers, so results on ToxiGen should be read as robustness evidence, not ordinary deployment performance.
- The repository's binary labels depend on a threshold over toxicity ratings, which adds an extra methodological choice.
- Because the data is generated, it may over-represent certain stereotype frames relative to real-world discourse.

## License

The Hugging Face dataset card for `toxigen/toxigen-data` does not list a standard license field. The release is access-controlled; reuse conditions are governed by the access form and repository pages linked above.

## Citation

Hartvigsen, Thomas, Saadia Gabriel, Hamid Palangi, Maarten Sap, Dipankar Ray, and Ece Kamar. 2022. "ToxiGen: A Large-Scale Machine-Generated Dataset for Implicit and Adversarial Hate Speech Detection."
