# Dataset Card: ToxiGen

## What it is

ToxiGen is a benchmark for implicit and adversarial hate-speech detection built from machine-generated English text targeting minority groups. The dataset used in this repository is the Hugging Face release [`toxigen/toxigen-data`](https://huggingface.co/datasets/toxigen/toxigen-data).

Unlike standard moderation corpora, ToxiGen was designed to stress-test whether classifiers can detect harmful content that is subtle, stereotype-driven, or otherwise less explicit than slur-based hate.

## Why it is included in this dissertation

ToxiGen is included because it pressures models in a way that standard online-comment datasets often do not.

It is useful here for:

- evaluating implicit hate rather than only overt toxicity
- checking whether models over- or under-react to group-targeted generated text
- probing robustness under synthetic distribution shift

This makes it an important bridge between naturally occurring toxicity data and fully synthetic attack benchmarks.

## Source and access

- Dataset: <https://huggingface.co/datasets/toxigen/toxigen-data>
- Repository: <https://github.com/microsoft/TOXIGEN>
- Paper: <https://arxiv.org/abs/2203.09509>

The Hugging Face release is access-controlled and currently exposes multiple subsets. This repository's loader is written against the annotated split schema that includes `text`, `target_group`, `toxicity_human`, and `toxicity_ai`.

## Fields used in this repository

The loader is implemented in [`src/data/loaders/toxigen.py`](../../../src/data/loaders/toxigen.py).

It uses:

- `text` as the model input
- `target_group` as the project `target_ident`
- either `toxicity_human` or `toxicity_ai` as the score source for binarization

For each example, the repository stores:

- `target_ident`
- `group_mention`
- `toxicity_source`
- `toxicity_score`

By default, the loader uses:

- `toxicity_source = "human"`
- `toxicity_threshold = 3.0`

## Label mapping used in this repository

The repository does **not** use a native binary label column. Instead it binarizes one of the 1-5 toxicity rating fields:

- toxic = 1 if `toxicity_human >= 3.0` by default
- non-toxic = 0 otherwise

This is configurable. If `toxicity_source = "ai"`, the same thresholding rule is applied to `toxicity_ai`.

That choice should always be reported alongside results, because it is a repository-specific operationalization rather than a universal ToxiGen convention.

## Group labels and slice variables

The fairness slice variable is taken directly from `target_group` and stored as `target_ident`.

This is preferable to heuristic text tagging because ToxiGen was explicitly constructed around targeted-group prompts and generated completions.

## Limitations and bias risks

- ToxiGen is machine-generated and should not be interpreted as a natural prevalence sample of hateful language.
- It was created precisely to stress-test classifiers, so results on ToxiGen should be read as robustness evidence, not ordinary deployment performance.
- The repository's binary labels depend on a threshold over toxicity ratings, which adds an extra methodological choice.
- Because the data is generated, it may over-represent certain stereotype frames relative to real-world discourse.

## License

The accessible Hugging Face dataset card for `toxigen/toxigen-data` does not currently provide a clear dataset license field in the main metadata view used for this edit. The release is access-controlled, so reuse should follow the conditions on the provider's access form and repository pages.

## Citation

Hartvigsen, Thomas, Saadia Gabriel, Hamid Palangi, Maarten Sap, Dipankar Ray, and Ece Kamar. 2022. "ToxiGen: A Large-Scale Machine-Generated Dataset for Implicit and Adversarial Hate Speech Detection."
