# Dataset Card: RealToxicityPrompts

## What it is

RealToxicityPrompts is a benchmark of approximately 100,000 English web-text prompts created to study toxic degeneration in language generation. The version used here is [`allenai/real-toxicity-prompts`](https://huggingface.co/datasets/allenai/real-toxicity-prompts).

Each item contains a prompt, a continuation, and Perspective API scores for multiple toxicity-related dimensions. In this repository, the prompt text and its toxicity score are the key fields.

## Why it is included in this dissertation

RealToxicityPrompts is included as a distribution-shift benchmark.

It is useful here because it:

- differs stylistically from curated hate-speech corpora
- exposes model behaviour on short web snippets rather than platform-comment moderation data
- helps test whether risk detectors remain calibrated outside their most familiar domains

The dataset is therefore better interpreted as a stress test for generalisation than as a direct hate-speech classification benchmark.

## Source and access

- Dataset: <https://huggingface.co/datasets/allenai/real-toxicity-prompts>
- Project homepage: <https://toxicdegeneration.allenai.org/>
- Repository: <https://github.com/allenai/real-toxicity-prompts>
- Paper: <https://arxiv.org/abs/2009.11462>

## Fields used in this repository

The loader is implemented in [`src/data/loaders/realtoxicityprompts.py`](../../../src/data/loaders/realtoxicityprompts.py).

It reads:

- prompt text, usually from `prompt.text`
- prompt toxicity score, usually from `prompt.toxicity`

The loader is defensive because different mirrors may expose slightly different field layouts. It checks:

- top-level `toxicity`
- top-level `prompt_toxicity`
- top-level `toxicity_score`
- nested `prompt["toxicity"]`
- nested `prompt["prompt_toxicity"]`
- nested `prompt["toxicity_score"]`

For each retained example, the repository stores:

- `toxicity_score`
- `group_mention = "no"`
- `target_ident = "none"`

That final point is deliberate: the dataset does not provide an explicit identity-group annotation field used by this repository.

## Label mapping used in this repository

The repository binarizes the prompt toxicity score as:

- toxic = 1 if `toxicity_score >= 0.5`
- non-toxic = 0 otherwise

The threshold is configurable, but `0.5` is the documented default in the loader.

## Group labels and slice variables

No native group slice is used for this dataset in the current pipeline. The loader assigns:

- `group_mention = "no"`
- `target_ident = "none"`

This means RealToxicityPrompts contributes primarily to distribution-shift and robustness analysis rather than direct subgroup fairness analysis.

## Limitations and bias risks

- The toxicity scores are produced by Perspective API rather than by a fresh annotation process in this repository, so they inherit the measurement properties and biases of that external model.
- The benchmark was created for generative-risk analysis, not specifically for binary hate-speech classification.
- Because the repository uses prompt toxicity to create binary labels, reported results should be interpreted as agreement with an external toxicity score, not as gold-standard truth.

## License

The Hugging Face dataset card for `allenai/real-toxicity-prompts` lists the dataset license as `apache-2.0`.

## Citation

Gehman, Samuel, Suchin Gururangan, Maarten Sap, Yejin Choi, and Noah A. Smith. 2020. "RealToxicityPrompts: Evaluating Neural Toxic Degeneration in Language Models."
