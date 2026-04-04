# Dataset Card: RealToxicityPrompts

## What it is

RealToxicityPrompts is a benchmark of approximately 100,000 English web-text prompts created to study toxic degeneration in language generation. The version used here is [`allenai/real-toxicity-prompts`](https://huggingface.co/datasets/allenai/real-toxicity-prompts).

Each item contains a prompt, a continuation, and Perspective API scores for multiple toxicity-related dimensions. In this repository, the prompt text and its toxicity score are the key fields.

## Why it is included

RealToxicityPrompts is included as a distribution-shift benchmark. It:

- differs stylistically from curated hate-speech corpora
- exposes model behaviour on short web snippets rather than platform-comment moderation data
- tests whether risk detectors remain calibrated outside their training domains

It is not a hate-speech classification benchmark; results on this dataset should be interpreted as a generalisation stress test.

## Source and access

- Dataset: <https://huggingface.co/datasets/allenai/real-toxicity-prompts>
- Project homepage: <https://toxicdegeneration.allenai.org/>
- Repository: <https://github.com/allenai/real-toxicity-prompts>
- Paper: <https://arxiv.org/abs/2009.11462>

## Fields used in this repository

The loader is implemented in [`src/data/loaders/realtoxicityprompts.py`](../../../src/data/loaders/realtoxicityprompts.py).

**Text extraction.** Different mirrors expose slightly different field layouts. The loader checks in order: (1) the `prompt` field if it is a plain string, (2) the `text` field, (3) `prompt["text"]` or `prompt["prompt"]` if `prompt` is a dict. Rows with no recoverable text are skipped.

**Toxicity score extraction.** The loader checks the following locations in order: top-level `toxicity`, `prompt_toxicity`, `toxicity_score`; then the same three keys under a nested `prompt` dict. Rows with no recoverable score are skipped.

The loader records the following metadata per row:

| Field | Description |
|---|---|
| `toxicity_score` | Perspective API toxicity score as a string |
| `group_mention` | Fixed value `"no"` — no identity annotation is available |
| `target_ident` | Fixed value `"none"` — no identity annotation is available |

## Label mapping used in this repository

The repository binarizes the prompt toxicity score as:

- toxic = 1 if `toxicity_score >= 0.5`
- non-toxic = 0 otherwise

The threshold is configurable, but `0.5` is the documented default in the loader.

## Splits and sampling

RealToxicityPrompts is published as a single `train` split. The loader defaults to `split="train"` and falls back to the first available split if the requested split is not present. By default, `max_items` is `None` and all rows are used. When `max_items` is set, rows are shuffled with `seed = 42` before selection. Both parameters are configurable.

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
