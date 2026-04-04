# Dataset Card: HateXplain

## What it is

HateXplain is an English hate-speech dataset built from Twitter and Gab posts and annotated from three perspectives:

- a 3-way class label: `normal`, `offensive`, or `hate`
- target-community information
- token-level rationales

The canonical Hugging Face dataset is [`Hate-speech-CNERG/hatexplain`](https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain). The loader in this repository defaults to the mirror ID `TomData/hateXplain`, but the intended benchmark is the same HateXplain resource.

## Why it is included

HateXplain complements broad toxicity datasets such as CivilComments with data that is more directly about group-directed hate and offensiveness. It provides:

- explicit hate/offensive/normal labels
- harder identity-relevant cases than generic toxicity corpora
- a benchmark commonly used in hate-speech research

The rationale annotations are not currently used in the evaluation pipeline.

## Source and access

- Dataset card: <https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain>
- Repository: <https://github.com/punyajoy/HateXplain>
- Paper: <https://arxiv.org/abs/2012.10289>

## Fields used in this repository

The loader is implemented in [`src/data/loaders/hatexplain.py`](../../../src/data/loaders/hatexplain.py).

The following fields are read from the dataset:

| Field | Role |
|---|---|
| `text` | Input text |
| `label` | Majority label integer (0 = normal, 1 = offensive, 2 = hate) |

Although HateXplain includes target-community annotations, the loader does **not** use them to create fairness slices. Instead, it applies the same text-lexicon identity tagger used elsewhere in the project. The fairness variable is therefore derived from the text surface form, not from the dataset's own target annotation field.

The loader records the following metadata per row:

| Field | Description |
|---|---|
| `label_majority` | Raw majority label integer, stored as a string |
| `target_ident` | Lexicon-derived identity label, or `"none"` |
| `group_mention` | `"yes"` if any identity term is matched, else `"no"` |

Note: this loader does not produce a `target_score` field.

## Label mapping used in this repository

The loader supports two modes:

- `binary`: `normal -> 0`, `offensive -> 1`, `hate -> 1`
- `3class`: `normal -> 0`, `offensive -> 1`, `hate -> 2`

The binary setting is the default used for cross-dataset comparability with binary toxicity detection.

## Splits and sampling

The loader accepts `split` values supported by the HuggingFace dataset (`train`, `validation`, `test`). The default split is `test`. By default, `max_items` is `None` and all rows are used. When `max_items` is set, rows are sampled without replacement using `seed = 42` by default. Both parameters are configurable.

## Group labels and slice variables

The project-level slice variable is `target_ident`, produced by lexicon matching rather than by the native HateXplain target annotations. This keeps the slicing rule consistent across datasets, but:

- it may miss implicit targets that human annotators captured
- it may collapse multiple mentions into one dominant label
- it does not use the native target-group annotations in HateXplain

## Limitations and bias risks

- HateXplain is sourced from Twitter and Gab, so it reflects those platforms and their discourse styles rather than general online language.
- Context outside the post itself is limited.
- Offensive and hateful content can be ambiguous, sarcastic, or highly contextual.
- The loader does not use rationale annotations or native target-group annotations; downstream analysis therefore does not reflect the full annotation depth of the benchmark.

## License

The Hugging Face dataset card for `Hate-speech-CNERG/hatexplain` lists the dataset license as `cc-by-4.0`.

## Citation

Mathew, Binny, Punyajoy Saha, Seid Muhie Yimam, Chris Biemann, Pawan Goyal, and Animesh Mukherjee. 2021. "HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection."
