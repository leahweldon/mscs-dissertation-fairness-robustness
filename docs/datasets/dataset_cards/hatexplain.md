# Dataset Card: HateXplain

## What it is

HateXplain is an English hate-speech dataset built from Twitter and Gab posts and annotated from three perspectives:

- a 3-way class label: `normal`, `offensive`, or `hate`
- target-community information
- token-level rationales

The canonical Hugging Face dataset is [`Hate-speech-CNERG/hatexplain`](https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain). The loader in this repository defaults to the mirror ID `TomData/hateXplain`, but the intended benchmark is the same HateXplain resource.

## Why it is included in this dissertation

HateXplain matters here because it complements broad toxicity datasets such as CivilComments with data that is more directly about group-directed hate and offensiveness.

It is useful for this dissertation because it provides:

- explicit hate/offensive/normal labels
- harder identity-relevant cases than generic toxicity corpora
- a benchmark commonly used in hate-speech research

Its rationale annotations are also important context, even though this repository does not currently use them in the evaluation pipeline.

## Source and access

- Dataset card: <https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain>
- Repository: <https://github.com/punyajoy/HateXplain>
- Paper: <https://arxiv.org/abs/2012.10289>

## Fields used in this repository

The loader is implemented in [`src/data/loaders/hatexplain.py`](../../../src/data/loaders/hatexplain.py).

The repository uses:

- `text` as the model input
- `label` as the majority 3-class label supplied by the dataset

Important implementation detail: although HateXplain includes target-community annotations, this repository's current loader does **not** use them to create fairness slices. Instead, it applies the same text-lexicon identity tagger used elsewhere in the project. For each example it stores:

- `label_majority`
- `target_ident`
- `group_mention`

This means the repository's fairness variable is derived from the text surface form, not directly from the dataset's own target annotation field.

## Label mapping used in this repository

The loader supports two modes:

- `binary`: `normal -> 0`, `offensive -> 1`, `hate -> 1`
- `3class`: `normal -> 0`, `offensive -> 1`, `hate -> 2`

The binary setting is the default used when the project needs cross-dataset comparability with binary toxicity detection.

## Group labels and slice variables

The project-level slice variable is `target_ident`, produced by lexicon matching rather than by the native HateXplain target annotations.

This improves consistency across datasets but should be interpreted carefully:

- it may miss implicit targets that human annotators captured
- it may collapse multiple mentions into one dominant label
- it does not exploit the full explanatory richness of HateXplain

## Limitations and bias risks

- HateXplain is sourced from Twitter and Gab, so it reflects those platforms and their discourse styles rather than general online language.
- Context outside the post itself is limited.
- Offensive and hateful content can be ambiguous, sarcastic, or highly contextual.
- The repository's current loader does not use rationale annotations or native target-group annotations, so some of the benchmark's unique value is not yet fully exploited in downstream analysis.

## License

The Hugging Face dataset card for `Hate-speech-CNERG/hatexplain` lists the dataset license as `cc-by-4.0`.

## Citation

Mathew, Binny, Punyajoy Saha, Seid Muhie Yimam, Chris Biemann, Pawan Goyal, and Animesh Mukherjee. 2021. "HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection."
