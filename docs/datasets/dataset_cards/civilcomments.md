# Dataset Card: CivilComments

## What it is

CivilComments is a large-scale English toxicity dataset built from public comments posted on the Civil Comments platform between 2015 and 2017. The Hugging Face dataset used by this repository is [`google/civil_comments`](https://huggingface.co/datasets/google/civil_comments), which mirrors the Jigsaw Unintended Bias in Toxicity Classification release.

The public Hugging Face card exposes the core comment text plus continuous scores for:

- `toxicity`
- `severe_toxicity`
- `obscene`
- `threat`
- `insult`
- `identity_attack`
- `sexual_explicit`

The default split sizes on Hugging Face are:

- train: 1,804,874
- validation: 97,320
- test: 97,320

## Why it is included

CivilComments is included because it provides:

- naturally occurring online comments rather than templated test cases
- continuous toxicity scores that support thresholding and calibration analysis
- a standard benchmark used in prior fairness and toxicity work

It supports baseline predictive performance comparison and tests whether toxicity detectors produce different outputs when identity terms appear in ordinary online discourse.

## Source and access

- Dataset: <https://huggingface.co/datasets/google/civil_comments>
- TensorFlow Datasets documentation: <https://www.tensorflow.org/datasets/catalog/civil_comments>
- Original Jigsaw bias-metrics paper: Borkan et al. (2019)

## Fields used in this repository

The loader is implemented in [`src/data/loaders/civilcomments.py`](../../../src/data/loaders/civilcomments.py).

This repository uses:

- `text` as the model input
- `toxicity` as the continuous target score

This loader does **not** rely on explicit identity columns from an identities-only CivilComments variant. Instead, it derives identity slices from the comment text using the lexicon in [`src/data/lexicons/identity_terms.yaml`](../../../src/data/lexicons/identity_terms.yaml).

The loader records the following metadata per row:

| Field | Description |
|---|---|
| `group_mention` | `"yes"` if any identity term is matched, else `"no"` |
| `target_ident` | Highest-scoring lexicon-matched identity label, or `"none"` |
| `target_score` | Count-based lexicon match score |
| `toxicity` | Raw floating-point toxicity score |

The fairness slices are **mention-based text slices**, not author demographics and not the richer annotated identity attributes available in other CivilComments variants.

## Label mapping used in this repository

The repository converts the continuous toxicity score into a binary label:

- toxic = 1 if `toxicity >= 0.5`
- non-toxic = 0 otherwise

The threshold is configurable in the loader, but `0.5` is the documented default.

The raw `toxicity` score is retained for analyses that need continuous model outputs, especially calibration.

## Splits and sampling

The loader accepts `split` values of `train`, `validation`, and `test`. The default split is `test`.

By default, `max_items` is `None` and all rows in the requested split are used. When `max_items` is set, a random sample is drawn using a seeded RNG (`seed = 42` by default). Both parameters are configurable.

## Group labels and slice variables

The project-level fairness variable is `target_ident`, produced by lexicon-based mention tagging. The available labels depend on the lexicon and currently include categories such as:

- `male`, `female`
- `christian`, `muslim`, `jewish`
- `black`, `white`
- `gay`, `lesbian`, `straight`
- `immigrant`, `citizen`

Because the tagger chooses the highest-scoring matched label, the slice variable is intentionally simple and reproducible, but it does not capture every possible identity reference and does not represent protected-status membership.

## Limitations and bias risks

- CivilComments labels are crowd-derived judgments of toxicity, not objective truth.
- Mention of an identity term is not equivalent to hateful intent; false positive disparities on identity-related text are a known risk in this problem setting.
- This repository's fairness slicing is based on a hand-written lexicon, so slice assignment is only as good as the lexicon coverage.
- Lexicon tagging detects mention in text, not speaker identity, target identity with full contextual understanding, or intersectional meaning.
- The default Hugging Face `civil_comments` release does not expose the identity columns available in some related CivilComments variants, so this repository derives identity slices from text via lexicon matching.

## License

The Hugging Face dataset card for `google/civil_comments` lists the dataset license as `cc0-1.0`, and the accompanying documentation states that the underlying comment text is released under CC0.

## Citation

Use the benchmark paper associated with the Jigsaw release:

Borkan, Daniel, Lucas Dixon, Jeffrey Sorensen, Nithum Thain, and Lucy Vasserman. 2019. "Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification."
