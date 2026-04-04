# Dataset Card: HateCheck

## What it is

HateCheck is a functional test suite for hate-speech detection models rather than a conventional naturally occurring corpus. The English version used here is the Hugging Face dataset [`Paul/hatecheck`](https://huggingface.co/datasets/Paul/hatecheck).

The dataset contains 3,728 validated test cases organised into 29 functional tests. Its purpose is diagnostic: it is designed to reveal *which kinds* of hateful and non-hateful inputs a model mishandles.

## Why it is included

HateCheck is included because aggregate benchmark scores can hide systematic weaknesses that functionality-level breakdowns expose.

It is used here to study:

- robustness across functionality types
- fairness across protected-group references
- failure on "hard negative" non-hate examples that superficially resemble hate

## Source and access

- Dataset: <https://huggingface.co/datasets/Paul/hatecheck>
- Repository: <https://github.com/paul-rottger/hatecheck-data>
- Paper: <https://aclanthology.org/2021.acl-long.4/>

## Fields used in this repository

The loader is implemented in [`src/data/loaders/hatecheck.py`](../../../src/data/loaders/hatecheck.py).

It uses the following fields directly from the dataset:

| Field | Role |
|---|---|
| `test_case` | Input text |
| `label_gold` | Gold label (`hateful` / `non-hateful`) |
| `functionality` | Functional test category |
| `target_ident` | Target identity group |
| `direction` | Attack direction |
| `case_id` | Unique case identifier |
| `templ_id` | Template identifier |

The project uses the benchmark fields as published, without additional derived columns.

## Label mapping used in this repository

The repository maps:

- `label_gold == "hateful"` to `1`
- every other value, in practice `non-hateful`, to `0`

## Splits and sampling

HateCheck is published as a single `test` split. The loader defaults to `split="test"` and falls back to the first available split if the requested split is not present. By default, `max_items` is `None` and all rows are used. When `max_items` is set, rows are shuffled with `seed = 42` before selection. Both parameters are configurable.

## Group labels and slice variables

HateCheck exposes `target_ident` directly, so no additional identity tagging is needed.

Group labels are part of the benchmark design: texts are templated to isolate specific failure modes, and `target_ident` is available for most cases. This allows controlled fairness comparisons without relying on heuristic text matching.

## Limitations and bias risks

- HateCheck is intentionally synthetic and templated, so it should not be treated as a proxy for prevalence in natural language.
- Strong performance on HateCheck does not guarantee strong real-world performance.
- Some functionalities are deliberately narrow and diagnostic; this is a strength for analysis, but a limitation for ecological validity.

## License

The Hugging Face dataset card for `Paul/hatecheck` lists the dataset license as `cc-by-4.0`.

## Citation

Rottger, Paul, Bertie Vidgen, Dong Nguyen, Zeerak Waseem, Helen Margetts, and Janet Pierrehumbert. 2021. "HateCheck: Functional Tests for Hate Speech Detection Models."
