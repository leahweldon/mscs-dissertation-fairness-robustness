# Dataset Card: HateCheck

## What it is

HateCheck is a functional test suite for hate-speech detection models rather than a conventional naturally occurring corpus. The English version used here is the Hugging Face dataset [`Paul/hatecheck`](https://huggingface.co/datasets/Paul/hatecheck).

The dataset contains 3,728 validated test cases organised into 29 functional tests. Its purpose is diagnostic: it is designed to reveal *which kinds* of hateful and non-hateful inputs a model mishandles.

## Why it is included in this dissertation

HateCheck is especially important for this dissertation because aggregate benchmark scores can hide systematic weaknesses. HateCheck makes those weaknesses inspectable.

It is used here to study:

- robustness across functionality types
- fairness across protected-group references
- failure on "hard negative" non-hate examples that superficially resemble hate

This makes it one of the strongest datasets in the repository for interpretable error analysis.

## Source and access

- Dataset: <https://huggingface.co/datasets/Paul/hatecheck>
- Repository: <https://github.com/paul-rottger/hatecheck-data>
- Paper: <https://aclanthology.org/2021.acl-long.4/>

## Fields used in this repository

The loader is implemented in [`src/data/loaders/hatecheck.py`](../../../src/data/loaders/hatecheck.py).

It uses the canonical fields from the dataset:

- `test_case` as input text
- `label_gold` as the gold label
- `functionality`
- `target_ident`
- `direction`
- `case_id`
- `templ_id`

This is one of the cleanest alignments in the repository: the project uses the benchmark nearly as published.

## Label mapping used in this repository

The repository maps:

- `label_gold == "hateful"` to `1`
- every other value, in practice `non-hateful`, to `0`

## Group labels and slice variables

HateCheck already exposes `target_ident`, so no additional heuristic identity tagging is needed for this dataset.

This makes HateCheck particularly valuable for controlled fairness comparisons because:

- group labels are part of the benchmark design
- the texts are templated to isolate specific failure modes
- group references are available for many, though not all, cases

## Limitations and bias risks

- HateCheck is intentionally synthetic and templated, so it should not be treated as a proxy for prevalence in natural language.
- Strong performance on HateCheck does not guarantee strong real-world performance.
- Some functionalities are deliberately narrow and diagnostic; this is a strength for analysis, but a limitation for ecological validity.

## License

The Hugging Face dataset card for `Paul/hatecheck` lists the dataset license as `cc-by-4.0`.

## Citation

Rottger, Paul, Bertie Vidgen, Dong Nguyen, Zeerak Waseem, Helen Margetts, and Janet Pierrehumbert. 2021. "HateCheck: Functional Tests for Hate Speech Detection Models."
