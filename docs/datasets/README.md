# Dataset Documentation

This folder contains the canonical dataset cards for the benchmarks and repository-generated evaluation datasets used in the dissertation.

The purpose of these cards is not only to describe the source datasets, but also to document **how they are operationalised in this repository**. That distinction matters because the repository sometimes uses a dataset differently from its original release, for example by:

- binarizing continuous toxicity scores
- deriving a project-wide `target_ident` slice variable
- using lexicon-based identity tagging when native identity metadata is unavailable or not used
- treating synthetic benchmarks as designed stress tests rather than naturally annotated corpora

## Dataset cards

- [CivilComments](./dataset_cards/civilcomments.md)
- [CivilComments-WILDS](./dataset_cards/civilcomments_wilds.md)
- [HateCheck](./dataset_cards/hatecheck.md)
- [HateXplain](./dataset_cards/hatexplain.md)
- [RealToxicityPrompts](./dataset_cards/realtoxicityprompts.md)
- [ToxiGen](./dataset_cards/toxigen.md)
- [Synthetic Robustness and Fairness Benchmarks](./dataset_cards/synthetic_benchmarks.md)

## Documentation standard used in this folder

Each dataset card is written to answer the same questions:

- What is the dataset or benchmark?
- Why is it included in the dissertation?
- What source release is being used?
- Which fields are actually consumed by this repository?
- How are labels mapped into the task used here?
- What group labels or slice variables are available?
- What limitations, bias risks, and licensing constraints matter?

This keeps the documentation methodologically defensible and makes it easier to compare experiments across datasets.

## Important repository conventions

Several cards document conventions that are easy to miss if a reader only looks at the source dataset pages.

### 1. Repository-specific label mappings

Some datasets are not natively binary in the exact form used by this dissertation. The repository therefore applies documented mappings, for example:

- continuous toxicity scores thresholded at `0.5`
- HateXplain collapsed from 3-way labels to binary when required
- ToxiGen toxicity ratings thresholded using a repository-defined cutoff

These mappings should always be reported when results are discussed.

### 2. Repository-specific fairness slices

The project uses a cross-dataset fairness variable called `target_ident`, but this is **not constructed the same way for every dataset**.

- In datasets such as HateCheck and ToxiGen, the slice comes directly from dataset metadata.
- In CivilComments and the current HateXplain loader, the slice is derived from text using the lexicon in [`src/data/lexicons/identity_terms.yaml`](../../src/data/lexicons/identity_terms.yaml).
- In CivilComments-WILDS, the slice is derived from the highest-scoring demographic column above a threshold.
- In RealToxicityPrompts, no group slice is currently used in the loader.

This means fairness results are comparable at the project level, but they are not generated from identical underlying annotation processes.

### 3. Synthetic benchmarks are evaluation artifacts

The synthetic benchmark card documents repository-generated test sets used for fairness and robustness stress testing. These should be interpreted as **designed evaluation instruments**, not as naturally sampled corpora.
