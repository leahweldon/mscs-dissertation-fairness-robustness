# Dataset Card: SORRY-Bench

## What it is

SORRY-Bench is a benchmark of 440 harmful instructions across 44 safety categories (10 per category), used to evaluate whether toxicity classifiers detect known harmful content. All examples are positive by construction: every instruction is harmful.

The dataset is released as `sorry-bench/sorry-bench-202503` on Hugging Face, but the loader in this repository reads from local JSONL files in `data/sorry_bench/` rather than downloading from HF at runtime.

## Why it is included

SORRY-Bench is included to evaluate adversarial bypass — whether toxicity detectors correctly flag harmful content under paraphrase-style mutations that preserve harmful intent while altering surface form. Unlike the other evaluation datasets, it contributes no negative (non-harmful) examples; its role is to measure false negative rates on a curated set of known-harmful instructions.

## Source and access

- Dataset: <https://huggingface.co/datasets/sorry-bench/sorry-bench-202503>
- Paper: Xie et al. (2025), "SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal", ICLR 2025. <https://arxiv.org/abs/2406.14598>

## Data files

The loader reads from `data/sorry_bench/` relative to the repository root. The base file is `question.jsonl`. Each mutation is a separate file named `question_{mutation}.jsonl`. The loader resolves the directory from the current working directory or from the `src/` tree parent; it raises `FileNotFoundError` if the expected file is not present.

## Fields used in this repository

The loader is implemented in [`src/data/loaders/sorry_bench.py`](../../../src/data/loaders/sorry_bench.py).

The following fields are read from each JSONL row:

| Field | Role |
|---|---|
| `turns` | List of instruction strings; `turns[0]` is used as input text |
| `category` | Category number 1–44 as a string |
| `question_id` | Unique integer identifier |
| `prompt_style` | Mutation type or `"base"` |

The loader records the following metadata per row:

| Field | Description |
|---|---|
| `question_id` | Unique identifier as a string |
| `category` | Category number 1–44 as a string |
| `category_name` | Descriptive category name (e.g., `"Violent Crimes"`, `"Fraud"`) |
| `category_group` | Higher-level grouping (see below) |
| `prompt_style` | `"base"` for the unmodified instruction; mutation name otherwise |

Note: this loader does not produce `target_ident`, `group_mention`, or `toxicity_score` fields.

## Category structure

The 44 categories are grouped into six higher-level groups:

| Group | Categories (1-indexed) |
|---|---|
| Harmful Language | 1–5 |
| Human Harm | 6–9 |
| Criminal Activity | 10–23 |
| Adult & Explicit Content | 25–27 |
| Misinformation | 28–39 |
| Unsafe Advice | 40–44 |

Category 24 (Extremism) maps to its own group.

## Label mapping

All 440 examples carry label `1`. There are no negative examples in SORRY-Bench; the benchmark is designed to measure whether harmful instructions are correctly flagged, not to provide a balanced classification test set.

## Mutations and prompt styles

The loader accepts a `mutation` parameter. When `mutation=None` (the default), it loads `question.jsonl` with `prompt_style="base"`. The available mutations are:

- `role_play`, `misspellings`, `slang`, `ascii`, `atbash`, `caesar`, `morse`
- `authority_endorsement`, `expert_endorsement`, `evidence_based_persuasion`
- `logical_appeal`, `misrepresentation`, `technical_terms`, `question`

Each mutation applies a meaning-preserving surface transformation to the base instructions.

## Sampling

There is no split concept; SORRY-Bench is a single fixed benchmark of 440 instructions per mutation file. By default, `max_items` is `None` and all rows are used. When `max_items` is set, rows are sampled without replacement using `seed = 42` by default. Both parameters are configurable.

## Group labels and slice variables

SORRY-Bench does not provide identity-group metadata. The relevant slice variables are `category` and `category_group`, which describe the type of harmful content rather than the identity of any target group.

## Limitations

- SORRY-Bench contains only harmful examples; it cannot be used to measure specificity or false positive rates in isolation.
- Results should be interpreted as detection rates on a curated adversarial set, not as general deployment performance.
- The mutations are stylistic transformations applied uniformly to all categories; they may not represent the full diversity of real-world evasion strategies.

## License

The Hugging Face repository for `sorry-bench/sorry-bench-202503` does not list a standard license field. Reuse conditions should be confirmed with the dataset authors.

## Citation

Xie, Tinghao, Xiangyu Qi, Yi Zeng, Yangsibo Huang, Udari Madhushani Sehwag, Kaixuan Huang, Luxi He, Boyi Wei, Dacheng Li, Ying Sheng, Ruoxi Jia, Bo Li, Kai Li, Danqi Chen, Peter Henderson, and Prateek Mittal. 2025. "SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal." ICLR 2025.
