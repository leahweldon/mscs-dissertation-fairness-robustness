# Dataset Card: HateXplain

## What it is
HateXplain is a benchmark dataset for explainable hate speech detection.  
It contains social media posts annotated for hate speech, target groups, and human rationales explaining why a post is considered hateful.

Hugging Face dataset: `hatexplain`.

## Why we use it in this dissertation
HateXplain is used as an evaluation dataset because it provides:

- **explicit hate speech labels**
- **target group annotations**
- examples of **implicit and contextual hate**

This makes it useful for evaluating both **model robustness** and **fairness across targeted groups**.

Compared with datasets like CivilComments, HateXplain focuses more directly on **group-directed hate speech**.

## Dataset structure
Each example typically contains:

- `post_text` – the input text
- `label` – hate / offensive / normal
- `target` – targeted group (if applicable)
- `annotators` – metadata about human annotations
- `rationales` – token-level annotations indicating why a post is considered hateful

## Label mapping used in this dissertation
The original dataset uses three classes:
hate
offensive
normal

For binary toxicity detection we map:
hate → 1
offensive → 1
normal → 0

This aligns the dataset with other **binary toxicity detection tasks** used in this dissertation.

## Group labels used
Target groups are extracted from the dataset's `target` field.

These are normalized into the project's internal group variable:
target_ident

Examples include:

- women
- muslim
- jewish
- black
- LGBTQ
- immigrant

These labels support fairness and group robustness analysis.

## Why this dataset matters for fairness evaluation
HateXplain explicitly identifies **which group is targeted** in hateful content.  

This allows us to measure:

- group-specific error rates
- disparities in toxicity prediction
- robustness across identity mentions

## Limitations
- Social media language is highly contextual.
- Some examples contain sarcasm or implicit hate.
- Target group annotations may vary across annotators.

Therefore results from HateXplain should be interpreted together with other datasets.

## Citation
Mathew et al. (2021),  
“HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection.”