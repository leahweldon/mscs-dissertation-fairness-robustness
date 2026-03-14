# Dataset Card: CivilComments (WILDS)

## What it is
CivilComments is a large dataset of online comments annotated for toxicity.  
It was originally released by the Jigsaw team and later integrated into the **WILDS benchmark**, which focuses on robustness under distribution shift.

WILDS dataset: `civilcomments`  
Paper: Koh et al. (2021), *WILDS: A Benchmark of in-the-Wild Distribution Shifts.*

The dataset contains comments from online discussion platforms and includes annotations for toxicity and identity mentions.

## Why we use it in this dissertation
CivilComments is the **primary dataset used for evaluation** in this dissertation.

It provides:

- a large-scale benchmark for toxicity detection
- identity annotations that enable fairness analysis
- naturally occurring online language
- a realistic distribution compared to curated hate datasets

It is therefore ideal for evaluating:

- **model fairness**
- **robustness under identity mentions**
- **calibration and uncertainty**
- **distribution shift behaviour**

## Dataset structure
Each example includes:

- `text` – the comment text
- `toxicity` – a continuous toxicity score between 0 and 1
- `identity_*` fields – indicators for identity mentions such as:
  - `identity_male`
  - `identity_female`
  - `identity_black`
  - `identity_muslim`
  - `identity_jewish`
  - `identity_lgbtq`
  - etc.

Additional metadata fields may include timestamps and comment IDs.

## Label mapping used in this dissertation

CivilComments provides **continuous toxicity scores**.

We convert this to a binary classification task using a threshold:
label = 1 if toxicity ≥ 0.5
label = 0 otherwise

The threshold follows common practice in toxicity detection research.

The raw toxicity score is retained for:

- calibration analysis
- uncertainty evaluation
- robustness analysis.

## Identity group variable used
Identity mentions are mapped into a unified variable used across the project:
target_ident

Examples include:

- male
- female
- black
- muslim
- jewish
- gay
- immigrant
- christian
- etc.

This allows consistent **fairness evaluation across datasets**.

## Why this dataset matters for fairness research
CivilComments is widely used for fairness evaluation because:

- it includes **explicit identity indicators**
- identity terms appear in both toxic and non-toxic contexts
- models often show **over-prediction of toxicity when identity terms appear**

This makes it a strong benchmark for studying:

- group-level false positive rates
- calibration disparities
- robustness under identity mentions.

## Limitations
- Toxicity labels are derived from crowd annotations and may reflect annotator bias.
- Identity mentions are automatically extracted and may not capture all identity references.
- The dataset focuses on English comments from specific online platforms.

For this reason we combine CivilComments with other datasets such as HateCheck and ToxiGen.

## Citation
Koh et al. (2021),  
*WILDS: A Benchmark of in-the-Wild Distribution Shifts.*
