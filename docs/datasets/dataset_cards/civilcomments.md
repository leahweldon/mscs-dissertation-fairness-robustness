# Dataset Card: CivilComments

## What it is
CivilComments is a large dataset of online comments annotated for toxicity.  
The dataset was originally collected from the Civil Comments platform and later released by Jigsaw/Google for research on toxic language detection.

Hugging Face dataset: `google/civil_comments`.

## Why we use it in this dissertation
CivilComments is used as the **primary evaluation dataset** in this dissertation because:

- it contains **naturally occurring online comments**
- it includes **identity annotations**, enabling fairness analysis
- it is widely used in toxicity and safety research

These properties make it suitable for evaluating both **predictive performance** and **group fairness behaviour**.

## Dataset size
The full dataset contains approximately **1.8 million comments**.

In this dissertation we use a **6,000 example evaluation subset** sampled from the test split.

## Fields used in this project
The pipeline uses the following fields:

- `text` – the comment text
- `toxicity` – continuous toxicity score
- identity attributes such as:
  - `male`
  - `female`
  - `muslim`
  - `christian`
  - `jewish`
  - `black`
  - `white`
  - `gay_or_lesbian`

These identity attributes are used to construct the **`target_ident` group variable** for fairness analysis.

## Label mapping used in this dissertation

We convert the toxicity score into a binary classification task:
toxicity ≥ 0.5 → toxic (1)
toxicity < 0.5 → non-toxic (0)

The raw toxicity score is retained for calibration analysis.

## License
CivilComments is released under **CC-BY-SA-3.0**.

## Bias considerations
Identity annotations may introduce measurement bias:

- some identity groups appear **far less frequently**
- toxicity scores may reflect **annotator bias**

Therefore fairness results should be interpreted with caution and considered alongside other datasets.

## Citation
Borkan et al. (2019),  
“Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification.”