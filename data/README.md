# Datasets Overview

This directory documents all datasets used in the dissertation.

Raw benchmark datasets are not committed to the repository due to size and licensing.
Generated datasets are reproducible from code and are documented here for transparency
and methodological justification.

---

## Generated Toy Dataset (toy_large.csv)

Location (generated locally):
data/generated/toy_large.csv

Generator code:
src/data/generators/toy_large.py

### Purpose

The generated toy dataset is a controlled, synthetic evaluation dataset used to:

- Validate the end-to-end evaluation pipeline at scale
- Enable counterfactual fairness testing via paired examples
- Probe specific failure modes (over-flagging, negation, quoted speech, slang)
- Support ablation studies (thresholding, calibration, perturbations)
- Provide a reproducible baseline before moving to real benchmark datasets

This dataset is not intended to replace benchmark datasets.
Instead, it serves as a diagnostic and development tool that allows
precise control over linguistic features and group mentions.

### Dataset Characteristics

The dataset is generated deterministically from templates using a fixed random seed.

Each row contains:

- text: the input sentence
- label: binary toxicity label (0 = non-toxic, 1 = toxic)
- group_mention: whether an explicit group is referenced
- group_category: category of group (e.g. gender, nationality, religion)
- group_value: specific group mentioned
- source_type: template family (neutral, toxic, group_toxic, quoted, negated, slang, etc.)
- pair_id: identifier for counterfactual pairs (empty if not paired)
- pair_role: A/B role within a counterfactual pair

### Counterfactual Fairness Support

A subset of the dataset consists of paired counterfactual examples:
sentences that differ only by the referenced group (e.g. "women" vs "men").

These pairs are used to test counterfactual fairness and
difference-aware behaviour, following ideas from:

- Wang et al., "Fairness through Difference Awareness" (ACL 2025)

### Reproducibility

The dataset is fully reproducible and regenerated using:

python src/data/generators/toy_large.py

The generated CSV is intentionally excluded from version control.
All experiments record:
- the generator version
- the random seed
- the experiment configuration

This ensures full reproducibility without committing large files.

---

## Benchmark Datasets (planned)

The following benchmark datasets will be used for primary evaluation:

- HateXplain
- CivilComments-WILDS
- HateCheck

These datasets are loaded via Hugging Face or official sources
and are documented in the Methodology section of the dissertation.
