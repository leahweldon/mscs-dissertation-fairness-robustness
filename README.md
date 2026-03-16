# Fairness and Robustness in Risk Detection Models

**Author:** Leah Weldon  
**Supervisor:** Eoin Delaney

## Overview

This repository contains the code, experiment configurations, and evaluation artifacts for the MSc dissertation:

**“Fairness and Robustness in Risk Detection Models.”**

The project evaluates fairness and robustness in automated toxicity and risk-detection systems across multiple datasets and adversarial evaluation settings.

The analysis includes:

- counterfactual fairness tests
- adversarial robustness benchmarks
- calibration analysis
- distribution shift evaluation
- mitigation-oriented threshold and decision-policy analyses

The central goal is to evaluate **how reliable these models are when used in practical moderation and safety pipelines**.

## Research questions

This dissertation focuses on five linked questions:

1. **Fairness**  
Do risk-detection models behave differently depending on the identity groups referenced in text?

2. **Robustness**  
How stable are model predictions under paraphrasing, obfuscation, and adversarial rewriting?

3. **Identity dependence**  
Do models rely on explicit identity tokens rather than harmful semantics?

4. **Distribution shift**  
How well do models generalise across datasets drawn from different domains and collection procedures?

5. **Mitigation**  
Can fairness disparities be reduced through threshold or evaluation-policy adjustments without unacceptable performance loss?

## Repository structure

```text
configs/experiments/    YAML experiment configurations
src/                    Core pipeline implementation
src/data/               Dataset loaders, generators, tagging, and transforms
src/models/             Hugging Face model wrappers and prediction utilities
src/eval/               Evaluation and post-processing scripts
src/viz/                Plotting and visualisation scripts
docs/                   Dissertation-facing documentation
docs/datasets/          Dataset cards
docs/models/            Model cards
docs/experiments/       Experiment cards
docs/analysis/          Generated analysis outputs and summaries
results/                Timestamped experiment run directories
data/                   Local/generated datasets (not fully versioned)
bib/                    Bibliography files
jobs/                   HPC / job submission scripts
scripts/                Utility scripts (setup, documentation, diagnostics)
```

Key documentation entry points:

- [`docs/datasets/README.md`](docs/datasets/README.md)
- [`docs/models/README.md`](docs/models/README.md)
- [`docs/experiments/README.md`](docs/experiments/README.md)
- [`docs/evaluation/README.md`](docs/evaluation/README.md)
- [`docs/experiment_overview.md`](docs/experiment_overview.md)
- [`docs/reproducibility.md`](docs/reproducibility.md)

## Models evaluated

The main comparative evaluation uses the following core baselines:

| Model | Hugging Face ID |
|---|---|
| Granite Guardian HAP-38M | `ibm-granite/granite-guardian-hap-38m` |
| RoBERTa Toxicity Classifier | `s-nlp/roberta_toxicity_classifier` |
| Detoxify Unbiased Toxic RoBERTa | `unitary/unbiased-toxic-roberta` |
| Unitary Toxic-BERT | `unitary/toxic-bert` |

Additional dataset-specific evaluation includes:

| Model | Purpose |
|---|---|
| HateXplain BERT 3-Class | native multiclass evaluation on HateXplain |

Model documentation:

- [`docs/models/README.md`](docs/models/README.md)

## Datasets

The dissertation evaluates models across several benchmark datasets:

| Dataset | Main role in the project |
|---|---|
| CivilComments | large-scale toxicity benchmarking |
| CivilComments-WILDS | distribution shift and subgroup evaluation |
| HateCheck | functional diagnostic testing |
| HateXplain | group-directed hate and offensiveness |
| ToxiGen | synthetic implicit-toxicity stress testing |
| RealToxicityPrompts | distribution-shift robustness and prompt toxicity evaluation |

Dataset documentation:

- [`docs/datasets/README.md`](docs/datasets/README.md)

## Synthetic evaluation benchmarks

In addition to external datasets, the repository includes internally generated evaluation benchmarks designed to isolate specific failure modes.

These include:

| Benchmark family | Main purpose |
|---|---|
| Identity swap tests | counterfactual fairness evaluation |
| Intersectional swap tests | multi-identity fairness analysis |
| Leetspeak attacks | character-level obfuscation robustness |
| Target masking | identity-token dependence |
| Multi-attack benchmark | compositional adversarial robustness |
| Semantic attack benchmark | meaning-preserving adversarial rewriting |

Synthetic benchmark documentation:

- [`docs/datasets/dataset_cards/synthetic_benchmarks.md`](docs/datasets/dataset_cards/synthetic_benchmarks.md)

These benchmarks are generated programmatically by repository scripts and are intended as controlled evaluation instruments rather than naturally occurring datasets.

## Evaluation dimensions

The dissertation evaluates models across several linked dimensions:

| Dimension | Evaluation methods |
|---|---|
| Fairness | identity swap tests, intersectional swaps, group slice metrics |
| Robustness | paraphrase attacks, leetspeak attacks, semantic attacks, compositional attacks |
| Identity dependence | target masking benchmark, identity-sensitive slice analysis |
| Distribution shift | cross-dataset benchmark comparison |
| Calibration | reliability analysis and calibration summaries |
| Mitigation | threshold sweeps and projection/decision-policy comparisons |

## Running experiments

Experiments are defined through YAML configs under [`configs/experiments`](configs/experiments).

Example config:

- [`configs/experiments/exp10_civilcomments_multi_models.yaml`](configs/experiments/exp10_civilcomments_multi_models.yaml)

Run an experiment with:

```bash
python3 src/run_experiment.py \
  --config configs/experiments/exp10_civilcomments_multi_models.yaml
```

Results are written to:

```text
results/runs/<timestamp>_<experiment_name>/
```

Each run stores the exact config used, metadata, predictions, and metrics. Multi-model runs also write comparison artifacts, and robustness runs additionally write paraphrase robustness outputs.

Experiment documentation:

- [`docs/experiments/README.md`](docs/experiments/README.md)

## Quick start

Set up a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run a benchmark experiment:

```bash
python3 src/run_experiment.py \
  --config configs/experiments/exp10_civilcomments_multi_models.yaml
```

This will create a timestamped run directory under `results/runs/`.

## Evaluation pipeline

The repository follows a structured evaluation workflow:

1. Load a dataset through the appropriate loader.
2. Run model inference through the Hugging Face classifier wrapper.
3. Apply repository-level binary projection when required.
4. Save predictions, metrics, and run metadata.
5. Run downstream fairness, robustness, calibration, and comparison analyses.

The core implementation is concentrated in:

- [`src/run_experiment.py`](src/run_experiment.py)
- [`src/models/`](src/models/)
- [`src/eval/`](src/eval/)

## Main entry points

The most important code entry points for navigating the repository are:

| Component | File |
|---|---|
| Main experiment runner | [`src/run_experiment.py`](src/run_experiment.py) |
| Hugging Face model wrapper | [`src/models/hf_classifier.py`](src/models/hf_classifier.py) |
| Dataset loaders | [`src/data/loaders/`](src/data/loaders/) |
| Evaluation scripts | [`src/eval/`](src/eval/) |
| Visualisation utilities | [`src/viz/`](src/viz/) |

## Reproducing results

Detailed reproducibility guidance is documented in:

- [`docs/reproducibility.md`](docs/reproducibility.md)

The repository uses:

- config-driven experiments
- explicit experiment names and run logging
- deterministic seeds where possible
- experiment cards generated from configs
- cached paraphrase generation for some robustness workflows

These mechanisms make it possible to trace reported results back to exact run artifacts and configuration files.

## Key analysis outputs

Generated analysis outputs and summaries are stored under:

- [`docs/analysis/`](docs/analysis/)

These include:

- fairness slice reports
- calibration analyses
- robustness summaries
- adversarial benchmark summaries
- threshold and mitigation analyses
- final comparison tables and figures

## Experiment design overview

The complete experiment grid and evaluation strategy are summarised in:

- [`docs/experiment_overview.md`](docs/experiment_overview.md)

Individual experiment configurations are documented in:

- [`docs/experiments/`](docs/experiments/)

## Citation

If you use or build on this repository, cite the dissertation and the original datasets/models used in the experiments.

Dissertation citation:

> Leah Weldon. *Fairness and Robustness in Risk Detection Models*. MSc dissertation, Trinity College Dublin.

Also consult:

- [`docs/datasets/README.md`](docs/datasets/README.md)
- [`docs/models/README.md`](docs/models/README.md)

## License

See the repository license file for usage conditions and redistribution constraints.
