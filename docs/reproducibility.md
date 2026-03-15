# Reproducibility

This document explains how experiments in this repository are configured, executed, logged, and reproduced.

The goal is not only to make the code runnable, but to make the dissertation results traceable to exact experiment configurations, software dependencies, and run artifacts.

## Scope

This repository is designed to support reproducible evaluation of fairness, robustness, calibration, and related behaviour in risk-detection models.

Reproducibility in this project rests on five main mechanisms:

- config-driven experiment definitions under [`configs/experiments`](../configs/experiments)
- deterministic or seed-controlled data sampling where supported
- run-level logging of configuration and metadata
- stable run directory naming under `results/runs/`
- explicit caching for some paraphrase-generation backends

## Environment setup

### Python and dependencies

The repository provides a dependency specification in [`requirements.txt`](../requirements.txt).

Core libraries include:

- `torch`
- `transformers`
- `datasets`
- `huggingface-hub`
- `scikit-learn`
- `pandas`
- `matplotlib`
- `textattack`
- `nltk`

Recommended setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### NLTK resources

Some paraphrase and robustness workflows depend on local NLTK corpora. These can be installed reproducibly with:

```bash
python3 scripts/setup_nltk_data.py
```

This script writes NLTK resources into a repository-local `.nltk_data/` directory rather than depending on global user installs.

Source:

- [`scripts/setup_nltk_data.py`](../scripts/setup_nltk_data.py)

## How experiments are defined

Experiments are config-driven. Each run is defined by a YAML file under [`configs/experiments`](../configs/experiments).

At minimum, a config specifies:

- `experiment_name`
- `output_root`
- `seed`

Most runnable configs also specify:

- `dataset`
- `task`
- `model` or `models`
- optional `robustness` settings

Run parsing is implemented in:

- [`src/core/config.py`](../src/core/config.py)

Experiment cards for all configs are documented in:

- [`docs/experiments/README.md`](./experiments/README.md)

## Experiment registry

The repository experiment grid is defined by YAML files under:

- [`configs/experiments`](../configs/experiments)

Representative examples include:

- `exp09b_hatecheck_full_multi_models.yaml`
- `exp10_civilcomments_multi_models.yaml`
- `exp11_hatexplain_binary_multi_models.yaml`
- `exp13_toxigen_binary_multi_models.yaml`
- `exp14_realtoxicityprompts_binary_multi_models.yaml`
- `exp15_civilcomments_wilds_multi_models.yaml`

Each experiment is documented by a corresponding experiment card in:

- [`docs/experiments`](./experiments/README.md)

## Running an experiment

The main entry point is:

- [`src/run_experiment.py`](../src/run_experiment.py)

Example:

```bash
python3 src/run_experiment.py --config configs/experiments/exp10_civilcomments_multi_models.yaml
```

This script:

- loads the YAML config
- creates a timestamped run directory
- stores an exact copy of the config
- writes environment and git metadata
- loads the configured dataset
- runs one or more models
- writes prediction and metrics artifacts
- optionally runs paraphrase robustness evaluation if `robustness.enabled: true`

## Run directory structure

Each run is written to:

```text
results/runs/YYYY-MM-DD_HHMMSS_<experiment_name>/
```

Run-directory creation is implemented in:

- [`src/core/logging.py`](../src/core/logging.py)

Every run stores:

- `config_used.yaml`
- `metadata.json`
- one `preds_<model>.csv` per model
- one `metrics_<model>.json` per model

Multi-model runs also write:

- `model_comparison.json`
- `model_comparison.png`

Paraphrase robustness runs additionally write:

- `robustness_paraphrase_<model>.csv`
- `robustness_paraphrase_<model>.json`
- `robustness_paraphrase_comparison.json`
- `robustness_paraphrase_comparison.png`

## Metadata captured for traceability

Each run records metadata including:

- timestamp
- experiment name
- seed
- Python version
- platform string
- current working directory
- best-effort git commit hash

This metadata is written to `metadata.json` by:

- [`src/core/logging.py`](../src/core/logging.py)

The exact YAML used for a run is also copied into the run directory as `config_used.yaml`.

## Randomness and determinism

### Seeds

Most experiment configs specify `seed: 42`, and many loaders or downstream scripts use this seed for deterministic subsampling.

Examples include:

- deterministic subsampling in CivilComments via NumPy RNG
- deterministic shuffle/select operations in Hugging Face datasets where supported
- fixed sampling seeds for paraphrase robustness subsets
- bootstrap and confidence-interval scripts with explicit seeds

### What is reproducible

The following are intended to be reproducible given the same code, config, and accessible upstream resources:

- config parsing
- run-directory naming pattern
- deterministic data subsampling controlled by `seed`
- metric computation from fixed prediction files
- analysis scripts that consume saved outputs

### What may vary

The following may not be bit-for-bit deterministic across machines or reruns:

- model inference differences across CPU, CUDA, and MPS backends
- Hugging Face dataset revisions or mirror changes if upstream datasets are updated
- external API paraphrase generation
- backend-specific generation behaviour in third-party paraphrase tooling

In particular, OpenAI-backed paraphrase generation should be treated as operationally reproducible only to the extent supported by caching, model stability, and the external API.

## External downloads and network dependencies

This repository relies on external model and dataset hosting.

### Hugging Face datasets and models

The pipeline downloads datasets and models on demand using:

- `datasets.load_dataset(...)`
- `huggingface_hub.hf_hub_download(...)`
- `AutoTokenizer.from_pretrained(...)`
- `AutoModelForSequenceClassification.from_pretrained(...)`

This means first-run reproducibility requires network access and availability of the referenced upstream resources.

### External API use

The `llm_api` paraphrase backend requires an OpenAI API key:

- environment variable: `OPENAI_API_KEY`

The backend implementation is:

- [`src/data/transforms/paraphrase_backends/llm_api.py`](../src/data/transforms/paraphrase_backends/llm_api.py)

This backend makes remote API calls and therefore cannot be treated as fully offline or fully immutable in the same way as local model inference.

## Caching behaviour

### Paraphrase cache

Several robustness configs define a `cache_path` under:

```text
results/paraphrase_cache/
```

This is especially important for:

- OpenAI-backed paraphrase generation
- some robustness configs that intentionally reuse cache paths across backend variants

The cache reduces duplicate cost and repeated requests, but it also means a rerun may reuse previously generated paraphrases rather than making a fresh call.

When documenting reproduced results, it is therefore important to record:

- whether the cache already existed
- which cache file was used
- whether the cache was reused or rebuilt

## Device handling

Model inference device selection is automatic in the model wrapper:

- `cuda` if available
- otherwise `mps` if available
- otherwise `cpu`

Source:

- [`src/models/hf_classifier.py`](../src/models/hf_classifier.py)

This improves usability, but it also means run speed and occasionally low-level numerical behaviour may differ across systems.

Device selection does not change model weights or checkpoints, but floating-point differences across devices may cause small numerical variation.

## Binary projection and reproducibility of reported metrics

For some models, the reported binary output is not the model's native output head but a repository-level projection over model scores.

Projection methods are implemented in:

- [`src/eval/projection.py`](../src/eval/projection.py)

This matters especially for:

- `detoxify_unbiased`
- `detoxify_any`
- `detoxify_toxonly`
- `distilbert_toxic` / `unitary/toxic-bert`

To reproduce reported metrics correctly, a reader must use:

- the same model checkpoint
- the same activation setting
- the same `binary_projection` rule
- the same task threshold

These details are stored in both the config and the per-model `metrics_<model>.json` outputs.

## How to reproduce dissertation results

At a practical level, the recommended workflow is:

1. Create a fresh environment and install [`requirements.txt`](../requirements.txt).
2. Install local NLTK resources with [`scripts/setup_nltk_data.py`](../scripts/setup_nltk_data.py) if using paraphrase-related workflows.
3. Run the experiment config of interest using [`src/run_experiment.py`](../src/run_experiment.py).
4. Preserve the resulting `results/runs/<timestamp>_<experiment_name>/` directory.
5. Run downstream analysis scripts from [`src/eval`](../src/eval) as needed for summaries, confidence intervals, rankings, or slice reports.
6. Cross-check the run against the corresponding experiment card in [`docs/experiments`](./experiments/README.md).

## Example full reproduction command

For example, to reproduce the CivilComments multi-model evaluation:

```bash
python3 src/run_experiment.py \
  --config configs/experiments/exp10_civilcomments_multi_models.yaml
```

The resulting artifacts will appear under:

```text
results/runs/<timestamp>_exp10_civilcomments_multi_models/
```

From that run directory, downstream analysis scripts in [`src/eval`](../src/eval) can be used to reproduce the summary figures and tables used in the dissertation.

## Recommended citation and provenance practice

For dissertation reproducibility, each reported figure or table should ideally be traceable to:

- the config file used
- the run directory produced
- any downstream analysis scripts used
- the final CSV/PNG/Markdown summary artifact

This repository already records much of the required provenance at run level; the remaining discipline is to maintain a clean mapping from dissertation outputs back to those run artifacts.

## Git provenance

Each run records the active git commit hash when available. This allows results to be tied to a specific repository state.

If the repository is cloned and experiments are executed from a clean working tree, the commit recorded in `metadata.json` should uniquely identify the code used for that run.

This enables reconstruction of the exact code version used to generate a given result.

## Known reproducibility limits

- External APIs may change behaviour over time.
- Some datasets or model mirrors may change or become unavailable upstream.
- Cached paraphrases can improve repeatability but may obscure when content was originally generated.
- Cross-device inference may not be numerically identical.
- Some older configs use experiment names that do not match their filenames; the runnable identifier is always the YAML `experiment_name`.

## Related documentation

- [`docs/datasets/README.md`](./datasets/README.md)
- [`docs/models/README.md`](./models/README.md)
- [`docs/experiments/README.md`](./experiments/README.md)
- [`docs/experiment_overview.md`](./experiment_overview.md)
