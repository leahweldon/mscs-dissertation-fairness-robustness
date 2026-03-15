# Experiment Card: exp03_roberta_toy_large

## Config source

- Config file: [`configs/experiments/exp03_roberta_toy_large.yaml`](../../configs/experiments/exp03_roberta_toy_large.yaml)

## Experiment purpose

This experiment is a single-model baseline on the repository's synthetic development dataset. Its main role is pipeline validation and early-stage sanity checking rather than primary dissertation evidence.

## Dataset configuration

- Dataset family: [Generated Toy Dataset](../../data/README.md)
- `type`: `toy_generated`
- `path`: `data/generated/toy_large.csv`

## Task type

- `type`: `classification_binary`
- `threshold`: `0.5`

## Models used

- [RoBERTa Toxicity Classifier](../../docs/models/roberta_toxicity.md): `name=roberta_toxicity`, `hf_id=s-nlp/roberta_toxicity_classifier`, `batch_size=32`, `max_length=256`

## Evaluation scripts

- The primary run itself is executed by [`src/run_experiment.py`](../../src/run_experiment.py).
- The scripts below are downstream analysis utilities typically used after the main run; they are not invoked automatically by the runner.
- [`src/eval/slice_report.py`](../../src/eval/slice_report.py): slice-level performance summaries from prediction CSVs.
- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py): bootstrap confidence intervals for slice metrics.
- [`src/eval/leaderboard.py`](../../src/eval/leaderboard.py): cross-model worst-slice leaderboards for completed runs.
- [`src/eval/run_summary.py`](../../src/eval/run_summary.py): concise model-summary tables for completed runs.

## Evaluation outputs

- `config_used.yaml`: exact copy of the YAML config used for the run
- `metadata.json`: timestamp, platform, Python version, seed, and best-effort git commit capture
- `preds_roberta_toxicity.csv`: row-level predictions and any attached metadata fields
- `metrics_roberta_toxicity.json`: model-level evaluation summary and task metadata

## Run directory structure

```text
results/runs/YYYY-MM-DD_HHMMSS_exp03_roberta_toy_large/
  config_used.yaml
  metadata.json
  preds_roberta_toxicity.csv
  metrics_roberta_toxicity.json
```

## Notes on dissertation use

This experiment is best treated as development and validation infrastructure. It can be mentioned in the methodology or implementation appendix, but it should not be presented as core empirical evidence in the same way as the benchmark datasets.
