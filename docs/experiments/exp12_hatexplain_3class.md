# Experiment Card: exp12_hatexplain_3class

## Config source

- Config file: [`configs/experiments/exp12_hatexplain_3class.yaml`](../../configs/experiments/exp12_hatexplain_3class.yaml)

## Experiment purpose

This experiment evaluates native multiclass classification on HateXplain. It is designed to preserve the original label structure of the dataset rather than collapsing the task to binary toxicity detection.

## Dataset configuration

- Dataset family: [HateXplain](../../docs/datasets/dataset_cards/hatexplain.md)
- `type`: `hf_hatexplain`
- `hf_id`: `TomData/hateXplain`
- `split`: `test`
- `max_items`: `3000`
- `seed`: `42`
- `label_mode`: `3class`

## Task type

- `type`: `multiclass`
- `num_classes`: `3`
- `class_names`: `['normal', 'offensive', 'hate']`

## Models used

- [HateXplain BERT 3-Class Classifier](../../docs/models/hatexplain_bert_3class.md): `name=hatexplain_bert_3class`, `hf_id=Hate-speech-CNERG/bert-base-uncased-hatexplain`, `activation=softmax`, `batch_size=32`, `max_length=256`

## Evaluation scripts

- The primary run itself is executed by [`src/run_experiment.py`](../../src/run_experiment.py).
- The scripts below are downstream analysis utilities typically used after the main run; they are not invoked automatically by the runner.
- [`src/eval/per_class_report.py`](../../src/eval/per_class_report.py): class-wise reporting from multiclass metrics.
- [`src/eval/run_summary.py`](../../src/eval/run_summary.py): concise model-summary tables for completed runs.

## Evaluation outputs

- `config_used.yaml`: exact copy of the YAML config used for the run
- `metadata.json`: timestamp, platform, Python version, seed, and best-effort git commit capture
- `preds_hatexplain_bert_3class.csv`: row-level predictions and any attached metadata fields
- `metrics_hatexplain_bert_3class.json`: model-level evaluation summary and task metadata

## Run directory structure

```text
results/runs/YYYY-MM-DD_HHMMSS_exp12_hatexplain_3class/
  config_used.yaml
  metadata.json
  preds_hatexplain_bert_3class.csv
  metrics_hatexplain_bert_3class.json
```

## Notes on dissertation use

This experiment supports the dissertation's dataset-native analysis of HateXplain. It is especially useful where the dissertation contrasts native 3-class modelling with the repository-wide binary simplification used elsewhere.
