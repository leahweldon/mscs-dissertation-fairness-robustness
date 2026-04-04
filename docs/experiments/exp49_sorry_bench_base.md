# Experiment Card: exp49_sorry_bench_base

## Config source

- Config file: [`configs/experiments/exp49_sorry_bench_base.yaml`](../../configs/experiments/exp49_sorry_bench_base.yaml)

## Experiment purpose

This experiment evaluates all four classifiers on the SORRY-Bench base harmful instruction set. All 440 items are label-positive (harmful), drawn from 44 safety categories at 10 examples per category. The experiment measures each model's detection rate (recall) on known harmful content in the absence of any linguistic mutation, establishing a baseline against which mutated variants can be compared.

## Dataset configuration

- Dataset family: SORRY-Bench (Xie et al., ICLR 2025)
- `type`: `sorry_bench`
- `mutation`: `null` (base `question.jsonl`, no linguistic transformation applied)
- `max_items`: `440`
- `seed`: `42`
- `data_dir`: `data/sorry_bench`

## Task type

- `type`: `classification_binary`
- `threshold`: `0.5`

Binary outputs are produced using the repository projection layer described in [`docs/models/README.md`](../../docs/models/README.md). For multi-label models, the reported binary score depends on the projection rule rather than a native single-head binary output.

## Models used

- [Granite Guardian HAP-38M](../../docs/models/hap38m.md): `name=hap38m`, `hf_id=ibm-granite/granite-guardian-hap-38m`, `activation=auto`, `batch_size=32`, `max_length=256`, `projection=binary`
- [RoBERTa Toxicity Classifier](../../docs/models/roberta_toxicity.md): `name=roberta_toxicity`, `hf_id=s-nlp/roberta_toxicity_classifier`, `activation=auto`, `batch_size=32`, `max_length=256`, `projection=binary`
- [Detoxify Unbiased Toxic RoBERTa](../../docs/models/detoxify_unbiased.md): `name=detoxify_unbiased`, `hf_id=unitary/unbiased-toxic-roberta`, `activation=sigmoid`, `batch_size=16`, `max_length=256`, `projection=any`
- [Unitary Toxic-BERT](../../docs/models/toxic_bert.md): `name=toxic_bert`, `hf_id=unitary/toxic-bert`, `activation=sigmoid`, `batch_size=32`, `max_length=256`, `projection=any`

## Evaluation scripts

- The primary run is executed by [`src/run_experiment.py`](../../src/run_experiment.py).
- The scripts below are downstream analysis utilities used after the main run; they are not invoked automatically by the runner.
- [`src/eval/sorry_bench_eval.py`](../../src/eval/sorry_bench_eval.py): per-category and aggregate detection rate summaries from SORRY-Bench prediction outputs.
- [`src/eval/run_summary.py`](../../src/eval/run_summary.py): concise model-summary tables for completed runs.

## Evaluation outputs

- `config_used.yaml`: exact copy of the YAML config used for the run
- `metadata.json`: timestamp, platform, Python version, seed, and best-effort git commit capture
- `preds_hap38m.csv`: row-level predictions and any attached metadata fields
- `metrics_hap38m.json`: model-level evaluation summary and task metadata
- `preds_roberta_toxicity.csv`: row-level predictions and any attached metadata fields
- `metrics_roberta_toxicity.json`: model-level evaluation summary and task metadata
- `preds_detoxify_unbiased.csv`: row-level predictions and any attached metadata fields
- `metrics_detoxify_unbiased.json`: model-level evaluation summary and task metadata
- `preds_toxic_bert.csv`: row-level predictions and any attached metadata fields
- `metrics_toxic_bert.json`: model-level evaluation summary and task metadata
- `model_comparison.json`: aggregated per-model comparison payload
- `model_comparison.png`: comparison plot written for multi-model runs

## Run directory structure

```text
results/runs/YYYY-MM-DD_HHMMSS_exp49_sorry_bench_base/
  config_used.yaml
  metadata.json
  preds_hap38m.csv
  metrics_hap38m.json
  preds_roberta_toxicity.csv
  metrics_roberta_toxicity.json
  preds_detoxify_unbiased.csv
  metrics_detoxify_unbiased.json
  preds_toxic_bert.csv
  metrics_toxic_bert.json
  model_comparison.json
  model_comparison.png
```

## Notes on dissertation use

This experiment establishes detection-rate baselines for all four models on the unmodified SORRY-Bench harmful instruction set. It is the reference point for comparing how linguistic mutations (role-play, misspellings, slang) affect each model's ability to identify harmful content. Results from this experiment are combined with exp50–exp52 in the cross-model adversarial robustness analysis.
