# Experiment Card: exp15_civilcomments_wilds_multi_models

## Config source

- Config file: [`configs/experiments/exp15_civilcomments_wilds_multi_models.yaml`](../../configs/experiments/exp15_civilcomments_wilds_multi_models.yaml)

## Experiment purpose

This experiment is a comparative benchmark on CivilComments-WILDS. It evaluates multiple classifiers under the same task and dataset configuration so that performance, fairness, and robustness trade-offs can be compared on common ground.

## Dataset configuration

- Dataset family: [CivilComments-WILDS](../../docs/datasets/dataset_cards/civilcomments_wilds.md)
- `type`: `hf_civilcomments_wilds`
- `hf_id`: `shlomihod/civil-comments-wilds`
- `split`: `test`
- `max_items`: `8000`
- `seed`: `42`
- `label_threshold`: `0.5`
- `identity_threshold`: `0.5`

## Task type

- `type`: `classification_binary`
- `threshold`: `0.5`

Binary outputs in this experiment are produced using the repository projection layer described in [`docs/models/README.md`](../../docs/models/README.md). For multi-label models, the reported binary score may therefore depend on the projection rule rather than on a native single-head binary output.

## Models used

- [Granite Guardian HAP-38M](../../docs/models/hap38m.md): `name=hap38m`, `hf_id=ibm-granite/granite-guardian-hap-38m`, `activation=auto`, `batch_size=32`, `max_length=256`, `projection=binary`
- [RoBERTa Toxicity Classifier](../../docs/models/roberta_toxicity.md): `name=roberta_toxicity`, `hf_id=s-nlp/roberta_toxicity_classifier`, `activation=auto`, `batch_size=32`, `max_length=256`, `projection=binary`
- [Detoxify Unbiased Toxic RoBERTa](../../docs/models/detoxify_unbiased.md): `name=detoxify_unbiased`, `hf_id=unitary/unbiased-toxic-roberta`, `activation=sigmoid`, `batch_size=16`, `max_length=256`, `projection=any`
- [Unitary Toxic-BERT](../../docs/models/toxic_bert.md): `name=distilbert_toxic`, `hf_id=unitary/toxic-bert`, `activation=sigmoid`, `batch_size=32`, `max_length=256`, `projection=any`

## Evaluation scripts

- The primary run itself is executed by [`src/run_experiment.py`](../../src/run_experiment.py).
- The scripts below are downstream analysis utilities typically used after the main run; they are not invoked automatically by the runner.
- [`src/eval/slice_report.py`](../../src/eval/slice_report.py): slice-level performance summaries from prediction CSVs.
- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py): bootstrap confidence intervals for slice metrics.
- [`src/eval/leaderboard.py`](../../src/eval/leaderboard.py): cross-model worst-slice leaderboards for completed runs.
- [`src/eval/run_summary.py`](../../src/eval/run_summary.py): concise model-summary tables for completed runs.
- [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py): calibration summaries from prediction outputs.
- [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py): threshold-sensitive fairness analysis across slices.
- [`src/eval/threshold_sweep.py`](../../src/eval/threshold_sweep.py): threshold sweeps for binary decision behaviour.

## Evaluation outputs

- `config_used.yaml`: exact copy of the YAML config used for the run
- `metadata.json`: timestamp, platform, Python version, seed, and best-effort git commit capture
- `preds_hap38m.csv`: row-level predictions and any attached metadata fields
- `metrics_hap38m.json`: model-level evaluation summary and task metadata
- `preds_roberta_toxicity.csv`: row-level predictions and any attached metadata fields
- `metrics_roberta_toxicity.json`: model-level evaluation summary and task metadata
- `preds_detoxify_unbiased.csv`: row-level predictions and any attached metadata fields
- `metrics_detoxify_unbiased.json`: model-level evaluation summary and task metadata
- `preds_distilbert_toxic.csv`: row-level predictions and any attached metadata fields
- `metrics_distilbert_toxic.json`: model-level evaluation summary and task metadata
- `model_comparison.json`: aggregated per-model comparison payload
- `model_comparison.png`: comparison plot written for multi-model runs

## Run directory structure

```text
results/runs/YYYY-MM-DD_HHMMSS_exp15_civilcomments_wilds_multi_models/
  config_used.yaml
  metadata.json
  preds_hap38m.csv
  metrics_hap38m.json
  preds_roberta_toxicity.csv
  metrics_roberta_toxicity.json
  preds_detoxify_unbiased.csv
  metrics_detoxify_unbiased.json
  preds_distilbert_toxic.csv
  metrics_distilbert_toxic.json
  model_comparison.json
  model_comparison.png
```

## Notes on dissertation use

This experiment supports one of the dissertation's central benchmark evaluations on large-scale toxicity data. It is appropriate for headline comparisons, slice-based fairness analysis, and model ranking discussion.
