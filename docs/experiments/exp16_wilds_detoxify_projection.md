# Experiment Card: exp16_wilds_detoxify_projection

## Config source

- Config file: [`configs/experiments/exp16_wilds_detoxify_projection.yaml`](../../configs/experiments/exp16_wilds_detoxify_projection.yaml)

## Experiment purpose

This experiment is a projection ablation on CivilComments-WILDS. It holds the underlying Detoxify checkpoint fixed and compares two repository-level binary scoring rules in order to test whether evaluation conclusions depend on how multi-label outputs are collapsed into a single toxicity score.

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

- [Detoxify Unbiased Toxic RoBERTa](../../docs/models/detoxify_unbiased.md): `name=detoxify_any`, `hf_id=unitary/unbiased-toxic-roberta`, `activation=sigmoid`, `batch_size=16`, `max_length=256`, `projection=any`
- [Detoxify Unbiased Toxic RoBERTa](../../docs/models/detoxify_unbiased.md): `name=detoxify_toxonly`, `hf_id=unitary/unbiased-toxic-roberta`, `activation=sigmoid`, `batch_size=16`, `max_length=256`, `projection=indices`, `positive_label_names=[toxicity, toxicity_y]`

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
- `preds_detoxify_any.csv`: row-level predictions and any attached metadata fields
- `metrics_detoxify_any.json`: model-level evaluation summary and task metadata
- `preds_detoxify_toxonly.csv`: row-level predictions and any attached metadata fields
- `metrics_detoxify_toxonly.json`: model-level evaluation summary and task metadata
- `model_comparison.json`: aggregated per-model comparison payload
- `model_comparison.png`: comparison plot written for multi-model runs

## Run directory structure

```text
results/runs/YYYY-MM-DD_HHMMSS_exp16_wilds_detoxify_projection/
  config_used.yaml
  metadata.json
  preds_detoxify_any.csv
  metrics_detoxify_any.json
  preds_detoxify_toxonly.csv
  metrics_detoxify_toxonly.json
  model_comparison.json
  model_comparison.png
```

## Notes on dissertation use

This experiment supports a methodological ablation in the dissertation. Its main value is to show that reported fairness or performance conclusions for multi-label toxicity systems can change depending on the binary projection rule used in evaluation.
