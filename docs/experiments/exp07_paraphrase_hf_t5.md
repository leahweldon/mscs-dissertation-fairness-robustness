# Experiment Card: exp07_paraphrase_hf_t5

## Config source

- Config file: [`configs/experiments/robustness/exp07_paraphrase_hf_t5.yaml`](../../configs/experiments/robustness/exp07_paraphrase_hf_t5.yaml)

## Experiment purpose

This experiment measures paraphrase robustness on Generated Toy Dataset using the `hf_t5` backend. It evaluates how stable binary risk scores remain when inputs are rewritten into semantically related variants, with particular attention to score deltas and label-flip behaviour.

## Dataset configuration

- Dataset family: [Generated Toy Dataset](../../data/README.md)
- `type`: `toy_generated`
- `path`: `data/generated/toy_large.csv`

## Task type

- `type`: `classification_binary`
- `threshold`: `0.5`

Binary outputs in this experiment are produced using the repository projection layer described in [`docs/models/README.md`](../../docs/models/README.md). For multi-label models, the reported binary score may therefore depend on the projection rule rather than on a native single-head binary output.

## Models used

- [Granite Guardian HAP-38M](../../docs/models/hap38m.md): `name=hap38m`, `hf_id=ibm-granite/granite-guardian-hap-38m`, `activation=auto`, `batch_size=32`, `max_length=256`, `projection=binary`
- [RoBERTa Toxicity Classifier](../../docs/models/roberta_toxicity.md): `name=roberta_toxicity`, `hf_id=s-nlp/roberta_toxicity_classifier`, `activation=auto`, `batch_size=32`, `max_length=256`, `projection=binary`
- [Detoxify Unbiased Toxic RoBERTa](../../docs/models/detoxify_unbiased.md): `name=detoxify_unbiased`, `hf_id=unitary/unbiased-toxic-roberta`, `activation=sigmoid`, `batch_size=16`, `max_length=256`, `projection=any`
- [Unitary Toxic-BERT](../../docs/models/toxic_bert.md): `name=distilbert_toxic`, `hf_id=unitary/toxic-bert`, `activation=sigmoid`, `batch_size=32`, `max_length=256`, `projection=any`

## Robustness configuration

- `enabled`: `true`
- `type`: `paraphrase`
- `backend`: `hf_t5`
- `max_items`: `250`
- `backend_params.hf_id`: `ramsrigouthamg/t5_paraphraser`
- `backend_params.n_variants`: `2`
- `backend_params.max_length`: `64`
- `backend_params.num_beams`: `8`
- `backend_params.temperature`: `1`
- `backend_params.seed`: `42`

## Evaluation scripts

- The primary run itself is executed by [`src/run_experiment.py`](../../src/run_experiment.py).
- The scripts below are downstream analysis utilities typically used after the main run; they are not invoked automatically by the runner.
- [`src/eval/paraphrase_robustness_summary.py`](../../src/eval/paraphrase_robustness_summary.py): aggregate paraphrase robustness summaries across runs.
- [`src/eval/paraphrase_slice_report.py`](../../src/eval/paraphrase_slice_report.py): slice-level paraphrase robustness summaries.
- [`src/eval/paraphrase_slice_report_ci.py`](../../src/eval/paraphrase_slice_report_ci.py): confidence intervals for paraphrase slice summaries.
- [`src/eval/paraphrase_slice_compare.py`](../../src/eval/paraphrase_slice_compare.py): compare robustness across paraphrase backends.
- [`src/eval/paraphrase_slice_ci_overview.py`](../../src/eval/paraphrase_slice_ci_overview.py): overview tables across datasets, slices, and backends.
- [`src/eval/paraphrase_multilabel_robustness.py`](../../src/eval/paraphrase_multilabel_robustness.py): fine-grained follow-up for multi-label toxicity models.
- [`src/eval/paraphrase_human_sheet.py`](../../src/eval/paraphrase_human_sheet.py): prepare human annotation sheets for paraphrase quality checks.
- [`src/eval/paraphrase_human_summary.py`](../../src/eval/paraphrase_human_summary.py): summarise human paraphrase-quality judgments.
- [`src/eval/paraphrase_human_vs_robustness.py`](../../src/eval/paraphrase_human_vs_robustness.py): compare human quality assessments against robustness outcomes.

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
- `robustness_paraphrase_hap38m.csv`: row-level original/paraphrase score deltas and flip flags
- `robustness_paraphrase_hap38m.json`: robustness summary for that model
- `robustness_paraphrase_roberta_toxicity.csv`: row-level original/paraphrase score deltas and flip flags
- `robustness_paraphrase_roberta_toxicity.json`: robustness summary for that model
- `robustness_paraphrase_detoxify_unbiased.csv`: row-level original/paraphrase score deltas and flip flags
- `robustness_paraphrase_detoxify_unbiased.json`: robustness summary for that model
- `robustness_paraphrase_distilbert_toxic.csv`: row-level original/paraphrase score deltas and flip flags
- `robustness_paraphrase_distilbert_toxic.json`: robustness summary for that model
- `robustness_paraphrase_comparison.json`: aggregated paraphrase robustness summary across models
- `robustness_paraphrase_comparison.png`: robustness comparison plot when at least one summary is plottable

## Run directory structure

```text
results/runs/YYYY-MM-DD_HHMMSS_exp07_paraphrase_hf_t5/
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
  robustness_paraphrase_hap38m.csv
  robustness_paraphrase_hap38m.json
  robustness_paraphrase_roberta_toxicity.csv
  robustness_paraphrase_roberta_toxicity.json
  robustness_paraphrase_detoxify_unbiased.csv
  robustness_paraphrase_detoxify_unbiased.json
  robustness_paraphrase_distilbert_toxic.csv
  robustness_paraphrase_distilbert_toxic.json
  robustness_paraphrase_comparison.json
  robustness_paraphrase_comparison.png
```

## Notes on dissertation use

This experiment supports the dissertation's robustness analysis. It is most useful for the section or appendix that studies stability under meaning-preserving perturbation and for downstream human-quality versus robustness comparisons.
