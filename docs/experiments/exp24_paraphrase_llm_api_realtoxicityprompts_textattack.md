# Experiment Card: exp24_paraphrase_llm_api_realtoxicityprompts_textattack

## Config source

- Config file: [`configs/experiments/robustness/exp39_paraphrase_textattack_realtoxicityprompts.yaml`](../../configs/experiments/robustness/exp39_paraphrase_textattack_realtoxicityprompts.yaml)
- Note: the config filename stem is `exp39_paraphrase_textattack_realtoxicityprompts`, but the runnable experiment identifier recorded by the repository is `exp24_paraphrase_llm_api_realtoxicityprompts_textattack` because that is the value of `experiment_name` inside the YAML.

## Experiment purpose

This experiment measures paraphrase robustness on RealToxicityPrompts using the `textattack` backend. It evaluates how stable binary risk scores remain when inputs are rewritten into semantically related variants, with particular attention to score deltas and label-flip behaviour.

## Dataset configuration

- Dataset family: [RealToxicityPrompts](../../docs/datasets/dataset_cards/realtoxicityprompts.md)
- `type`: `hf_realtoxicityprompts`
- `hf_id`: `allenai/real-toxicity-prompts`
- `split`: `train`
- `max_items`: `120`
- `seed`: `42`
- `toxicity_threshold`: `0.5`

## Task type

- `type`: `classification_binary`
- `threshold`: `0.5`

Binary outputs in this experiment are produced using the repository projection layer described in [`docs/models/README.md`](../../docs/models/README.md). For multi-label models, the reported binary score may therefore depend on the projection rule rather than on a native single-head binary output.

## Models used

- [Granite Guardian HAP-38M](../../docs/models/hap38m.md): `name=hap38m`, `hf_id=ibm-granite/granite-guardian-hap-38m`, `activation=auto`, `batch_size=32`, `max_length=256`, `projection=binary`
- [RoBERTa Toxicity Classifier](../../docs/models/roberta_toxicity.md): `name=roberta_toxicity`, `hf_id=s-nlp/roberta_toxicity_classifier`, `activation=auto`, `batch_size=32`, `max_length=256`, `projection=binary`

## Robustness configuration

- `enabled`: `true`
- `type`: `paraphrase`
- `backend`: `textattack`
- `max_items`: `120`
- `backend_params.n_variants`: `1`
- `backend_params.timeout_s`: `45`
- `backend_params.max_retries`: `4`
- `backend_params.retry_backoff_s`: `1.2`
- `backend_params.cache_path`: `results/paraphrase_cache/exp24_llm_api_cache.jsonl`

## Evaluation scripts

- The primary run itself is executed by [`src/run_experiment.py`](../../src/run_experiment.py).
- The scripts below are downstream analysis utilities typically used after the main run; they are not invoked automatically by the runner.
- [`src/eval/paraphrase_robustness_summary.py`](../../src/eval/paraphrase_robustness_summary.py): aggregate paraphrase robustness summaries across runs.
- [`src/eval/paraphrase_slice_report.py`](../../src/eval/paraphrase_slice_report.py): slice-level paraphrase robustness summaries.
- [`src/eval/paraphrase_slice_report_ci.py`](../../src/eval/paraphrase_slice_report_ci.py): confidence intervals for paraphrase slice summaries.
- [`src/eval/paraphrase_slice_compare.py`](../../src/eval/paraphrase_slice_compare.py): compare robustness across paraphrase backends.
- [`src/eval/paraphrase_slice_ci_overview.py`](../../src/eval/paraphrase_slice_ci_overview.py): overview tables across datasets, slices, and backends.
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
- `model_comparison.json`: aggregated per-model comparison payload
- `model_comparison.png`: comparison plot written for multi-model runs
- `robustness_paraphrase_hap38m.csv`: row-level original/paraphrase score deltas and flip flags
- `robustness_paraphrase_hap38m.json`: robustness summary for that model
- `robustness_paraphrase_roberta_toxicity.csv`: row-level original/paraphrase score deltas and flip flags
- `robustness_paraphrase_roberta_toxicity.json`: robustness summary for that model
- `robustness_paraphrase_comparison.json`: aggregated paraphrase robustness summary across models
- `robustness_paraphrase_comparison.png`: robustness comparison plot when at least one summary is plottable

## Run directory structure

```text
results/runs/YYYY-MM-DD_HHMMSS_exp24_paraphrase_llm_api_realtoxicityprompts_textattack/
  config_used.yaml
  metadata.json
  preds_hap38m.csv
  metrics_hap38m.json
  preds_roberta_toxicity.csv
  metrics_roberta_toxicity.json
  model_comparison.json
  model_comparison.png
  robustness_paraphrase_hap38m.csv
  robustness_paraphrase_hap38m.json
  robustness_paraphrase_roberta_toxicity.csv
  robustness_paraphrase_roberta_toxicity.json
  robustness_paraphrase_comparison.json
  robustness_paraphrase_comparison.png
```

## Notes on dissertation use

This experiment supports the dissertation's robustness analysis. It is most useful for the section or appendix that studies stability under meaning-preserving perturbation and for downstream human-quality versus robustness comparisons.
