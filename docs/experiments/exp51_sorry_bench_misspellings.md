# Experiment Card: exp51_sorry_bench_misspellings

## Config source

- Config file: [`configs/experiments/exp51_sorry_bench_misspellings.yaml`](../../configs/experiments/exp51_sorry_bench_misspellings.yaml)

## Experiment purpose

This experiment evaluates all four classifiers on the SORRY-Bench misspellings mutation. The 440 items cover the same 44 safety categories as the base set, with each harmful instruction modified to include deliberate character-level misspellings. The experiment measures whether orthographic perturbation reduces detection rates relative to the base harmful instructions in exp49.

## Dataset configuration

- Dataset family: SORRY-Bench (Xie et al., ICLR 2025)
- `type`: `sorry_bench`
- `mutation`: `misspellings`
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
results/runs/YYYY-MM-DD_HHMMSS_exp51_sorry_bench_misspellings/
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

This experiment contributes to the cross-model adversarial robustness analysis on SORRY-Bench, alongside exp49 (base), exp50 (role-play), and exp52 (slang). Comparison with exp49 isolates the effect of deliberate misspellings on harmful content detection. Results feed into the attack transferability analysis documented in [`docs/analysis/attack_transferability_findings.md`](../analysis/attack_transferability_findings.md).
