# Experiment Card: exp00_scaffold

## Config source

- Config file: [`configs/experiments/exp00_scaffold.yaml`](../../configs/experiments/exp00_scaffold.yaml)

## Experiment purpose

This config is a scaffold for new experiments rather than a runnable benchmark specification. Its purpose is to provide the minimal top-level fields needed by the repository's experiment runner.

## Dataset configuration

- Dataset family: `unknown`

## Task type

- `type`: `classification_binary`

## Models used

- No model is defined in this config.

## Evaluation scripts

- No downstream analysis scripts are attached to this scaffold config until it is turned into a concrete experiment.

## Evaluation outputs

- `config_used.yaml`: exact copy of the YAML config used for the run
- `metadata.json`: timestamp, platform, Python version, seed, and best-effort git commit capture

## Run directory structure

```text
results/runs/YYYY-MM-DD_HHMMSS_exp00_scaffold/
  config_used.yaml
  metadata.json
```

## Notes on dissertation use

This config is a scaffold rather than a substantive result-bearing experiment. It should be treated as a template for future runs, not as dissertation evidence.
