# Scope Boundaries

## In Scope

- Evaluation of open-source toxicity and risk detection classifiers across multiple dimensions:
  - Group-level fairness (FPR/FNR gaps, counterfactual swap tests, worst-group metrics)
  - Robustness to paraphrase and adversarial reformulation
  - Calibration and threshold-based mitigation
  - Distribution shift across benchmark datasets
- Four classifiers: IBM Granite Guardian HAP-38M, RoBERTa-Toxicity, Detoxify-Unbiased, Toxic-BERT
- Six evaluation datasets: CivilComments, CivilComments-WILDS, HateCheck, HateXplain, ToxiGen, RealToxicityPrompts
- Adversarial evaluation using SORRY-Bench and a purpose-built semantic attack benchmark
- Reproducible experiments with YAML configs, saved outputs, and documented methodology

## Out of Scope

- Training new toxicity detection models from scratch
- Proposing or building new classifier architectures
- Large-scale red-teaming beyond structured benchmark-style evaluation
- Human-subject studies beyond the paraphrase quality annotation task

## Rationale

The dissertation is scoped as a rigorous evaluation study rather than a model-building contribution. Depth and reproducibility across multiple evaluation dimensions are prioritised over breadth of model coverage.
