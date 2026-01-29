# Scope Boundaries (What I am and am not doing)

This file exists to make scope choices explicit and defensible.

## In scope
- Evaluation of risk/toxicity detection models for:
  - subgroup fairness (FPR/FNR gaps, worst-group metrics, counterfactual tests)
  - robustness (thresholding, calibration, perturbations/paraphrases)
  - distribution shift (benchmarks / domain changes)
- Comparison across at least two models (IBM HAP-38M baseline + open baseline).
- Reproducible experiments with configs, saved outputs, and documented methodology.

## Out of scope (unless time allows and clearly justified)
- Training large models from scratch.
- Building a new toxicity detector architecture.
- Large-scale red-teaming beyond benchmark-style probes.
- Human-subject studies (unless specifically approved and required).

## Rationale
A strong dissertation can be achieved by a rigorous and well-defended evaluation study. Scope will be adjusted to prioritise depth and clarity over breadth.
