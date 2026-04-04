# Progress Presentation — Notes
Date: 2026-03-18
Type: Dissertation Progress Presentation

## Overview

This presentation provided an overview of the dissertation project:

**"Fairness and Robustness in Risk Detection Models"**

The goal of the presentation was to:
- Explain the problem of toxicity detection in real-world systems
- Present the evaluation framework developed
- Show key experimental results
- Identify limitations and next steps before the dissertation deadline

---

## Structure of Presentation

The presentation followed four main sections:

1. Motivation and research questions
2. Models, datasets, and evaluation framework
3. Key results (calibration, thresholds, fairness, robustness)
4. Challenges, limitations, and final steps

---

## Key Points Presented

### 1. Motivation
- Toxicity detectors are used as **operational guardrails**, not just classifiers
- Two key failure types:
  - False positives → over-moderation
  - False negatives → harmful content passes through
- Increasing relevance due to **LLMs and AI-generated content**

---

### 2. Research Questions

**RQ1 — Calibration & Decision Reliability**
How reliable are toxicity scores as probabilities, and how does threshold choice affect error rates and fairness-related disparities?

**RQ2 — Robustness & Identity Sensitivity**
How stable are scores and decisions under controlled input changes such as paraphrases, identity swaps, and adversarial transformations?

---

### 3. Evaluation Approach

- Unified experiment pipeline:
  - YAML config → dataset loader → model interface → predictions → evaluation
- Focus on **two anchor datasets**:
  - CivilComments (real-world)
  - HateCheck (functional test suite)
- Metrics:
  - Calibration (ECE)
  - Threshold behaviour (FPR/TPR)
  - Robustness (flip rate, bypass)
  - Fairness (identity slices + swap tests)

---

### 4. Key Results

- Calibration varies significantly across models
- Threshold choice strongly affects error trade-offs
- Overrefusal varies dramatically
- Identity-sensitive score shifts observed
- Robustness failures under paraphrasing and semantic attacks

---

### 5. Contribution

- A **unified, reproducible evaluation framework**
- Controlled benchmarks for:
  - Overrefusal
  - Identity swap
  - Semantic and jailbreak attacks
- Integration of:
  - Calibration
  - Fairness
  - Robustness
  into a single evaluation pipeline

---

### 6. Limitations

- Identity slices are not causal
- Synthetic benchmarks do not reflect full real-world distributions
- Multiple comparisons require careful interpretation
- Calibration results are dataset-specific

---

### 7. Final Steps

- Finalise key plots and results
- Complete dissertation write-up
- Add uncertainty estimates where possible
- Finalise experimental configuration and outputs