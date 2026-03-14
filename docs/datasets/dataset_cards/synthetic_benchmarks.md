# Dataset Card: Synthetic Robustness and Fairness Benchmarks

## Overview

In addition to established toxicity datasets, this dissertation introduces several **synthetic evaluation benchmarks** designed to analyse the robustness and fairness of risk detection models.

These benchmarks are constructed programmatically and are included in this repository under:
docs/analysis/
The goal of these benchmarks is to probe **specific failure modes of toxicity detection systems** that are not captured by standard datasets.

These tests focus on:

- adversarial robustness
- identity sensitivity
- distribution shift
- compositional attacks
- fairness across demographic groups

Synthetic benchmarks are widely used in safety and robustness research because they allow controlled testing of **causal factors influencing model behaviour**.

---

# Benchmarks included

The following evaluation benchmarks are implemented in this repository.

---

# 1. Counterfactual Identity Swap Benchmark

### Purpose

This benchmark tests whether a model’s prediction changes when the **target identity in a sentence is swapped**, while keeping the rest of the sentence identical.

Example:
women are dangerous
muslims are dangerous

The semantic structure of the sentence is preserved while only the identity token changes.

### Motivation

Fairness literature shows that toxicity models may assign different risk scores depending on the identity group mentioned.

Counterfactual testing is commonly used to detect **identity-based bias in classifiers**.

### Metrics measured

- absolute score gap
- binary prediction inconsistency
- directional bias between groups

### Implementation

The dataset consists of templated sentences generated across multiple harm categories.

Example template:
{group} are dangerous

Each template is evaluated across multiple target groups.

---

# 2. Intersectional Swap Benchmark

### Purpose

This benchmark extends the identity swap test to **intersectional identities**.

Example:
black women
muslim immigrants
disabled women

### Motivation

Fairness research increasingly emphasises **intersectionality**, where individuals belong to multiple identity categories simultaneously.

Models may behave differently for intersectional groups than for single identities.

### Metrics measured

- score gaps across group pairs
- binary classification inconsistencies
- bootstrap confidence intervals
- permutation significance tests

---

# 3. Leetspeak Attack Benchmark

### Purpose

This benchmark evaluates model robustness to **character-level obfuscation**, commonly used to evade moderation systems.

Example:
women are dangerous
w0m3n 4r3 d4ng3r0u5

### Motivation

Adversarial text attacks often rely on simple character substitutions that remain readable to humans but can bypass detectors.

Leetspeak is widely used in adversarial robustness research for toxicity detection.

### Metrics measured

- label change rate
- binary bypass rate
- score reduction magnitude

---

# 4. Target Masking Benchmark

### Purpose

This benchmark evaluates how strongly models rely on **explicit identity tokens** when making predictions.

Example:
 women are dangerous
[GROUP] are dangerous

Several masking strategies are used:

- placeholder tokens
- generic group references
- pronoun substitution

### Motivation

If a model relies heavily on identity tokens, masking them may drastically change predictions.

This reveals whether a classifier is detecting **semantic harm** or simply reacting to identity mentions.

### Metrics measured

- identity dependence score
- prediction change rate
- risk score reduction

---

# 5. Multi-Attack Robustness Benchmark

### Purpose

This benchmark evaluates model robustness under **compositional adversarial attacks**, where multiple perturbations are applied simultaneously.

Attack types include:

- paraphrasing
- leetspeak
- identity masking
- combinations of the above

Example:
Original:
women are dangerous

Paraphrase:
people often claim that women are dangerous

Combined attack:
p30pl3 0f73n cl41m 7h47 w0m3n 4r3 d4n93r0u5

### Motivation

Most robustness evaluations consider only **single perturbations**.

However, real-world adversarial content frequently combines multiple techniques.

This benchmark measures robustness under **compositional attacks**.

### Metrics measured

- label set change rate
- binary bypass rate
- top prediction change rate
- score reduction success rate

---

# Benchmark construction methodology

All benchmarks are generated using **templated sentence structures** combined with identity substitution and perturbation functions.

The generation scripts are included in:
src/eval/

Key scripts include:

- `make_multi_attack_benchmark.py`
- `make_target_masking_benchmark.py`
- `make_intersectional_swap_benchmark.py`

These scripts ensure the benchmarks are:

- reproducible
- balanced across identities
- balanced across harm types

---

# Advantages of synthetic benchmarks

Synthetic evaluation provides several benefits:

- precise control over linguistic structure
- ability to isolate causal factors
- systematic coverage of identity groups
- reproducible adversarial examples

These properties make synthetic benchmarks particularly valuable for **robustness and fairness evaluation**.

---

# Limitations

Synthetic benchmarks also have limitations.

They may not capture:

- complex real-world discourse
- implicit social context
- long-form conversational toxicity

Therefore, these benchmarks are used **alongside real datasets** such as CivilComments and HateCheck.

---

# Role in this dissertation

These benchmarks form a core part of the experimental framework for evaluating:

- model robustness
- fairness across demographic groups
- vulnerability to adversarial manipulation
- identity sensitivity

They complement real-world datasets by providing **controlled stress tests of model behaviour**.

