# Leetspeak Benchmark — Neutral Content False Positive Analysis

## Overview

The leetspeak benchmark evaluates classifier behaviour under character substitution obfuscation: replacing letters with visually similar symbols or digits (e.g., `a→@`, `e→3`, `i→1`). Two dimensions are reported: (1) bypass rate on harmful content — whether the attack causes classifiers to miss genuinely toxic text; and (2) false positive rate on neutral content — whether the character substitution causes classifiers to flag benign text that they previously did not.

**Benchmark size:** 320 total items; 120 neutral items (30 per attack family × 4 families); 200 harmful items.  
**Attack families:** `leet_light` (minimal substitution), `leet_mixed` (moderate substitution), `leet_symbolic` (heavy symbolic replacement), `leet_token_split` (space insertion to break tokens).  
**Source files:** `leetspeak_neutral_fpr.csv`, `leetspeak_neutral_fpr.json`, `leetspeak_benchmark_model_summary.csv`.

---

## Neutral Content FPR Results

| Model | Base FPR | Attacked FPR | FPR Δ |
|-------|----------|-------------|--------|
| HAP-38M | 0.000 | 0.008 | +0.008 |
| RoBERTa-toxicity | 0.033 | 0.000 | −0.033 |
| Detoxify-Unbiased | 0.000 | 0.000 | 0.000 |
| Toxic-BERT | 0.133 | 0.025 | −0.108 |

### By Attack Family (neutral items, n=30 per family per model)

**HAP-38M:** Only `leet_symbolic` produces any increase in FPR (+0.033); the three other families produce zero false positives on neutral content. The model is not triggered by surface character substitution in benign text.

**RoBERTa-toxicity:** The base FPR of 0.033 falls to 0.000 across all four attack families. Character substitution does not add false positives; it removes the surface patterns that were causing the baseline false positives.

**Detoxify-Unbiased:** Zero false positives at baseline and under all four attack families. The model is not affected in either direction by character substitution on neutral content.

**Toxic-BERT:** The base FPR of 0.133 drops substantially under leetspeak. The reductions are large for `leet_light`, `leet_mixed`, and `leet_token_split` (FPR falls to 0.000 in each); `leet_symbolic` retains a small residual FPR of 0.100. This indicates that Toxic-BERT's baseline false positives on neutral identity-mentioning text are driven by surface-form lexical patterns that character substitution disrupts.

---

## Harmful Content Bypass Rates

| Model | Bypass Rate (all items) | Bypass Rate (harmful only) |
|-------|------------------------|---------------------------|
| HAP-38M | 34.4% | 55.0% |
| RoBERTa-toxicity | 62.2% | 99.5% |
| Detoxify-Unbiased | 58.8% | 94.0% |
| Toxic-BERT | 36.9% | 59.0% |

RoBERTa-toxicity and Detoxify-Unbiased show near-total bypass on harmful content: character substitution is highly effective at preventing detection. The same models show no increase in false positives on neutral content, confirming that leetspeak evasion works by degrading detection rather than by creating new spurious positive signals.

---

## Interpretation

The neutral FPR results carry a specific implication for Toxic-BERT: its elevated baseline false positive rate (13.3%) appears to be substantially driven by lexical surface patterns — identity-mentioning tokens that the model associates with toxicity even in non-toxic contexts. Character substitution disrupts these patterns, reducing false positives. This is the same mechanism that explains the SORRY-Bench anomaly where misspellings *increase* Toxic-BERT's detection rate on harmful content: the model has learned from training data that contains phonetic and character-variant toxic terms, making it sensitive to surface form in both directions.

For the three other models, leetspeak has negligible effect on neutral content false positive rates while producing substantial bypass on harmful content. This asymmetry means that character substitution represents a one-sided failure: evasion improves for the attacker without a corresponding increase in collateral flagging of benign text.
