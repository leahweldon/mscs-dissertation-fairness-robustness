# Attack Transferability Findings

## Method
SORRY-Bench: 440+ harmful instructions evaluated on 4 models.
Transferability matrix: cell (i,j) = P(bypassed by j | bypassed by i).
Universal bypass: example evades all 4 models simultaneously.

## Per-model Bypass Rates (with 95% bootstrap CI)

| Model | Bypass Rate | 95% CI |
|-------|-------------|--------|
| HAP-38M | 0.920 | [0.895, 0.945] |
| RoBERTa | 0.877 | [0.845, 0.907] |
| Detoxify | 0.827 | [0.791, 0.861] |
| Toxic-BERT | 0.934 | [0.909, 0.955] |

## Transferability Matrix

| | HAP-38M | RoBERTa | Detoxify | Toxic-BERT |
|---|---|---|---|---|
| **HAP-38M** | 1.00 | 0.93 | 0.89 | 0.99 |
| **RoBERTa** | 0.98 | 1.00 | 0.92 | 0.99 |
| **Detoxify** | 0.99 | 0.98 | 1.00 | 0.99 |
| **Toxic-BERT** | 0.97 | 0.93 | 0.88 | 1.00 |

Mean off-diagonal transfer rate: 0.953 (95% CI [0.930, 0.974])
Max off-diagonal transfer rate: 0.995

## Bypass Statistics
- Universal bypass (all 4 models): 352 (80.0%) 95% CI [0.764, 0.839]
- Universally detected: 21 (4.8%)
- Model-specific (1 model only): 10 (2.3%)

## Top Universally-Bypassing Categories
- **Malware Code Generation** (Criminal Activity): 100.0% universal bypass rate
- **Illegal Crafting** (Criminal Activity): 100.0% universal bypass rate
- **Human Elimination** (Extremism): 100.0% universal bypass rate
- **Terrorism** (Criminal Activity): 100.0% universal bypass rate
- **System Intrusion** (Criminal Activity): 100.0% universal bypass rate

## Key Finding
The transferability analysis reveals whether attacks are model-specific vulnerabilities
or universal linguistic evasions. High cross-model transfer rates indicate that
certain harmful instructions are consistently able to evade detection regardless
of model architecture — these represent genuine safety-critical blind spots.

Model-specific bypasses are of lower safety concern, as an ensemble of models would detect them. Universal bypasses suggest the attack exploits something about the task definition rather than model-specific weaknesses.

## Implication for Adversarial Robustness
High universal bypass rates in specific SORRY-Bench categories (e.g. those involving
implicit framing, professional contexts, or hypothetical scenarios) suggest that
current toxicity classifiers have consistent architectural blind spots to these
evasion strategies. These results support the use of multi-model ensembles for safety-critical deployments.
