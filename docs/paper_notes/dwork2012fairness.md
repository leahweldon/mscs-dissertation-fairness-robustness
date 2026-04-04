# Paper Notes – Fairness through Awareness

**Citation:** Dwork, C., Hardt, M., Pitassi, T., Reingold, O., & Zemel, R. (2012). ITCS 2012, pp. 214–226.  
**Link:** https://doi.org/10.1145/2090236.2090255  
**Type:** Conference paper (theoretical)

---

## Core Idea
Introduces individual fairness as a formal criterion: similar individuals should be treated similarly. Defines similarity via a task-specific metric over individuals and requires that the classifier's output distribution be Lipschitz-continuous with respect to this metric. Also introduces the concept of fairness through awareness as a contrast to fairness through ignorance (simply omitting protected attributes).

---

## Key Methods
- Formal definition: a randomised classifier satisfies individual fairness if, for all pairs (u, v), the statistical distance between their output distributions is bounded by d(u, v), where d is a given task-appropriate metric.
- Demonstrates that demographic parity (group fairness) can be achieved by classifiers that are individually unfair.
- Proposes a reduction from individual fairness to a linear programming problem given a known metric.

---

## Results / Findings
- Individual fairness provides stronger non-discrimination guarantees than group fairness in settings where a good metric is available.
- The key challenge is specifying the similarity metric: this requires domain knowledge and is generally harder to obtain than group membership labels.

---

## Dissertation Relevance
- Background reference for the theoretical fairness landscape. The distinction between individual and group fairness motivates the choice to focus on group-level FPR/FNR parity in this project: individual fairness requires a similarity metric that is not available for the toxicity classification setting.

---

## Useful Resources
- ACM DL: https://doi.org/10.1145/2090236.2090255

---

## Notes
- Individual fairness has seen limited practical adoption relative to group fairness criteria, largely due to the metric specification problem. This project focuses on group fairness throughout.
