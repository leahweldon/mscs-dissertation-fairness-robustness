# Paper Notes – The Measure and Mismeasure of Fairness

**Citation:** Corbett-Davies, S., Gaebler, J. D., Nilforoshan, H., Shroff, R., & Goel, S. (2023). *Journal of Machine Learning Research*, 24(312), 1–117.  
**Link:** https://jmlr.org/papers/v24/22-1511.html  
**Type:** Journal article (critical review / theoretical)

---

## Core Idea
A comprehensive critical review of group fairness criteria in machine learning. Argues that most statistical fairness definitions are poorly motivated and can produce worse outcomes for the groups they are intended to protect. Proposes a decision-theoretic framework as an alternative grounding for fairness analysis.

---

## Key Methods
- Reviews six widely used fairness criteria (demographic parity, calibration, equalised odds, etc.) through a decision-theoretic lens.
- Demonstrates that optimising for group fairness metrics can harm the groups in question when decisions have real-world utility consequences.
- Proposes grounding fairness decisions in welfare economics and decision theory rather than statistical parity constraints.
- Illustrated through case studies in criminal justice risk assessment and medical diagnosis.

---

## Results / Findings
- No single statistical fairness metric reliably improves outcomes for disadvantaged groups across all deployment contexts.
- Calibration is the most defensible criterion in high-stakes prediction settings, but even calibration can mask discriminatory outcomes.
- The choice of fairness criterion is fundamentally a normative choice that cannot be resolved by data alone.

---

## Dissertation Relevance
- Provides critical theoretical context for the fairness evaluation. The project reports multiple metrics (FPR gap, FNR gap, calibration) rather than optimising a single criterion, which is consistent with the position this paper argues.
- The impossibility framing (no single criterion is universally appropriate) motivates why the mitigation analysis reports trade-offs rather than a single recommended configuration.

---

## Useful Resources
- JMLR: https://jmlr.org/papers/v24/22-1511.html

---

## Notes
- An earlier version circulated as an arXiv preprint (1808.00023) since 2018; the JMLR version (2023) adds three additional co-authors and substantially expanded analysis.
- The paper is deliberately critical of the fairness literature; it is most useful as a framing reference rather than a methodological source.
