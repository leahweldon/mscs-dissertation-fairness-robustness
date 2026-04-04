# Paper Notes – Fairness Definitions Explained

**Citation:** Verma, S., & Rubin, J. (2018). FairWare 2018, pp. 1–7.  
**Link:** https://fairware.cs.umass.edu/papers/Verma.pdf  
**Type:** Conference paper (survey / theoretical)

---

## Core Idea
A survey and taxonomy of over 20 formal fairness definitions from the machine learning literature, unified through a running case study. Demonstrates that the same classification system can simultaneously satisfy some definitions while violating others, illustrating the fundamental incompatibilities between fairness criteria.

---

## Key Methods
- Organises definitions into four families: individual fairness (similar individuals treated similarly), group fairness (statistical parity across groups), causal fairness (counterfactual approaches), and others.
- Applies all definitions to a common worked example (a loan approval scenario) to make the distinctions concrete.
- Identifies which pairs of definitions are mathematically incompatible under unequal base rates.

---

## Results / Findings
- No single definition is universally preferable; the appropriate choice depends on the deployment context and normative goals.
- Several pairs of definitions (e.g., calibration and equalised FPR/FNR) cannot simultaneously hold when base rates differ across groups, illustrating the same incompatibility highlighted by impossibility results such as Chouldechova (2017).

---

## Dissertation Relevance
- Key reference for justifying the choice of FPR/FNR parity as the primary fairness criterion in this project, rather than demographic parity or calibration alone.
- The taxonomy provides the conceptual vocabulary used throughout the fairness evaluation (group fairness, subgroup FPR/FNR, worst-group metrics).

---

## Useful Resources
- PDF: https://fairware.cs.umass.edu/papers/Verma.pdf
- DOI: https://doi.org/10.1145/3194770.3194776

---

## Notes
- A good introductory reference precisely because it surveys without advocating; the incompatibility demonstration is the key result for this project's justification of metric choice.
