# Paper Notes – Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift

**Citation:** Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Lakshminarayanan, B., Snoek, J., Ghahramani, Z., & Sohl-Dickstein, J. (2019). NeurIPS 2019.  
**Link:** https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html  
**Type:** Conference paper (empirical study)

---

## Core Idea
Demonstrates that predictive uncertainty estimates from neural networks — whether from a single model or an ensemble — degrade under dataset shift. As distribution shift increases, calibration worsens and uncertainty estimates become less reliable, even for methods specifically designed to produce calibrated uncertainty.

---

## Key Methods
- Evaluates five uncertainty methods: deterministic neural networks, Monte Carlo Dropout, deep ensembles, variational inference, and stochastic weight averaging.
- Dataset shift induced through controlled corruption of test data (image noise/blur at varying intensities).
- Calibration measured via ECE and log-likelihood; accuracy and NLL also reported.

---

## Results / Findings
- All methods show degrading calibration as shift intensity increases.
- Deep ensembles are the most robust to shift, maintaining better calibration than single-model methods.
- Temperature scaling (fit in-distribution) does not transfer well to shifted data.

---

## Dissertation Relevance
- Directly relevant to the distribution shift component of the calibration analysis. The finding that temperature scaling does not transfer across distributions contextualises the calibration temperature scaling cross-dataset comparison in the project.
- Also motivates treating the CivilComments and CivilComments-WILDS splits as distinct evaluation conditions rather than assuming calibration transfers.

---

## Useful Resources
- NeurIPS proceedings link above.

---

## Notes
- The vision domain results generalise to the NLP setting in qualitative terms: calibration is a property of a specific data distribution, not a global property of the model.
