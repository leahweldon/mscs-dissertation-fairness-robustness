# Paper Notes – On Calibration of Modern Neural Networks

**Citation:** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). ICML 2017, pp. 1321–1330.  
**Link:** https://proceedings.mlr.press/v70/guo17a.html  
**Type:** Conference paper (methodology)

---

## Core Idea
Demonstrates that modern deep neural networks are poorly calibrated despite high accuracy: they are systematically overconfident. Proposes temperature scaling as a simple, effective post-hoc calibration method, and introduces the Expected Calibration Error (ECE) as a standard evaluation metric.

---

## Key Methods
- **ECE:** partitions predictions into M equal-width bins by confidence; computes the weighted average of |accuracy − confidence| across bins. Standard in this project: 10 bins.
- **Reliability diagram:** plots mean confidence vs mean accuracy per bin; a perfectly calibrated model falls on the diagonal.
- **Temperature scaling:** divides logits by a learned scalar T before softmax; T > 1 reduces confidence (makes the model less certain). Fitted by minimising NLL on a held-out calibration set.
- Compares temperature scaling against Platt scaling, isotonic regression, and histogram binning.

---

## Results / Findings
- ResNet and DenseNet models trained on CIFAR and ImageNet are significantly overconfident; ECE increases with model depth.
- Temperature scaling matches or outperforms more complex post-hoc calibration methods while adding only a single parameter.

---

## Dissertation Relevance
- Primary reference for the calibration evaluation methodology. ECE and the reliability diagram are the primary outputs of the calibration analysis (calibration_model_ece_plot.png, calibration_reliability_diagram.png).
- Temperature scaling is evaluated as a post-hoc calibration intervention in the calibration experiments (calibration_temperature_comparison.csv).

---

## Useful Resources
- PMLR: https://proceedings.mlr.press/v70/guo17a.html

---

## Notes
- The ECE computation here uses 10 equal-width bins on CivilComments (n=6000), consistent with the standard implementation. Bin width and n affect ECE values; these choices are documented in results_map.md.
