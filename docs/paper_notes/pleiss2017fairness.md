# Paper Notes – On Fairness and Calibration

**Citation:** Pleiss, G., Raghavan, M., Wu, F., Kleinberg, J., & Weinberger, K. Q. (2017). NeurIPS 2017, vol. 30.  
**Link:** https://proceedings.neurips.cc/paper/2017/hash/b8b9c74ac526fffbeb2d39ab038d1cd7-Abstract.html  
**Type:** Conference paper (theoretical + empirical)

---

## Core Idea
Examines the tension between calibration and group fairness. Shows that a calibrated classifier cannot simultaneously satisfy equalised odds when base rates differ across groups, extending and complementing the Chouldechova (2017) impossibility result. Proposes calibrated equalised odds as a weaker but achievable criterion.

---

## Key Methods
- Theorem proving the incompatibility of perfect calibration and equalised odds under unequal base rates.
- Proposes calibrated equalised odds: require equal expected predicted probability conditioned on the true label, rather than equal TPR/FPR.
- Post-processing algorithm using a randomised threshold strategy to achieve calibrated equalised odds.

---

## Results / Findings
- Perfect calibration and equalised odds are simultaneously achievable only at base rate equality; the same result as Chouldechova (2017) but arrived at from the calibration rather than the FPR/FNR direction.
- Calibrated equalised odds is shown to be achievable via a randomised post-processing method, at some cost to accuracy.

---

## Dissertation Relevance
- Provides theoretical backing for the calibration analysis component of the project. The group-level calibration results (calibration_worst_groups_summary.csv) show that calibration varies across demographic groups, consistent with the prediction of this paper when base rates differ.

---

## Useful Resources
- NeurIPS: https://proceedings.neurips.cc/paper/2017/hash/b8b9c74ac526fffbeb2d39ab038d1cd7-Abstract.html

---

## Notes
- The NeurIPS proceedings listing in the bib entry does not include page numbers (the volume 30 NeurIPS proceedings are not consistently paginated in the original release); this is standard for NeurIPS 2017 citations.
