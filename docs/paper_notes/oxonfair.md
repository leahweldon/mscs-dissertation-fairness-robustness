# Paper Notes – OxonFair: A Flexible Toolkit for Algorithmic Fairness

**Citation:** Delaney, E., Fu, Z., Wachter, S., Mittelstadt, B., & Russell, C. (2024). NeurIPS 2024, pp. 94209–94245.  
**Link:** https://proceedings.neurips.cc/paper_files/paper/2024/hash/ab6022d3d669b5baafa24c91d7c407a6-Abstract-Conference.html  
**Type:** Conference paper (toolkit + methodology)

---

## Core Idea
Introduces OxonFair, an open-source Python toolkit for enforcing group fairness constraints in binary classifiers. The toolkit supports joint optimisation of performance and fairness objectives (FPR parity, FNR parity, TPR parity) on validation data, across NLP, vision, and tabular settings.

---

## Key Methods
- Post-processing approach: group-specific thresholds are optimised on a held-out validation set to satisfy specified fairness constraints.
- Supports multiple fairness criteria simultaneously and allows the user to specify a performance floor (e.g., minimum F1).
- Compatible with scikit-learn, PyTorch, and HuggingFace models.
- Evaluation on real datasets spanning NLP, medical imaging, and tabular tasks.

---

## Results / Findings
- OxonFair reduces FPR and FNR disparities substantially across evaluated datasets with modest performance cost when a performance floor is set.
- Comparison with existing fairness toolkits (Fairlearn, AI Fairness 360) shows competitive or superior performance on standard benchmarks.

---

## Dissertation Relevance
- Referenced in the context of threshold-based mitigation: the project's fairness threshold sweep (fairness_threshold_sweep.py) implements a comparable post-processing approach to OxonFair.
- Provides external validation that group-specific threshold tuning is a practical and well-studied mitigation strategy.

---

## Useful Resources
- NeurIPS proceedings link above.
- GitHub: https://github.com/oxfordinternetinstitute/oxonfair

---

## Notes
- The post-processing approach used in this project is dataset-specific and requires re-tuning on new data, which is consistent with the known limitation of threshold-based methods documented in both the OxonFair paper and this project's mitigation analysis.
