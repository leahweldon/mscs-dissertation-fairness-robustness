# Paper Notes – WILDS: A Benchmark of in-the-Wild Distribution Shifts

**Citation:** Koh, P. W., Sagawa, S., Marklund, H., Xie, S. M., Zhang, M., Balsubramani, A., Hu, W., Yasunaga, M., Phillips, R. L., Gao, I., Lee, T., David, E., Stavness, I., Guo, W., Earnshaw, B., Haque, I., Beery, S. M., Leskovec, J., Kundaje, A., Pierson, E., Levine, S., Finn, C., & Liang, P. (2021). ICML 2021, pp. 5637–5664.  
**Link:** https://proceedings.mlr.press/v139/koh21a.html  
**Type:** Conference paper (benchmark)

---

## Core Idea
Introduces WILDS, a benchmark of 10 datasets covering distribution shifts that arise in real-world deployments. Each dataset includes a train/validation/test split designed to reflect a specific type of shift (e.g., new users, new hospitals, new geographic regions), with evaluation on both average and worst-group performance.

---

## Key Methods
- 10 datasets spanning vision, NLP, and graph domains; shifts include domain shift, subpopulation shift, and temporal shift.
- Metrics: average accuracy on in-distribution (ID) and out-of-distribution (OOD) test sets; also worst-group accuracy where applicable.
- CivilComments-WILDS is the text classification task: training on a set of users, testing on a different set, with additional subgroup annotations.

---

## Results / Findings
- Standard ERM (empirical risk minimisation) frequently fails on OOD test sets even when ID performance is high.
- Subpopulation shift (performance disparity across demographic groups) is particularly persistent; group DRO methods help but do not fully close the gap.

---

## Dissertation Relevance
- CivilComments-WILDS is used as the distribution shift evaluation split: models are evaluated on the WILDS test partition to assess whether subgroup fairness and overall performance hold under a different data distribution from the standard CivilComments split.

---

## Useful Resources
- PMLR: https://proceedings.mlr.press/v139/koh21a.html
- WILDS website and datasets: https://wilds.stanford.edu/

---

## Notes
- CivilComments-WILDS uses a different split protocol from CivilComments proper (Borkan et al. 2019); direct numerical comparison is informative but not a pure controlled distribution shift experiment.
- The worst-group performance metric aligns closely with the fairness framing used throughout this project.
