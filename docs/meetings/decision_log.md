# Decision Log – Dissertation (Eoin Delaney)

This file records key project decisions made during supervision meetings so that the rationale behind major choices is clearly documented and traceable.
This structure is intended to provide a clear audit trail of project decisions, progress, and supervision guidance throughout the dissertation lifecycle.


## 2025-09-19
- **Decision:** Confirmed dissertation topic “Fairness and Robustness in Risk Detection Models” with Eoin Delaney.
- **Rationale:** Strong fit with prior work in LLM evaluation and interest in responsible AI; project offers fairness, robustness, and distribution shift evaluation opportunities.
- **Impact / Follow-up:** Proceed with supervision registration and begin initial literature review and baseline evaluation pipeline setup.

## 2025-10-07
- **Decision:** Adopt a start-small, reproducible evaluation approach: begin with a small dataset + baseline pipeline, then scale to benchmarks.
- **Rationale:** Early validation reduces risk and enables faster iteration; aligns with good research practice.
- **Impact / Follow-up:** Build pipeline around HAP + a simple baseline; maintain reading tracker + BibTeX; select benchmark datasets after initial setup.

## 2025-10-22
- **Decision:** Focus the dissertation primarily on evaluating fairness and robustness of toxicity/risk detection models rather than training new models.
- **Rationale:** Strong evaluation design and analysis is sufficient for a high-quality dissertation and avoids unnecessary complexity.
- **Impact / Follow-up:** Proceed with HAP as baseline, small datasets first, and scale once pipeline is validated.



## 2025-11-12
- **Decision:** Use IBM Granite Guardian HAP-38M with a RoBERTa toxicity baseline for initial comparative evaluation.
- **Rationale:** Provides an IBM baseline aligned with project brief plus an open baseline for grounded comparison.
- **Impact / Follow-up:** Identify benchmark dataset(s) not used in training; scale beyond toy set; add threshold and probability analysis to evaluation plan.

- **Decision:** Keep default threshold initially, then evaluate threshold sweeps once benchmark data is loaded.
- **Rationale:** Default is adequate for early progress; threshold analysis becomes meaningful on larger datasets and is a strong thesis figure.
- **Impact / Follow-up:** Implement threshold sweep plots (FPR/FNR vs threshold) on benchmark dataset.


## 2025-12-09
- **Decision:** Converge the dissertation narrative around toxicity detection evaluation, with fairness and robustness as the core analytical lenses.
- **Rationale:** Keeps scope focused, defensible, and feasible while allowing deep evaluation and strong write-up.
- **Impact / Follow-up:** Prioritise benchmark dataset selection, threshold/calibration analysis, and clear toxicity definition grounded in literature.

- **Decision:** Make calibration and thresholding a first-class part of the evaluation.
- **Rationale:** Threshold choice impacts false positive harms and fairness gaps, and produces strong reportable figures.
- **Impact / Follow-up:** Implement threshold sweep plots (F1/FPR/FNR vs threshold) and calibration curves on benchmark dataset.


## 2026-02-03
- **Decision:** Transition from extended toy dataset to benchmark dataset(s) as the primary evaluation evidence.
- **Rationale:** Benchmarks improve credibility and comparability for the second reader and reduce criticism risk.
- **Impact / Follow-up:** Select 1–2 Hugging Face datasets with group labels; run pipeline and report tables/plots.

- **Decision:** Consider adding a third “comparator” model (prompted LLM judge or other baseline) if it strengthens analysis without scope creep.
- **Rationale:** Three-model comparisons reduce “A vs B” limitations and can reveal systematic differences.
- **Impact / Follow-up:** Prototype one additional model path and decide based on feasibility and interpretability.

