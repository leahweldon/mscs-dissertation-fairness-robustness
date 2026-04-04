# Decision Log – Dissertation (Eoin Delaney)

This file records key project decisions made during supervision meetings, with rationale and follow-up actions, to provide a traceable audit trail across the dissertation lifecycle.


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

## 2026-02-25
- **Decision:** Prioritise depth over breadth for the interim presentation and final dissertation narrative.
- **Rationale:** The project has expanded significantly; selecting a smaller number of strong experiments and explaining them clearly will lead to a more defensible and higher-quality evaluation.
- **Impact / Follow-up:** Focus presentation and write-up on the most informative datasets, models, and analyses rather than attempting to cover the full experiment grid.

- **Decision:** Structure the presentation around a clear problem framing (why hate/toxicity detection matters) before introducing models and evaluation.
- **Rationale:** The second reader may not have a machine learning background; starting from the task and motivation improves clarity and engagement.
- **Impact / Follow-up:** Begin presentation with real-world motivation (e.g. harms of false positives/negatives), followed by high-level model explanation and evaluation setup.

- **Decision:** Limit detailed dataset coverage to 1–2 benchmark datasets in the presentation.
- **Rationale:** Explaining a small number of datasets clearly is more effective than listing many superficially.
- **Impact / Follow-up:** Select representative datasets and include examples + visualisations to illustrate data and evaluation context.

- **Decision:** Treat robustness and calibration as core evaluation concepts that must be clearly explained in simple terms.
- **Rationale:** These are key analytical contributions and are likely areas of questioning, especially given the second reader’s statistics background.
- **Impact / Follow-up:** Prepare intuitive explanations of robustness and calibration, supported by clear plots and examples.

- **Decision:** Formulate 1–2 explicit research questions and a concise “3-sentence project explanation.”
- **Rationale:** Clear research framing prevents the work from appearing as a collection of experiments without a unifying objective.
- **Impact / Follow-up:** Define research questions that connect robustness, fairness, and model behaviour under perturbation.

- **Decision:** Use visualisations and concrete examples as primary communication tools in the presentation.
- **Rationale:** Plots and examples are easier to interpret than abstract metric descriptions, especially for non-specialist audiences.
- **Impact / Follow-up:** Prioritise inclusion of:
  - example inputs/outputs
  - robustness plots
  - calibration plots

- **Decision:** Keep any live demo lightweight or optional.
- **Rationale:** The presentation is primarily about understanding and explanation, not interface complexity.
- **Impact / Follow-up:** If included, use simple examples or static outputs rather than building a complex demo system.

- **Decision:** Treat the presentation as an opportunity to shape the second reader’s interpretation of the project.
- **Rationale:** Although not graded, it influences how the project is understood before detailed reading.
- **Impact / Follow-up:** Emphasise clarity, confidence, and understanding rather than breadth of implementation.

- **Decision:** Introduce a human paraphrase quality evaluation layer to contextualise robustness metrics.
- **Rationale:** Robustness metrics alone cannot distinguish between model instability and poor paraphrase quality; human evaluation provides necessary validation.
- **Impact / Follow-up:** Implement annotation workflow, export reproducible CSVs, and integrate human-quality summaries into robustness analysis.

## 2026-03-27

- **Decision:** Target approximately 30 pages for the main report, with additional detail in appendices.
- **Rationale:** Clarity and focus matter more than volume; a shorter, well-argued report is better than an exhaustive one.
- **Impact / Follow-up:** Keep the main story in the main report; move supplementary results, extended tables, and additional analyses to appendices.

- **Decision:** Write the dissertation in third person with no contractions.
- **Rationale:** Standard academic writing convention for an MSc dissertation.
- **Impact / Follow-up:** Apply consistently throughout all chapters.

- **Decision:** Use the marking rubric directly to guide the report structure and emphasis.
- **Rationale:** Ensures the dissertation addresses the criteria it will be graded on.
- **Impact / Follow-up:** Review rubric before drafting each section.

- **Decision:** Adopt the following chapter structure: Introduction → Related Work → Methodology → Results → Limitations → Conclusion and Future Work.
- **Rationale:** Standard structure recommended by supervisor; appropriate for an evaluation-focused dissertation.
- **Impact / Follow-up:** Lock down structure before drafting to avoid reorganisation later.

- **Decision:** Include a dedicated limitations section; treat it as important for a high grade.
- **Rationale:** Demonstrates critical awareness of the work and is explicitly valued in the marking criteria.
- **Impact / Follow-up:** Address scope limitations, benchmark limitations, and statistical caveats clearly.

- **Decision:** Aim for 20–50 references; prioritise quality and relevance over volume.
- **Rationale:** Supervisor confirmed this is an appropriate range for a dissertation of this scope.
- **Impact / Follow-up:** Audit references for completeness and relevance during final write-up.

- **Decision:** Do not add new experiments; focus on communicating existing results clearly.
- **Rationale:** All implementation is complete; the remaining work is writing. Adding experiments risks scope creep and time loss.
- **Impact / Follow-up:** Prioritise figure quality, captions, and clear explanation of what was done and found.
