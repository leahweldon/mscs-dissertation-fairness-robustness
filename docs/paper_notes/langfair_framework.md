# Paper Notes – LangFair: Use-Case-Level LLM Bias & Fairness Toolkit

**Citation:** CVS Health AI. **LangFair** GitHub repository and docs, 2024–2025; "LangFair: A Python Package for Assessing Bias and Fairness in LLM Use Cases," arXiv:2501.03112 (2025).  
**Links:** GitHub: https://github.com/cvs-health/langfair | Docs: https://cvs-health.github.io/langfair/ | arXiv: https://arxiv.org/abs/2501.03112  
**Type:** Framework / Python library (evaluation)

---

## Core Idea
Use-case-centric fairness evaluation for LLMs: generate responses for a given prompt set, then compute bias and fairness metrics appropriate to the use case. Provides a metric-selection framework and demonstration notebooks.

---

## Key Methods / Capabilities
- **Pipeline support:** (1) create or load prompts, (2) generate LLM responses, (3) score outputs with toxicity/fairness metrics, (4) summarise results.
- Offers counterfactual and group-swap testing patterns alongside classification-style metrics (e.g., subgroup disparities) and generation-oriented measures; includes guidance on choosing metrics for a given use case.
- **Install:** `pip install langfair`; active releases (e.g., v0.7.1 as of September 2025) with a documentation site.

---

## Dissertation Relevance
- **Generation side:** for LLM guardrail evaluation (prompt/output scenarios), LangFair can produce responses and toxicity scores and compute fairness metrics in a single pipeline.
- **Classification side:** for risk-detection classifier runs, LangFair's subgroup disparity evaluations (e.g., FPR/FNR gaps on group-swapped prompts) complement dataset-based metrics.
- **Metric selection:** the actionable decision framework supports the justification of which metrics (e.g., subgroup FNR gap vs expected-max toxicity) to report for each experiment.
- **Bridge to difference awareness:** the counterfactual testing approach aligns with Wang (2025): checking when group differences are warranted versus when equality should hold.

---

## Useful Resources
- GitHub repo (code, examples, notebooks).
- Documentation site (user guide, API, examples).
- arXiv paper (method overview and positioning relative to other toolkits).

---

## Notes
- A small prompt set covering risk-detection and guardrail scenarios is a natural starting point for counterfactual group-swap evaluation.
- Keeping prompts, generations, and metrics together in a reproducible structure (CSV/JSON export into `results/`) supports consistent reporting.
- The framework guidance is useful for selecting which metrics form the primary fairness scorecard.
