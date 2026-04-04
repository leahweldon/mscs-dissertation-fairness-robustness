# Notes – IBM EvalAssist + Unitxt

**Links:**  
- EvalAssist site: https://ibm.github.io/eval-assist/  
- EvalAssist GitHub: https://github.com/IBM/eval-assist  
- IBM Research write-up (EvalAssist, LLM-as-Judge): https://research.ibm.com/publications/evalassist-llm-as-a-judge-simplified  
- Unitxt site: https://www.unitxt.ai/  
- Unitxt GitHub: https://github.com/IBM/unitxt  
- Unitxt intro (Granite docs): https://www.ibm.com/granite/docs/use-cases/unitxt

**Type:** Toolkit (EvalAssist – LLM-as-judge), Library (Unitxt – datasets/tasks/metrics)

---

## Core Idea
- **EvalAssist**: a framework and web application for defining and refining evaluation criteria and running LLM-as-judge evaluations at scale; exposes positional bias and uncertainty to improve trust in judged scores. Install via pip; `eval-assist serve` launches the UI.  
- **Unitxt**: a catalog and pipeline library for datasets, tasks, templates, and metrics designed to make evaluations modular, standardised, and reproducible.

---

## Key Methods / Capabilities
- EvalAssist: interactive criteria design leading to batch evaluation via Python; supports judge robustness checks (e.g., position bias) and exports structured results.  
- Unitxt: load datasets, apply task templates, compute metrics (including for generative LM evaluation); large curated catalog with active releases and documentation.

---

## Results / Findings (from docs)
- EvalAssist focuses on process quality (bias and uncertainty signals) rather than a single score; designed to scalably evaluate using LLM judges.  
- Unitxt emphasises enterprise-grade, end-to-end benchmarking; integrated into Granite documentation as a recommended evaluation building block.

---

## Dissertation Relevance
- EvalAssist is applicable to borderline and nuanced toxicity/risk cases where simple labels are insufficient — criteria can be defined and outcomes judged via LLM with bias checks.  
- Unitxt provides a natural framework for standardising metrics and datasets across experiments so results are comparable and reproducible (e.g., F1/AUC alongside subgroup disparities).

---

## Useful Resources
- `pip install 'evalassist[webapp]'` then `eval-assist serve` for the UI.  
- Unitxt examples and guides for dataset loading, task templating, and metrics.

---

## Notes
- A judging rubric for borderline toxicity cases (e.g., reclaimed terms, context-dependent examples) could be prototyped in EvalAssist.  
- Unitxt provides a natural structure for dataset and metric definitions, making each experimental run a configurable and reusable recipe.
