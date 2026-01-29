# Notes – IBM EvalAssist + Unitxt

**Links:**  
- EvalAssist site: https://ibm.github.io/eval-assist/  
- EvalAssist GitHub: https://github.com/IBM/eval-assist  
- IBM Research write‑up (EvalAssist, LLM‑as‑Judge): https://research.ibm.com/publications/evalassist-llm-as-a-judge-simplified  
- Unitxt site: https://www.unitxt.ai/  
- Unitxt GitHub: https://github.com/IBM/unitxt  
- Unitxt intro (Granite docs): https://www.ibm.com/granite/docs/use-cases/unitxt

**Type:** Toolkit (EvalAssist – LLM‑as‑judge), Library (Unitxt – datasets/tasks/metrics)

---

## Core Idea
- **EvalAssist**: a framework + web app to **define/refine evaluation criteria** and run **LLM‑as‑judge** at scale; exposes **positional bias** and **uncertainty** to improve trust in judged scores. Install via pip; `eval-assist serve` for the UI.  
- **Unitxt**: a **catalog + pipeline library** for **datasets, tasks, templates, metrics** to make evaluations **modular, standardized, and reproducible**.

*(Refs: EvalAssist site/GitHub; IBM Research article; Unitxt site/GitHub)*

---

## Key Methods / Capabilities
- EvalAssist: interactive criteria design → batch evaluation via Python; supports **judge robustness** (e.g., position bias), and exports structured results.  
- Unitxt: **load datasets**, apply **task templates**, compute **metrics** (incl. for generative LM eval); large curated catalog with active releases and docs.

---

## Results / Findings (from docs)
- EvalAssist: focuses on **process quality** (bias/uncertainty signals) rather than a single score; designed to scalable evaluate with LLM judges.  
- Unitxt: emphasizes **enterprise‑grade, end‑to‑end benchmarking**; integrated into Granite docs as a recommended evaluation building block.

---

## Relevance to My Dissertation
- Use **EvalAssist** for **borderline/nuanced** toxicity/risk cases where simple labels are insufficient—define criteria, then **LLM‑judge** outcomes with **bias checks**.  
- Use **Unitxt** to **standardize** metrics/datasets across experiments so results are comparable and reproducible (e.g., F1/AUC + subgroup disparities).

---

## Useful Resources
- `pip install 'evalassist[webapp]'` then `eval-assist serve` for UI.  
- Unitxt examples/guides for dataset loading, task templating, metrics.

---

## My Thoughts / Next Steps
- Prototype an **EvalAssist judging rubric** for borderline toxicity (e.g., reclaimed terms, context‑dependent cases).  
- Move my **dataset/metric definitions to Unitxt** so each run is a **configurable recipe** I can reuse across models.
