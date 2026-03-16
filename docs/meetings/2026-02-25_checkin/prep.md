# Meeting Prep – 2026-02-25 (Individual check-in)

## Purpose
Update Eoin on the current state of the dissertation codebase and analysis pipeline, especially the benchmark evaluation framework, paraphrase robustness work, human paraphrase validation, and the upcoming March presentation.

## What I planned to cover
- Give a high-level explanation of the dissertation in plain English.
- Walk through the structure of the codebase and experiment pipeline.
- Show how the config-driven run system works and how results are stored reproducibly.
- Explain the benchmark datasets now integrated and why multiple datasets matter.
- Explain the model comparison setup and why multiple detectors are being evaluated.
- Summarise the paraphrase robustness pipeline and the four paraphrase backends:
  - `llm_api`
  - `hf_t5`
  - `rules`
  - `textattack`
- Show how robustness is measured:
  - `flip_rate`
  - `mean_abs_delta`
  - slice-level analysis
  - confidence intervals via bootstrapping
- Show LLM paraphrase cache and token/cost accounting.
- Explain the human paraphrase quality layer:
  - annotation workflow
  - rating schema
  - completed annotated datasets
  - summary outputs and plots
- Explain the merged human-quality vs robustness analysis.
- Explain the current blocker:
  - low match rate in `src/eval/paraphrase_human_instance_vs_robustness.py`
  - likely caused by selecting the wrong robustness CSV rather than joining via `dataset_run` → run directory
- Ask for guidance on presentation structure and what to prioritise for the March check-in presentation.

## Questions I planned to ask
- What level of technical depth should I aim for in the March presentation?
- Should I focus the presentation on a narrow subset of the project rather than trying to show everything?
- Which parts of the work are most worth emphasising to a second reader?
- Should I foreground thresholding and calibration, or keep them secondary to the main robustness story?
- For the presentation, should I pick only 1–2 benchmark datasets and explain them well rather than trying to mention all of them?
- Would a simple demo be worthwhile, or would static examples/plots be enough?
- Do we know the date, time, and format of the presentation yet?
- Is there anything in the current direction that risks becoming too broad and should be trimmed back?

## What I prepared in advance
- A high-level walkthrough of the dissertation codebase.
- A simplified explanation of the project in plain English.
- A demo runbook showing:
  - run directories
  - configs
  - robustness outputs
  - backend comparison summaries
  - CI artifacts
  - human evaluation summaries
  - merged human-vs-robustness outputs
- A codebase map covering:
  - experiment orchestration
  - paraphrase backends
  - evaluation modules
  - visualization modules
  - human annotation workflow
  - current instance-level linkage issue

## Main current status before the meeting
- Config-driven benchmark evaluation pipeline is implemented and working.
- Multiple benchmark datasets are integrated.
- Multiple models are integrated and compared.
- Paraphrase robustness has been run across several datasets/backends.
- Human paraphrase annotation has been completed for:
  - CivilComments
  - HateCheck
  - HateXplain
  - ToxiGen
- Summary-level merge between human paraphrase quality and robustness metrics is working.
- Current main engineering issue is fixing instance-level linking between human annotation rows and robustness outputs.
- RealToxicityPrompts human annotation still remained to be completed.