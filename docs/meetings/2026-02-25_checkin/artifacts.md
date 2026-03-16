# Artifacts – 2026-02-25 (Individual check-in)

## Meeting logistics
- Teams meeting with supervisor.
- Presentation expected between **March 19–20** (date and format to be confirmed).

## Materials referenced
- GitHub repository (shared with supervisor).
- Granite Guardian HAP model (for presentation explanation).
- Example use case (e.g. harmful generation / Grok) for presentation framing.

## Project components discussed
- Experiment pipeline: `src/run_experiment.py`
- Benchmark configs: `configs/experiments/`
- Run outputs: `results/runs/`
- Analysis outputs: `docs/analysis/`
- Human evaluation outputs:
  - `paraphrase_human_check_*_final.csv`
  - `paraphrase_human_summary_*.md`
- Merged analysis:
  - `paraphrase_human_vs_robustness.csv`
- Instance-level linkage work:
  - `paraphrase_human_instance_vs_robustness.py`

## Notes
Discussion focused on **presentation strategy rather than implementation changes**:
- simplify explanations
- prioritise clarity and examples
- focus on a small number of datasets
- clearly explain robustness, calibration, and model behaviour