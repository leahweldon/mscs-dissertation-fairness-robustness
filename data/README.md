Datasets are **not** stored in git (size/licensing/privacy). They are downloaded locally
(on SLS GPUs) or on the Callan cluster when needed. Scripts/notebooks fetch them on demand.

Planned evaluation datasets:
- HateXplain — hate-speech with target-group labels and rationales.
- CivilComments-WILDS — toxicity with subgroup attributes; supports distribution shift analysis.
- HateCheck — functional test suite (edge/non-hate confounders) for robustness diagnostics.

Storage locations (local):
- Raw data:   data/raw/<dataset_name>/
- Processed:  data/processed/<dataset_name>/
- Cache:      data/cache/

Notes:
- Respect each dataset's licence.
- Do not upload raw data to GitHub, Overleaf, or public drives.
- Include small *samples only* in `data/samples/` for unit tests if required.
