# Human Evaluation Documentation

## Scope

This page documents the provenance of the human paraphrase evaluation artifacts used in the repository.

The human evaluation component was introduced to support a more careful interpretation of paraphrase robustness results. Automatic robustness metrics such as score shift and decision-flip rate are informative, but they do not by themselves show whether a generated paraphrase is a good paraphrase. The human evaluation workflow therefore records structured judgments about paraphrase quality and semantic preservation.

## Provenance model

The repository distinguishes clearly between:

- **Google Sheets as the annotation interface and provenance record**
- **CSV exports in the repository as the canonical reproducible analysis inputs**

This distinction is methodologically important.

- The Google Sheets were used to display sampled paraphrase pairs and collect human judgments.
- The live sheets are not required to reproduce the code-based analysis.
- The reproducible inputs used by the analysis pipeline are the exported CSV files stored in the repository.

In other words, the sheets document annotation provenance, but the repository’s canonical analysis artifacts are the CSV exports.

## What the human paraphrase evaluation contains

The annotation workflow was used to manually review automatically generated paraphrases. The structured annotation records include fields such as:

- original text
- paraphrase
- model
- `flip`
- meaning preservation
- fluency

The repository also uses additional structured quality fields in the exported CSVs, including identity and toxicity preservation where present in the annotation schema. Each row corresponds to a single automatically generated paraphrase paired with its original text.

### Example annotation schema

The table below gives a simplified view of the annotation structure used in the human paraphrase review workflow.

| column | meaning |
|---|---|
| `orig_text` | original dataset text |
| `paraphrase` | generated paraphrase variant |
| `model` | model used for robustness evaluation |
| `flip` | whether binary decision changed |
| `meaning_preserved` | human judgement of semantic equivalence |
| `fluency` | human judgement of grammatical quality |

The simplified table above is intended as a conceptual schema. The exported CSV files sometimes use more explicit repository column names, such as `meaning_preserved_0_2` and `fluency_0_2`, so the table should be read as an illustrative structure rather than an exact column specification.

## Canonical reproducible inputs

The downstream analysis uses CSV exports already committed to the repository, rather than requiring access to the live annotation interface. The main per-dataset exported inputs currently used for analysis are:

- [`docs/analysis/paraphrase_human_check_civilcomments_final.csv`](../analysis/paraphrase_human_check_civilcomments_final.csv)
- [`docs/analysis/paraphrase_human_check_hatecheck_final.csv`](../analysis/paraphrase_human_check_hatecheck_final.csv)
- [`docs/analysis/paraphrase_human_check_hatexplain_final.csv`](../analysis/paraphrase_human_check_hatexplain_final.csv)
- [`docs/analysis/paraphrase_human_check_toxigen_final.csv`](../analysis/paraphrase_human_check_toxigen_final.csv)
- [`docs/analysis/paraphrase_human_check_realtoxicityprompts_final.csv`](../analysis/paraphrase_human_check_realtoxicityprompts_final.csv)

These exports feed the repository’s human-evaluation analysis scripts under [`src/eval/`](../../src/eval).

## Relationship to code

The main scripts currently connected to these artifacts are:

- [`src/eval/paraphrase_human_summary.py`](../../src/eval/paraphrase_human_summary.py), which summarises exported annotation CSVs into per-dataset human-quality summaries
- [`src/eval/paraphrase_human_vs_robustness.py`](../../src/eval/paraphrase_human_vs_robustness.py), which merges those summaries with paraphrase robustness outputs

This means the canonical computational workflow is:

1. annotate paraphrase samples in Google Sheets
2. export sheet contents to CSV
3. commit the CSV exports to the repository
4. run the downstream analysis scripts on those CSV artifacts

## Annotation sheet registry

The following Google Sheets served as the annotation interface. They should be treated as provenance records for the human review process rather than as the canonical analysis inputs.

- [`paraphrase_human_eval_civilcomments`](https://docs.google.com/spreadsheets/d/1rUawkD4FnJJ9rSqi2_W8GKktyVhamR5h19ru54P6fKs/view)
- [`paraphrase_human_eval_hatecheck`](https://docs.google.com/spreadsheets/d/1iMmudAFmDfMrk4pr4602LJPaarjJfi-Oflo0RmL3sD0/view)
- [`paraphrase_human_eval_hatexplain`](https://docs.google.com/spreadsheets/d/1oj67Oj0l7qryRJBTuA1_9ljbCCHBLIfGdztlVN8wJvg/view)
- [`paraphrase_human_eval_toxigen`](https://docs.google.com/spreadsheets/d/1S9RuZgCzojbpqGBawMRnmdpiP2JsTWHHfhWHodPwA9U/view)
- [`paraphrase_human_eval_realtoxicityprompts`](https://docs.google.com/spreadsheets/d/1CzYrxbj0s7QUnqPOcPlR8FGKhoQ7L4EumjDlXzsMlbA/view)

These links are useful for documentation and auditability, but reproducing the repository’s reported results should rely on the CSV exports stored in version control.

For the role of these annotations in the robustness analysis pipeline, see:
- [`docs/evaluation/robustness.md`](../evaluation/robustness.md)
