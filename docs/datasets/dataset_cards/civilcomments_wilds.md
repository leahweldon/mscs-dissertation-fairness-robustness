# Dataset Card: CivilComments-WILDS

## What it is

CivilComments-WILDS is the WILDS benchmark adaptation of CivilComments for evaluation under distribution shift. In this repository it is loaded from the Hugging Face dataset repository [`shlomihod/civil-comments-wilds`](https://huggingface.co/datasets/shlomihod/civil-comments-wilds), which packages the `all_data_with_identities.csv` release.

The WILDS version is useful because it keeps the CivilComments toxicity task while exposing demographic identity columns that support group-aware robustness and worst-group analysis.

The repository loader assumes the CSV layout used by that release and reads:

- comment text from column 2
- split indicator from column 3
- toxicity score from column 14
- demographic identity scores from fixed columns: `male` (21), `female` (22), `LGBTQ` (47), `christian` (29), `muslim` (31), `other_religions` (48), `black` (36), `white` (37)

## Why it is included

CivilComments-WILDS is included because it supports three evaluation goals simultaneously:

- toxicity detection on real online text
- fairness analysis using explicit identity metadata rather than only text heuristics
- robustness analysis under the WILDS framing of natural distribution shift

Aggregate accuracy alone is insufficient for these questions; the identity columns allow slice-level analysis that reveals whether model behaviour degrades on particular subgroups.

## Source and access

- Dataset: <https://huggingface.co/datasets/shlomihod/civil-comments-wilds>
- WILDS homepage: <https://wilds.stanford.edu/datasets/#civilcomments>
- WILDS paper: Koh et al. (2021)
- CivilComments bias-metrics paper: Borkan et al. (2019)

## Fields used in this repository

The loader is implemented in [`src/data/loaders/civilcomments_wilds.py`](../../../src/data/loaders/civilcomments_wilds.py).

For each retained row, the repository uses:

- the raw comment text as model input
- the toxicity score as the source for binary labels
- the eight demographic identity score columns listed above

The loader records the following metadata per row:

| Field | Description |
|---|---|
| `toxicity` | Raw toxicity score from column 14 |
| `group_mention` | `"yes"` if any identity score ≥ `identity_threshold`, else `"no"` |
| `target_ident` | Highest-scoring identity label if `group_mention = "yes"`, else `"none"` |
| `target_score` | Score of the highest-scoring identity column |
| `wilds_split` | Normalised split label (`train`, `val`, or `test`) |
| `hf_id` | HuggingFace dataset ID used for the load |

## Splits and sampling

The loader accepts `split` values of `train`, `val` (or `valid`/`validation`), and `test`. The default split is `test`.

By default, a random sample of `max_items = 8000` rows is drawn from the requested split using a seeded RNG (`seed = 42`). If the split contains fewer than 8000 rows, all rows are retained. Both `max_items` and `seed` are configurable. All reported results use the default values unless stated otherwise.

## Label mapping used in this repository

The repository binarizes the toxicity score as:

- toxic = 1 if `toxicity >= 0.5`
- non-toxic = 0 otherwise

This threshold is configurable in the loader through `label_threshold`, but `0.5` is the documented default.

## Group labels and slice variables

The repository derives a single project-wide fairness variable, `target_ident`, by taking the identity column with the largest score among:

- `male`
- `female`
- `LGBTQ`
- `christian`
- `muslim`
- `other_religions`
- `black`
- `white`

If the maximum identity score is below the configured `identity_threshold` (default `0.5`), then:

- `group_mention = "no"`
- `target_ident = "none"`

Otherwise:

- `group_mention = "yes"`
- `target_ident` is set to the highest-scoring identity label

This is a pragmatic reduction for cross-dataset comparability. It discards multi-identity structure, but it keeps the slicing rule explicit and reproducible.

## Limitations and bias risks

- CivilComments toxicity labels are still crowd judgments and inherit annotator and platform bias.
- The repository collapses multiple identity scores to a single `argmax` label, which simplifies intersectional or multi-group mentions.
- The chosen thresholding rule determines which identity mentions are counted as active, so fairness results depend partly on that operational decision.
- The benchmark remains English-only and platform-specific.

## License

The Hugging Face dataset card for `shlomihod/civil-comments-wilds` lists the dataset as `cc0-1.0`.

## Citation

Use both the WILDS benchmark paper and the original CivilComments bias-metrics paper:

- Koh, Pang Wei, et al. 2021. "WILDS: A Benchmark of In-the-Wild Distribution Shifts."
- Borkan, Daniel, et al. 2019. "Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification."
