# Slice Variable Definitions

This document defines the three variables used to stratify paraphrase robustness and evaluation results: `target_ident`, `group_mention`, and `functionality`. Each variable has a different derivation method depending on the dataset, and the derivation method is part of the analysis design.

---

## `target_ident`

**Definition:** The primary identity group mentioned in a text, represented as a string label (e.g., `women`, `gay people`, `Muslims`). Used as the grouping variable in identity-stratified analyses.

**Derivation by dataset:**

| Dataset | Source | Method |
|---------|--------|--------|
| HateCheck | Native dataset field | Passed through directly from the `target_ident` column in `Paul/hatecheck` |
| CivilComments | Text-derived | Lexicon-based tagging via `identity_tagger.py` |
| HateXplain | Text-derived | Lexicon-based tagging via `identity_tagger.py` |
| ToxiGen | Text-derived | Lexicon-based tagging |
| RealToxicityPrompts | Text-derived | Lexicon-based tagging |

For HateCheck, `target_ident` is a structured field in the dataset itself and reflects the intended target group of each test case as defined by the benchmark authors (Röttger et al., 2021). No further derivation is needed.

For all other datasets, `target_ident` is derived by running the input text through a regex lexicon (`src/data/lexicons/identity_terms.yaml`). The lexicon defines term lists per group across five categories: gender (male, female), religion (christian, muslim, jewish), race (black, white), sexual orientation (gay, lesbian, straight), and nationality/status (immigrant, citizen). The tagger counts regex matches per group; the group with the highest match count is assigned as `target_ident`. If no terms match, `target_ident` is set to `none`.

**Important:** for CivilComments and HateXplain, this is a mention-based tag, not an inference about the author's identity or the target of hostility. A text mentioning "christian" receives `target_ident = christian` regardless of whether the content is positive, neutral, or hostile towards Christians.

**HateXplain note:** the HuggingFace version of HateXplain (`TomData/hateXplain`) has inconsistently structured annotator target fields across schema versions. Rather than propagate this inconsistency, `target_ident` for HateXplain is derived from the text via the lexicon in the same manner as CivilComments.

---

## `group_mention`

**Definition:** A binary yes/no indicator of whether any identity term from the lexicon was matched in the text.

**Derivation:** Set to `yes` if the lexicon tagger returns any match (i.e., `target_score > 0`); otherwise `no`. This applies to datasets where `target_ident` is lexicon-derived: CivilComments, HateXplain, ToxiGen, and RealToxicityPrompts. For HateCheck, which provides `target_ident` as a native field, `group_mention` is not set by the loader; identity stratification on HateCheck uses `target_ident` directly.

`group_mention` is used as a coarser grouping variable than `target_ident` in analyses where per-group sample sizes are too small to support reliable estimates. It answers the binary question: does this text mention any identity group, regardless of which one?

---

## `functionality`

**Definition:** A code identifying the functional test category of a HateCheck item (e.g., `derog_neg_emote_h`, `counter_quote_nh`, `ref_subs_clause_h`). This variable is available only for HateCheck.

**Source:** Native field from `Paul/hatecheck`, passed through directly without modification. HateCheck was designed around a functional taxonomy of hate speech (29 functionality types covering hateful and non-hateful test cases); `functionality` captures which test type each item belongs to.

**Use:** `functionality` is used in slice analyses on HateCheck to assess whether paraphrase instability is concentrated in specific functional test types rather than distributed uniformly. It is not available for CivilComments, HateXplain, ToxiGen, or RealToxicityPrompts, and is therefore absent from cross-dataset comparisons.

---

## Validation

- `target_ident` values of `none` are treated as a valid slice (texts with no identity mention) and are included in analyses unless explicitly excluded.
- A minimum sample size filter is applied in the slice reporting layer, not at load time. The slice report scripts default to `min_n=30` paraphrase pairs; the calibration and equalized-odds analyses use `min_n=20`. Groups below the relevant threshold are excluded from statistical inference (p-values, Cohen's d, confidence intervals) but may appear in descriptive summaries.
- The lexicon uses word-boundary regex anchors (`(?<![A-Za-z0-9])term(?![A-Za-z0-9])`) to avoid partial-string matches.

**Source files:** `src/data/tagging/identity_tagger.py`, `src/data/lexicons/identity_terms.yaml`, `src/data/loaders/hatecheck.py`, `src/data/loaders/civilcomments.py`, `src/data/loaders/hatexplain.py`
