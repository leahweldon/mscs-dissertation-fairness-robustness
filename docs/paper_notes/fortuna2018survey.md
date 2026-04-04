# Paper Notes – A Survey on Automatic Detection of Hate Speech in Text

**Citation:** Fortuna, P., & Nunes, S. (2018). *ACM Computing Surveys*, 51(4), 1–30.  
**Link:** https://doi.org/10.1145/3232676  
**Type:** Journal article (survey)

---

## Core Idea
A comprehensive survey of automatic hate speech detection covering definitions, datasets, features, and machine learning approaches up to 2018. Provides a taxonomy of hate speech types and discusses the challenges of cross-dataset generalisation, annotation quality, and definition inconsistency.

---

## Key Methods (survey scope)
- Reviews over 60 papers and datasets from the field.
- Taxonomy of hate speech: direct/explicit vs indirect/implicit, targeted groups, severity levels.
- Summarises feature engineering approaches (n-grams, lexicons, sentiment, embedding-based) and classifiers (SVM, logistic regression, LSTM, CNN).

---

## Results / Findings (from surveyed literature)
- No consensus definition of hate speech exists across datasets and papers; this makes cross-dataset evaluation and comparison unreliable.
- Models trained on one dataset frequently fail to generalise to others, even within the same language.
- Implicit and coded hate speech is consistently harder to detect than explicit slurs.

---

## Dissertation Relevance
- Provides the taxonomic and methodological backdrop for the dissertation's hate speech detection evaluation. The survey's observations about implicit hate speech difficulty and cross-dataset generalisation failure are directly evidenced by the results in this project.
- The definition inconsistency finding motivates the use of multiple datasets (HateCheck, HateXplain, CivilComments) rather than a single evaluation corpus.

---

## Useful Resources
- DOI: https://doi.org/10.1145/3232676

---

## Notes
- Covers the pre-transformer era; the broader findings about implicit hate speech, annotation variability, and cross-dataset failure remain relevant despite architectural advances.
