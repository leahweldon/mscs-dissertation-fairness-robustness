# exp09b — HateCheck Full (Multi-Model)

Dataset:
- HateCheck (3,728 examples)

Models:
- IBM Granite Guardian HAP-38M
- RoBERTa toxicity (s-nlp)
- Detoxify (unbiased)
- DistilBERT toxic

Primary reported results:
- Functionality slices (hap38m, roberta)
- Target identity slices (hap38m, roberta)
- Metrics: F1, FPR, FNR with 95% bootstrap CIs (n=1000)

Notes:
- AUC undefined for single-class slices (expected).
- This experiment constitutes the primary fairness evaluation.
