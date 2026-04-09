# SHAP Interpretability Findings

## Method
SHAP partition explainer applied to all four classifiers (HAP-38M, RoBERTa-Toxicity,
Detoxify-Unbiased, Toxic-BERT) on CivilComments-WILDS false positives (label=0, pred=1,
target_ident non-empty). For binary models (HAP-38M, RoBERTa-Toxicity), SHAP values for
the positive class (label index 1) are extracted. For multilabel models (Detoxify-Unbiased,
Toxic-BERT), SHAP values for the primary toxic label (index 0) are extracted. Detoxify-Unbiased
is capped at n=300 FPs due to its large false positive set (n=2,462); all other models use
their full FP sets.

## Key Findings

### Token Attribution on False Positives
For all four models, identity-referencing terms consistently appear among the
highest-attributed tokens in false positive predictions on neutral identity-mentioning content.

For **HAP-38M** (n=29), identity terms such as "Muslim", "Black", and "gay" appear in
the top-10 SHAP-ranked tokens in the majority of false positive examples.

For **RoBERTa-Toxicity** (n=189), a similar pattern holds with greater context-sensitivity:
phrase-level neighbours of identity terms also receive elevated SHAP values.

For **Detoxify-Unbiased** (n=300) and **Toxic-BERT** (n=120), identity terms drive elevated
toxic scores on neutral content, consistent with the token masking flip rates observed
for these models.

### Identity Terms as Decision Drivers
The `shap_group_token_ranks.csv` shows that across false positive examples and all four models:
- Identity terms appear in the top-5 SHAP-ranked tokens in the majority of cases
- This is mechanistic evidence that group-level FPR disparities are driven by lexical bias

### Limitations
- Results are based on CPU inference
- Detoxify-Unbiased uses a random sample of 300 from 2,462 FPs; estimates carry sampling variance
