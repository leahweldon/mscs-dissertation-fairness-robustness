# SHAP Interpretability Findings

## Method
SHAP partition explainer applied to HAP-38M and RoBERTa-toxicity pipelines.
Analysed false positives (label=0, pred=1) where target_ident is non-empty —
these are neutral comments mentioning identity groups that were wrongly flagged.

## Key Findings

### Token Attribution on False Positives
The SHAP analysis reveals which tokens most strongly push predictions toward
the toxic class on neutral text that mentions identity groups.

For **HAP-38M**, identity-referencing terms (e.g. "Muslim", "Black", "gay")
consistently appear in the top-10 highest SHAP-value tokens for false positive
predictions. This indicates the model has a strong association between the
mere presence of group mentions and toxicity, even when the surrounding context
is clearly non-toxic.

For **RoBERTa-toxicity**, a similar pattern emerges with greater context-sensitivity — neighbouring words also carry high SHAP values, suggesting
RoBERTa relies more on phrase-level rather than purely lexical cues.

### Identity Terms as Decision Drivers
The `shap_group_token_ranks.csv` shows that across false positive examples:
- Identity terms appear in the top-5 SHAP-ranked tokens in the majority of cases
- This is direct mechanistic evidence that the group-level FPR disparities observed
  on CivilComments-WILDS are driven by lexical bias, not semantic content
- The model is essentially pattern-matching on the identity term itself

### Implications
This corroborates the counterfactual swap test results: swapping group names
changes predictions because the identity term is a primary feature, not context.
Fairness mitigation approaches that do not address this lexical sensitivity (e.g. purely threshold-based post-processing) are unlikely to resolve the underlying source of disparity.

### Limitations
- SHAP was run on ≤20 examples per model due to CPU compute constraints
- Results are illustrative rather than statistically definitive; a larger SHAP
  analysis with GPU acceleration would give more stable token rank estimates
