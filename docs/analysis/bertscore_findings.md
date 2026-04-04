# BERTScore Semantic Similarity Findings

## Method
BERTScore F1 computed between original text and paraphrase for 400 examples
(stratified sample: ~100 per backend). Correlated with model flip rate and absolute
score delta to test whether semantic similarity predicts robustness failures.

## Dataset Summary
- Total rows with BERTScore: 400
- Backends: hf_t5, llm_api, rules, textattack
- Mean BERTScore F1: 0.965 ± 0.033
- Overall flip rate: 0.062

## Correlation Results

### BERTScore vs Flip Rate
ρ = -0.252, p = 0.0000
Negative correlation: lower semantic similarity is associated with higher flip rate, consistent with the expectation that less faithful paraphrases are more likely to change the prediction.

### BERTScore vs Absolute Score Delta
ρ = -0.687, p = 0.0000
Negative correlation: lower semantic similarity is associated with larger absolute score change, consistent with the expectation that paraphrases diverging further from the original produce larger shifts in model confidence.

## High-Similarity Flips
8 cases where BERTScore > 0.95 but model still flipped.
These represent the clearest evidence of non-semantic sensitivity in the models —
the paraphrase is nearly identical but the prediction changes. This is attributable
to surface-form sensitivity rather than genuine understanding.

## Per-Backend Patterns
See `bertscore_correlations.csv` for correlation by backend. LLM-generated
paraphrases tend to have higher BERTScore (more faithful to original meaning)
compared to TextAttack or rule-based approaches, yet still produce flips —
suggesting the models are sensitive to phrasing beyond semantic content.

## Implications
The correlations between BERTScore and flip rate/score delta are negative but imperfect: semantic similarity does not fully explain robustness failures. High-similarity pairs (BERTScore > 0.95) still produce prediction changes, indicating that models are sensitive to surface-form variation that semantic similarity metrics treat as equivalent. This is consistent with the SHAP finding that lexical identity terms drive predictions independently of semantic context.
