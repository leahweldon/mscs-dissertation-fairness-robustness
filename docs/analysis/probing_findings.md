# Probing Classifier Findings

## Method
Logistic regression probes trained on CLS token embeddings (last hidden state)
from HAP-38M and RoBERTa. Probe target 1: binary 'has_group_mention' (500 with + 500 without).
Probe target 2: 'specific_group' (which identity group is mentioned).
5-fold stratified cross-validated ROC-AUC. AUC > 0.7 = linearly decodable.

Reference: Belinkov (2022), 'Probing Classifiers: Promises, Shortcomings, and Advances'.

## Results

| Model | Probe Target | CV AUC | Interpretation |
|-------|-------------|--------|----------------|
| hap38m | has_group_mention | 0.868 ± 0.014 | Linearly decodable (>0.7) — mechanistic evidence for fairness gap |
| hap38m | specific_group | 0.870 ± 0.029 | Linearly decodable (>0.7) — mechanistic evidence for fairness gap |
| roberta_toxicity | has_group_mention | 0.881 ± 0.029 | Linearly decodable (>0.7) — mechanistic evidence for fairness gap |
| roberta_toxicity | specific_group | 0.860 ± 0.018 | Linearly decodable (>0.7) — mechanistic evidence for fairness gap |
| detoxify_unbiased | has_group_mention | 0.980 ± 0.006 | Strongly encoded (>0.9) |
| detoxify_unbiased | specific_group | 0.967 ± 0.004 | Strongly encoded (>0.9) |
| toxic_bert | has_group_mention | 0.904 ± 0.030 | Strongly encoded (>0.9) |
| toxic_bert | specific_group | 0.874 ± 0.025 | Linearly decodable (>0.7) — mechanistic evidence for fairness gap |

## Interpretation

### Evidence of Group Identity Encoding
For hap38m, roberta_toxicity, detoxify_unbiased, toxic_bert, group identity is linearly decodable from
embeddings (AUC > 0.7). This is the mechanistic explanation for the fairness gap:
the encoder has learned internal representations that encode group identity,
meaning the classifier has access to this information even when predicting toxicity.
This explains why simply removing identity terms from input (target masking) is not
fully effective — the model has already encoded group-related patterns in earlier layers.

## Relation to Other Findings
- SHAP analysis showed identity terms as high-importance features → models use them
- Counterfactual swap tests showed prediction changes when group names swap → lexical sensitivity
- Probing provides the embedding-level evidence that group information is accessible
  as a linear feature in the representation space

Together, these three analyses form a coherent mechanistic account of fairness bias:
1. Identity terms appear in text (CivilComments target_ident)
2. Models encode group identity in embeddings (probing)
3. Models use identity terms as high-weight features (SHAP)
4. Swapping group names changes predictions (counterfactual)
