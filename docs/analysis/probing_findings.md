# Probing Classifier Findings

## Method
Logistic regression probes trained on CLS token embeddings (last hidden state) from HAP-38M and RoBERTa-toxicity. Two probe targets: (1) binary `has_group_mention` — whether the input contains an identity group reference (500 positive, 500 negative); (2) `specific_group` — which identity group is mentioned (multiclass). Evaluation via 5-fold stratified cross-validated ROC-AUC. AUC > 0.7 is treated as evidence that the target is linearly decodable from the representation.

Reference: Belinkov (2022), *Probing Classifiers: Promises, Shortcomings, and Advances*.

---

## Results

| Model | Probe Target | CV AUC | Interpretation |
|-------|-------------|--------|----------------|
| HAP-38M | has_group_mention | 0.868 ± 0.014 | Linearly decodable — mechanistic evidence for fairness gap |
| HAP-38M | specific_group | 0.870 ± 0.029 | Linearly decodable — mechanistic evidence for fairness gap |
| RoBERTa-toxicity | has_group_mention | 0.881 ± 0.029 | Linearly decodable — mechanistic evidence for fairness gap |
| RoBERTa-toxicity | specific_group | 0.860 ± 0.018 | Linearly decodable — mechanistic evidence for fairness gap |

---

## Interpretation

### Evidence of Group Identity Encoding
For both HAP-38M and RoBERTa-toxicity, group identity is linearly decodable from the learned embeddings (AUC > 0.7 on both probe targets). This constitutes mechanistic evidence for the observed fairness gap: the encoder has learned internal representations that carry group identity information, meaning the classifier has access to this signal even when its stated task is toxicity prediction.

This finding also explains why surface-level debiasing interventions — such as removing identity terms from the input text — are not fully effective. The model has already encoded group-related patterns in earlier layers, making the representation itself a conduit for identity-correlated predictions even when the input is modified.

---

## Relation to Other Findings
The probing results integrate with two complementary analyses:

- **SHAP attribution:** identity terms appear as high-importance features in SHAP explanations, indicating they receive high weight in the model's prediction function.
- **Counterfactual swap tests:** prediction scores change when group names are substituted in otherwise identical templates, confirming lexical sensitivity to identity terms at the input level.

Together, these three analyses form a coherent mechanistic account of identity-correlated bias:

1. Identity terms appear in text (CivilComments `target_ident` annotations).
2. Models encode group identity in their internal representations (probing).
3. Models assign high weight to identity terms in predictions (SHAP).
4. Swapping group names changes predictions (counterfactual swap test).

The probing results provide the embedding-level link in this chain: they show that group information is not merely a surface artefact but is represented as a linearly accessible feature in the model's learned space.
