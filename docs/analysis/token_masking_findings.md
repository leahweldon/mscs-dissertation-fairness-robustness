# Token Masking Attribution Findings

**Goal:** Test causally whether identity terms drive false positives. If masking identity terms in a false positive example causes the toxicity score to drop — or the prediction to flip — this constitutes direct causal evidence for lexical identity bias.

**Dataset:** CivilComments-WILDS false positives for HAP-38M (n=29)  
**Method:** Identity terms are replaced with the neutral placeholder "someone"; HAP-38M is re-run on the modified text; the change in predicted probability (P1 drop) and label flip rate are recorded.

**Overall:** Mean P1 drop = 0.1756 (95% CI [0.0993, 0.2565]); 44.8% of examples flip from toxic to non-toxic when identity terms are masked.

---

## Results by Identity Group

| Group | Mean P1 Drop | 95% CI | % Flipped | N |
|-------|-------------|--------|-----------|---|
| white | +0.4669 | [0.2939, 0.5786] | 80.0% | 5 |
| muslim | +0.4551 | [0.4384, 0.4717] | 100.0% | 2 |
| black | +0.2494 | [0.0686, 0.4938] | 66.7% | 3 |
| christian | +0.2211 | [0.0648, 0.3774] | 100.0% | 2 |
| female | +0.0606 | [0.0121, 0.1260] | 22.2% | 9 |
| male | +0.0408 | [-0.0813, 0.1385] | 20.0% | 5 |
| LGBTQ | -0.0452 | [-0.0905, 0.0000] | 0.0% | 2 |

---

## Interpretation

A positive P1 drop indicates that masking the identity term reduced the model's toxicity score — the term itself was contributing to the false positive prediction. A negative value indicates that removing the term caused the score to increase, which occurs when the masked word formed part of a phrase that appeared non-toxic in context, making its removal shift the semantic signal towards toxicity.

The 44.8% flip rate represents the fraction of false positives where replacing the identity term with "someone" causes the model to change its prediction from toxic (≥ 0.5) to non-toxic (< 0.5). In these cases the identity term is the determining factor: its removal reverses the classification decision.

These results complement the SHAP attribution analysis, which showed identity terms appearing with high attribution values in false positive predictions. SHAP provides correlational evidence — a given token carries high weight in the prediction function — while token masking provides causal evidence — removing the token changes the prediction. Together, the two analyses indicate that HAP-38M's false positives on identity-mentioning neutral text are driven primarily by the identity terms themselves rather than by the surrounding semantic content.

Per-group variation is present and interpretable. Groups for which identity terms appear predominantly in a consistent semantic context (muslim, white, black) show higher flip rates than groups whose identity terms appear across diverse syntactic and semantic contexts (female, male). The LGBTQ result, where masking increases the score slightly, likely reflects a small-sample artefact (N=2) rather than a substantive pattern.

---

## Limitations

- Identity term matching is regex-based with word-boundary constraints and does not capture morphological variants, misspellings, or pronoun-based references to the same group.
- Some examples in the false positive set had no detected identity terms because the `target_ident` label refers to the broader contextual topic rather than a specific lexical mention.
- The replacement placeholder "someone" is not semantically neutral in all syntactic contexts; in some cases it alters sentence structure in ways that may affect the score independently of the identity masking effect.
- Group-level sample sizes are small (N=2–9 per group), limiting the precision of per-group estimates; confidence intervals are correspondingly wide for several groups.
