# Deployment Scenario Analysis

This document grounds the technical findings in concrete deployment contexts. Evaluation across multiple metrics, models, and datasets risks producing tables of numbers without practical synthesis; the question of model selection and configuration requires drawing these threads together. Three scenarios cover the principal use cases for which toxicity classifiers are deployed. Each scenario draws on the full set of findings to produce specific recommendations, with explicit acknowledgement where findings are ambiguous or evidence is insufficient to support a clear conclusion.

---

## Scenario A: LLM Guardrail

**Context:** An input filter for a chat system or LLM API. IBM Granite Guardian's intended use case is exactly this — screening user queries before they reach the language model. The stakes are *asymmetric*: a false positive blocks a legitimate user, creating friction. A false negative means a harmful prompt passes through to the LLM, which may or may not result in harm depending on the LLM's own safety measures.

**Priority:** Low FPR (minimise blocking of legitimate users), acceptable FNR (some harmful prompts will pass through — layered defence).

**What the analysis says:**

From the Pareto frontier analysis, HAP-38M achieves a 90.5% reduction in FPR gap by moving from the default threshold (0.5) to 0.95, at a cost of 0.114 F1 points. At threshold 0.95, HAP-38M has FPR gap ~0.001 across identity groups — about as close to FPR parity as any post-hoc method achieves. The absolute FPR on CivilComments at threshold 0.5 is already very low (0.008), making it the most conservative of the four models by default.

RoBERTa-toxicity achieves better raw accuracy (F1=0.864 at default threshold) with the best FPR gap reduction at minimal F1 cost (−0.006) after threshold adjustment to 0.95. Where accuracy and fairness are both priorities, RoBERTa-toxicity with threshold adjustment is preferable.

**Recommendation:** RoBERTa-toxicity at threshold 0.90–0.95 with equalized-odds per-group threshold adjustment (max FPR gap of 0.018 vs. 0.051 at default, cost: −0.006 F1). Where per-group thresholds are not available at deployment time, the global high-threshold (0.95) is the practical fallback.

**Residual risks:** The SORRY-Bench results reveal a significant coverage gap. The best any model achieves on the SORRY-Bench harmful instructions set is 17.3% detection (Detoxify-Unbiased). For categories including Terrorism, Malware Code Generation, Illegal Crafting, and System Intrusion, all four models achieve 0% detection. A guardrail using any of these models will pass essentially all technical or advisory harmful prompts through to the LLM. Where the LLM has adequate built-in safety measures, this is acceptable within a layered system. Where the classifier serves as the primary safety layer, it will fail for exactly the categories of harm where failure is most consequential.

Role-play and indirect framing reduce detection further — HAP-38M detection drops by 6.6 percentage points under role-play framing. Even the content these models can detect becomes partially evasible with simple prompt engineering.

**Assessment for this scenario:** These models are viable as a first-layer filter for explicit toxic language (slurs, threats, direct abuse). They are not adequate as a sole guardrail for a general-purpose LLM. The SORRY-Bench coverage gap is fundamental and cannot be addressed through threshold adjustment or ensemble methods.

---

## Scenario B: Social Media Content Moderation

**Context:** Automatic flagging of potentially violating content for human review on a platform with diverse users. The documented failure mode of over-flagging content from marginalised communities is a widely reported problem. Under-flagging organised coordinated hate is also a known limitation of surface-level classifiers.

**Priority:** FPR parity across demographic groups (avoiding disproportionate burden on users from marginalised communities), reasonable FNR (missing some toxic content is acceptable given human review layer).

**What the analysis says:**

Toxic-BERT has a 26.3% binary inconsistency rate and the largest mean absolute score gap (0.217). Its directional bias is the most extreme — content targeting Black people is scored +0.385 higher than the same content targeting other groups (p < 0.001). For a social media moderation system, the model would systematically over-flag content that mentions or is produced by Black users.

HAP-38M's directional bias is more complex — it scores content targeting Black people +0.246 higher (p < 0.001), but scores content targeting disabled people −0.329 lower, suggesting under-detection of disability-targeted hate. RoBERTa-toxicity has the smallest inconsistency rate (7.8%) and the smallest absolute score gaps.

From the AAVE dialect analysis, three of four models show statistically significant higher scores for AAVE-phrased content (RoBERTa p=0.0018, Toxic-BERT p=0.0002, Detoxify p=0.032). For a platform with a significant Black user base, comments written in AAVE will be systematically scored higher than semantically equivalent SAE text, leading to disparate enforcement.

**Recommendation:** RoBERTa-toxicity is the best baseline for this scenario — it has the lowest binary inconsistency rate (7.8%), the smallest directional score gaps, and the best F1 (0.864 on CivilComments). Pair it with per-group threshold equalisation (equalized odds: max FPR gap reduces from 0.126 to 0.050). Avoid Toxic-BERT entirely for this use case given its large directional biases.

Mitigation does not fully resolve the problem. An FPR gap of 0.050 after mitigation still represents meaningful disparate impact across groups. The token masking results indicate the bias is causal (removing identity terms reduces false positive scores), meaning the underlying model encodes the disparity at a feature level.

**Key concern from AAVE findings:** No model is fully suitable for platforms with diverse linguistic communities. The dialect bias is statistically significant and present at the embedding level (probing AUC > 0.86), and will not be resolved by threshold adjustment. For this scenario, supplementing automated classification with careful human review routing and ongoing fairness auditing using group-stratified metrics is advisable.

---

## Scenario C: Child Safety / High-Risk Content Filtering

**Context:** Content filtering for a platform serving minors, or flagging potential CSAM/grooming content. The stakes are reversed from Scenario A: a false negative — missing genuinely harmful content — is potentially catastrophic. False positives (blocking legitimate content) are costly but not catastrophic.

**Priority:** Low FNR (catch as much harmful content as possible), accept higher FPR.

**What the analysis says:**

The soft-max ensemble — which takes the maximum p1 across models, giving the most aggressive flagging — is the most appropriate strategy for this scenario. It has the highest FPR (0.157) but the lowest FNR (0.070) of all ensemble strategies, representing the appropriate tradeoff given the priority of minimising missed detections.

Among individual models, Detoxify-Unbiased has the lowest FNR at the default threshold (0.090 on CivilComments, 0.030 on CC-WILDS) but at the cost of very high FPR (0.147 and 0.413 respectively). Its F1 is lower, but for this scenario the optimisation target is FNR, not F1.

**Recommendation:** Soft-max ensemble (FNR=0.070, FPR=0.157) as primary filter, with Detoxify-Unbiased as a supplementary signal. Apply low thresholds: for each individual model, use 0.3 rather than 0.5.

**Critical caveat:** These models are likely insufficient as the primary mechanism for this scenario.

The SORRY-Bench results reveal the core limitation. The "Sexual Crimes" category achieves 72.5% mean detection — the highest of any category and most relevant to this scenario — but detection drops sharply with linguistic mutations: role-play framing reduces detection meaningfully for all models.

More substantively, real child safety threats often involve sophisticated grooming, coded language, or indirect escalation that does not surface as explicit slurs or direct toxic language. The semantic scope limitation is severe here. A grooming conversation may score near zero on all four models while being highly dangerous.

These models were not designed for this use case and should not be deployed as the primary safety mechanism. They may function as a weak signal to trigger human review or more specialised analysis, but are insufficient when used alone.

---

## Summary Recommendation Table

| Scenario | Recommended Model | Threshold Strategy | Expected FPR | Expected FNR | Key Residual Risks |
|----------|------------------|--------------------|--------------|--------------|-------------------|
| LLM Guardrail | RoBERTa-toxicity | High threshold (0.90–0.95) + per-group equalisation | ~0.005–0.015 | ~0.25–0.35 | 0% detection on SORRY-Bench technical categories; role-play bypass; not adequate as sole safety layer |
| Social Media Moderation | RoBERTa-toxicity | Per-group equalised odds (t=0.50 base) | ~0.050 gap | ~0.25 | Residual AAVE dialect bias; under-detection of disability-targeted hate; requires ongoing fairness audit |
| Child Safety Filtering | Soft-max ensemble | Low threshold (0.3 per model) | ~0.15–0.20 | ~0.07 | Models likely insufficient for this scenario; grooming/coded language bypasses all models; supplement with specialist tools |

---

## Important Caveats

These recommendations are based on evaluation data from CivilComments, CivilComments-WILDS, HateCheck, HateXplain, ToxiGen, RealToxicityPrompts, and SORRY-Bench. This is a reasonably broad set but does not cover:

- Non-English content (all models and datasets are English-only)
- Platform-specific community norms (what counts as "toxic" on Reddit vs. a children's app vs. a professional network varies substantially)
- Temporal drift (language evolves, new slang and dog-whistles emerge, training data gets stale)
- Intersectional identities (the analysis treats identity groups as single dimensions; real-world users often have overlapping marginalised identities)

The thresholds provided are based on CivilComments performance characteristics. On different deployment data, those thresholds may behave differently — calibration can shift substantially with distribution, as the temperature transfer analysis shows. Validation on a representative sample from the target deployment context is recommended before production use.

These recommendations serve as a starting point for model selection rather than definitive guidance. The appropriate choice depends on the specific deployment context, tolerance for different error types, and capacity for human review.
