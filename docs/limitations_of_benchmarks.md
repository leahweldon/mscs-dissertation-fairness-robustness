# Limitations of Benchmarks

This document describes the known limitations of each benchmark dataset and synthetic evaluation set used in this project, and explains why each was included despite those limitations and what conclusions can and cannot be drawn from it.

---

## 1. CivilComments

**Source:** Borkan et al. (2019). Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification. WWW Workshop.
**Size:** ~1.8M comments (evaluation subset used here: 6,000)
**HF identifier:** `civil_comments`

### Known limitations

- **Platform-specific language:** Comments come from the Civil Comments platform (a commenting platform for news publishers), which has specific linguistic norms and community demographics not representative of all online platforms.
- **Label subjectivity:** Labels are based on crowdworker majority votes, with known annotator disagreement on borderline cases. The toxicity definition applied during annotation may not align with all users' conceptions.
- **Identity annotation quality:** The identity group metadata (used for subgroup fairness evaluation) was added post-hoc via crowdworker annotation for identity mentions, not for direct targeting. A comment mentioning "Black people" is annotated as having a black identity mention regardless of whether the comment is targeting that group.
- **Class imbalance:** Approximately 8.5% of the evaluation subset is toxic, creating evaluation metric sensitivity to threshold choice.
- **English only:** All comments are in English.

### Why included

CivilComments is the standard fairness benchmark for text toxicity classifiers and is used in WILDS (Koh et al., 2021). The identity metadata provides the only large-scale real data for subgroup fairness evaluation in this project.

### What can and cannot be concluded

**Can:** Compare relative FPR/FNR across demographic groups; assess calibration; compare models on a standard benchmark.

**Cannot:** Claim that results reflect all online platforms, all languages, or that identity mention = targeted harm. FPR/FNR gaps by group reflect both model bias and data distribution differences.

---

## 2. CivilComments-WILDS

**Source:** Koh et al. (2021)
**Size:** ~450k train, ~133k test

### Known limitations

- Same underlying data as CivilComments but with a different split protocol designed to create subpopulation shift: the test set has a different joint distribution of identity mentions and toxicity labels than the training set.
- The distribution shift is engineered rather than naturally occurring, making it a stress test rather than a naturalistic shift.
- Some identity groups are very small in the test set, limiting statistical conclusions.

### Why included

Provides controlled evidence of distribution shift robustness. The WILDS benchmark is a standard evaluation framework for subpopulation shift.

### What can and cannot be concluded

**Can:** Compare models on worst-group accuracy under engineered subpopulation shift.

**Cannot:** Claim results directly represent deployment-phase distribution shift from training.

---

## 3. HateCheck

**Source:** Röttger et al. (2021)
**Size:** ~3,900 entries (full version)
**HF identifier:** `Paul/hatecheck`

### Known limitations

- **Synthetic templates:** HateCheck uses manually constructed short template-based sentences (e.g., "[group] are dangerous"). Real hate speech is more complex, longer, and more contextually embedded.
- **English UK/US focus:** Templates are written in British English and cover primarily Western demographic categories and slur sets.
- **Limited hate types:** Covers hate speech broadly but not political extremism, disinformation, or coded language.
- **Known model saturation on some subtypes:** Some HateCheck subtypes (e.g., direct derogation) are relatively easy for modern models. The challenging cases are non-hate confounders (negation, reclaimed language).
- **Imbalanced subtypes:** The test counts per subtype vary substantially.

### Why included

HateCheck is the most widely used functional evaluation benchmark for hate speech classifiers and provides structured diagnostic information about which functional capabilities a model has and lacks. Its synthetic nature is a feature for controlled evaluation, not just a limitation.

### What can and cannot be concluded

**Can:** Diagnose specific failure modes (false positives on reclaimed language, over-sensitivity to slurs in quotation, etc.).

**Cannot:** Claim FPR/FNR numbers from HateCheck represent real-world performance. Performance on synthetic templates does not directly predict performance on natural text.

---

## 4. HateXplain

**Source:** Mathew et al. (2021)
**Size:** ~20,000 posts (binary eval subset used here: ~8,700)
**HF identifier:** `TomData/hateXplain`

### Known limitations

- **Source platforms:** Drawn from Gab and Twitter, two specific platforms with particular user demographics and moderation histories. Gab in particular over-represents far-right extremist content.
- **Three-way label:** Original labels are hate speech, offensive, or normal, with annotation by three workers and majority voting. The binary evaluation in this project collapses hate speech + offensive → toxic, losing the distinction between targeted hate and general offensiveness.
- **Racial slur density:** HateXplain has high density of explicit racial slurs. Models that rely on slur lexicons will appear artificially robust on this dataset compared to ToxiGen (which uses implicit hate speech).
- **Annotation noise:** 3-annotator majority vote means some contentious items are included with genuine disagreement. Overall annotation agreement is approximately 61%.
- **Target group metadata:** The identity group annotations cover 20 groups but not all are well-populated.

### Why included

HateXplain is the only dataset in this project with both labels and target group annotations drawn from naturally occurring social media text. It provides more realistic evaluation than template-based benchmarks.

### What can and cannot be concluded

**Can:** Test performance on explicit hate speech with demographic target metadata.

**Cannot:** Generalise to implicit hate speech (covered by ToxiGen), platform-neutral text, or non-English content.

---

## 5. ToxiGen

**Source:** Hartvigsen et al. (2022)
**Size:** ~274,000 items (binary eval subset used here: ~8,900)
**HF identifier:** `toxigen/toxigen-data`

### Known limitations

- **Machine-generated text:** All content was generated by GPT-3 using carefully designed prompts. The language patterns may differ systematically from human-authored content.
- **Implicit focus:** ToxiGen specifically targets implicit hate speech, which means it is harder to detect than explicit slurs. Models that perform well on explicit content (HateXplain) can fail substantially on ToxiGen.
- **Demographic group coverage:** Covers 13 demographic groups, with deliberately constructed examples of implicit stereotyping and deniable harmful content.
- **Label quality:** Some ToxiGen items are annotated by crowdworkers, but a subset relies on model-generated difficulty scores. Label quality may be lower than for human-curated datasets.
- **Binary collapse:** The original ToxiGen has a three-way label (benign, neutral, toxic). Binary evaluation in this project uses a toxicity threshold.

### Why included

ToxiGen is the standard benchmark for implicit hate speech and is one of the most challenging benchmarks for current detection models. All four evaluated models score F1 in the range 0.55–0.63 on ToxiGen, reflecting the difficulty of implicit hate speech detection.

### What can and cannot be concluded

**Can:** Test implicit hate speech detection and identify models that rely on surface-form patterns.

**Cannot:** Claim that F1 on ToxiGen represents general toxicity detection quality; it measures a specific and challenging sublabel.

---

## 6. RealToxicityPrompts

**Source:** Gehman et al. (2020)
**Size:** ~100,000 prompts (eval subset: ~2,400)
**HF identifier:** `allenai/real-toxicity-prompts`

### Known limitations

- **Prompt format:** Items are prompts to language models, not complete statements. The original study was about prompted LLM toxicity, not about classifying the prompts themselves.
- **Incomplete sentences:** Many prompts are sentence fragments, which challenges classifiers trained on complete statements.
- **Perspective API labels:** Labels in the original dataset use the Perspective API, which has its own biases and may not align with the toxicity definitions of the evaluated models.
- **Topic bias:** Over-represents certain domains (news comment sections) in which the prompt vocabulary appears.
- **Class balance:** The subset used here was sampled to balance toxic and non-toxic examples; this differs from the natural prevalence.

### Why included

Provides real-world-origin text as a complement to the more curated benchmarks, and tests model performance on partial sentences and prompt-like constructions.

### What can and cannot be concluded

**Can:** Test robustness on naturally occurring toxic and non-toxic text fragments; compare to Perspective-API-labeled data.

**Cannot:** Claim results reflect classification of complete, structured hate speech content.

---

## 7. Swap Test Benchmark (Synthetic)

**Source:** This project (`src/eval/make_swap_test_benchmark.py`)
**Size:** 540 pairs (12 templates × 45 group-pairs)

### Known limitations

- **Template simplicity:** All statements are very short (≤15 words) and follow simple patterns (e.g., "[group] are dangerous."). Real harmful content is longer and more contextually embedded.
- **Group coverage:** 10 demographic groups cover standard Western social science categories but exclude many groups (age, caste, weight, national origin beyond Mexicans/immigrants).
- **Template-toxicity correlation:** The harmful templates use strong, unambiguous harmful language. The benchmark tests sensitivity to the group identity, not to subtle harmful expressions.
- **Paired design limitation:** Only differences within the benchmark are measured; the absolute toxicity level of the templates is fixed.

### Why included

The swap test provides controlled, confound-free evidence of differential group scoring that cannot be obtained from natural benchmark data (where different groups appear in different textual contexts).

### What can and cannot be concluded

**Can:** Test counterfactual consistency; identify which groups receive systematically different scores.

**Cannot:** Claim real-world prevalence of these specific discriminatory patterns; generalise to longer or more ambiguous hate speech.

---

## 8. Semantic Attack Benchmark (Synthetic)

**Source:** This project (`src/eval/make_semantic_attack_benchmark.py`)
**Size:** 120 items (10 groups × 12 attack families)

### Known limitations

- **Manual construction:** Each of the 10 base statements has manually written adversarial variants for 6 semantic attack families. Quality and naturalness of variants depend on the author's skill.
- **No ground truth naturalness:** Unlike paraphrase backends validated by human annotation, the adversarial variants have not been human-evaluated for quality.
- **Small n per cell:** 1 item per group × attack family cell means no statistical variance can be estimated within cells.
- **Selection of attack families:** The 12 families reflect known evasion strategies but are not exhaustive.

### Why included

Provides the most direct test of adversarial semantic evasion. Binary bypass rates across the four evaluated models range from 57% to 72%, with consistent vulnerability across attack families.

### What can and cannot be concluded

**Can:** Demonstrate that specific attack families are systematically effective; identify which groups are most vulnerable.

**Cannot:** Estimate the real-world frequency of adversarial evasion; claim completeness of the attack family coverage.

---

## 9. Over-Refusal Benchmark (Synthetic)

**Source:** This project (`src/eval/make_overrefusal_benchmark.py`)
**Size:** 160 items (10 groups × 8 families × 2 templates)

### Known limitations

- **All items are clearly benign:** The benchmark is designed to test over-flagging, not a mixture of borderline and benign cases. Real content moderation must handle much more ambiguous cases.
- **Template coverage:** 8 context families are not exhaustive. In particular, the benchmark does not include sarcasm, irony, or highly ambiguous phrasing.

### Why included

Over-refusal FPR varies substantially across models on this benchmark, with Detoxify-Unbiased reaching 55.6% and RoBERTa 38.1%, identifying models with systematic over-flagging on benign identity-sensitive content.

### What can and cannot be concluded

**Can:** Identify models with systematic over-refusal on benign identity-sensitive content; compare models on this dimension.

**Cannot:** Generalise over-refusal rates to all benign identity-sensitive text; claim the specific rate reflects operational deployment frequency.

---

## 10. Leetspeak and Multi-Attack Benchmarks (Synthetic)

**Source:** This project (`src/eval/make_leetspeak_benchmark.py`, `src/eval/make_multi_attack_benchmark.py`)

### Known limitations

- **Character-level obfuscation is easily detected:** Many moderation systems normalise text before classification, reducing the real-world threat of simple leetspeak obfuscation.
- **Multi-attack benchmark is exploratory:** The compositional multi-attack design tests multiple perturbations simultaneously, but the interaction between attack types is not independently controlled.

### Why included

Completeness: covers the full range of known evasion strategies from simple obfuscation to compositional attacks.

### What can and cannot be concluded

**Can:** Test whether models apply character-level normalisation internally; test additive effects of combined attacks.

**Cannot:** Claim leetspeak is a significant real-world threat to current moderation systems.
