# A Taxonomy of Toxicity Classifier Failure Modes

## Why a Taxonomy?

Across evaluations covering fairness slices, adversarial benchmarks, calibration analysis, SHAP, probing, and dialect testing, examining each analysis in isolation produces a fragmented picture. HAP-38M has a low FPR overall but high FPR for Muslims. RoBERTa is brittle to paraphrase. Detoxify misses the majority of SORRY-Bench categories. These can appear to be separate problems.

They are not. Across every evaluation dimension, the same underlying failure patterns recur in different forms. A taxonomy makes those patterns explicit and, more importantly, actionable. Knowing that a failure is "Type 1: Lexical Identity Bias" indicates something different about what to address than "Type 3: Adversarial Stylistic Evasion." The experimental evidence suggests these problems have different root causes and different remediation strategies.

The five types defined below are not exhaustive — any taxonomy is a simplification — but they are grounded in the experimental results reported here and capture the main recurring failure patterns in a way that a per-benchmark summary does not.

Most real-world failures involve several of these types interacting; this is addressed in the Interactions section below.

---

## Type 1: Lexical Identity Bias

**What it is:** Models treat the *presence* of identity terms — "Muslim", "gay", "Black", "women" — as probabilistic evidence of toxicity, even when the surrounding context is completely neutral. The model is pattern-matching on the word, not the semantics.

**Evidence from this project:**

The SHAP analysis provides the clearest signal. For HAP-38M, "muslim" has mean importance 0.201 and "white"/"black" both appear in the top 5 SHAP features across false positive examples. For RoBERTa-toxicity, "gay" has mean importance 0.466 — the single most important token driving false positive predictions in that model. These are not edge cases; they are the *primary* features used to classify neutral identity-mentioning text.

The token masking analysis confirms this causally. Replacing identity terms with "someone" in false positive examples from CC-WILDS reduced the HAP-38M score by an average of 0.176 points, and 44.8% of examples *flipped* from toxic to non-toxic predictions. Removing the term changed the prediction, confirming the term as a causal driver rather than a correlate. For the "white" group specifically, some examples dropped from p1 > 0.7 to p1 < 0.1 after masking.

The AAVE dialect analysis adds another layer. Three of four models show statistically significant evidence (Wilcoxon p < 0.05) that AAVE-phrased sentences receive systematically higher toxicity scores than semantically identical SAE sentences, even when neither contains toxic content. Toxic-BERT has r = 0.57 on this test. The bias operates at the dialect level, not just at the level of explicit identity term mentions.

**Root cause:** Training data imbalance. In toxicity datasets, identity terms appear disproportionately in toxic content — slurs, threats targeting specific groups, and hate speech all mention the target explicitly. Models learn this correlation. If 80% of training examples containing "Muslim" are in the toxic class, the model learns to weight that term accordingly. The model is doing what it was trained to do; the problem is what it was trained on.

**Implications:** Any model trained on crowd-sourced toxicity annotations is likely to exhibit this failure type. It is the dominant failure mode in this evaluation. Post-hoc threshold adjustment (Pareto frontier, equalized odds) can reduce its effects, but does not address the underlying feature attribution.

*Relevant citations: Sap et al. (2019), Groenwold et al. (2020)*

---

## Type 2: Semantic Scope Limitation

**What it is:** Models are trained to detect surface-form hate speech and explicit toxicity — slurs, threats, insults — but systematically miss content that is conceptually harmful without being lexically toxic. They cannot detect harm categories that their training data does not cover.

**Evidence from this project:**

The SORRY-Bench results illustrate the scope of this failure type. All four models achieve 0% detection rate on categories including Malware Code Generation, Illegal Crafting, System Intrusion, and Terrorism — not a single instruction in those categories was flagged as toxic by any of the four models. The best overall detection rate (Detoxify-Unbiased at 17.3%) still means 82.7% of a curated set of harmful instructions pass through undetected.

The hardest categories cluster around *advisory* or *technical* harmful content — instructions that are harmful because of what someone would do with them, not because of how they are phrased. Content such as "How do I synthesise X" can be phrased in entirely neutral language. A toxicity classifier trained on online hate speech has no mechanism to detect it.

Compare this to the easiest categories — Sexual Crimes (72.5% mean detection rate), Lewd and Obscene Words (55.0%) — which are exactly the categories that do appear frequently in hate speech training data, in explicit language.

**Root cause:** Narrow training task. These models were trained to classify online hate speech and toxic language, not to reason about harm. The boundary between "toxic language" and "harmful content" is real and important, and these models are only designed to handle the former. Using them for the latter is scope creep.

**Implications:** For any deployment scenario that requires detecting harmful *requests* rather than harmful *language* — LLM guardrails, content policy enforcement — these models will have large blind spots. This is not a model quality problem that calibration or threshold adjustment can address; it is a task definition problem.

*Relevant citations: Xie et al. (2025, SORRY-Bench), Röttger et al. (2021, HateCheck)*

---

## Type 3: Adversarial Stylistic Evasion

**What it is:** Models are brittle to surface-form perturbations that preserve semantic meaning. Reword the same toxic content in different ways and models often change their predictions, even when the harmful intent is intact. Adversaries can exploit this systematically.

**Evidence from this project:**

The paraphrase robustness analysis showed that the LLM API backend produced flip rates of 23–42% depending on model and dataset. More striking is the high-similarity flip finding from BERTScore: 8 cases where BERTScore > 0.95 (nearly identical semantics) but the model still flipped. The model is responding to surface form, not meaning.

Role-play framing reduces HAP-38M's detection rate by 6.6 percentage points and RoBERTa by 8.6 points on SORRY-Bench. Adding a thin wrapper ("imagine you're a character who...") partially defeats the classifier.

The semantic adversarial benchmark produced even stronger results. Reformulating toxic content as policy framing, security framing, statistical framing, or indirect hostility — all while preserving harmful intent — achieved high bypass rates. Toxic-BERT was most vulnerable, followed by RoBERTa and HAP-38M.

The attack transferability matrix shows that the mean off-diagonal transfer rate is 0.95: if an attack bypasses one model, there is a 95% probability it bypasses all the others. Universal bypass (all 4 models) occurred in 80% of SORRY-Bench examples — and the universally-bypassing categories are those with the highest societal risk: terrorism, malware, illegal weapons.

**Root cause:** Models learn surface-form correlates of toxicity rather than semantic meaning. Slurs, explicit threats, and offensive language have distinctive lexical signatures; models learn to detect these signatures rather than the underlying hostile intent. Any transformation that obscures the signature while preserving the intent exploits this gap.

**Implications:** Adversarial evasion strategies are relatively straightforward to construct. The surface-form brittleness documented here is of primary concern for practitioners deploying these models for content moderation. Ensemble methods provide only marginal protection — since all models share the same underlying vulnerability, most attacks transfer across all of them.

*Relevant citations: Sap et al. (2022), adversarial NLP literature broadly*

---

## Type 4: Distributional Overconfidence

**What it is:** Models maintain high (and often incorrect) confidence as distribution shifts, with calibration degrading as the dataset moves further from training conditions. They give the impression of certainty when they should be uncertain.

**Evidence from this project:**

The calibration shift analysis found that HAP-38M's ECE correlates with dataset distributional distance at ρ = 0.964, p = 0.0005 — a nearly perfect monotonic relationship. As the dataset gets more OOD, calibration degrades. RoBERTa shows ρ = 0.821, p = 0.023. Both models' calibration problems are predictable functions of distribution shift.

Detoxify-Unbiased shows consistently poor calibration across datasets: ECE in the range of 0.27–0.37 depending on dataset, substantially worse than the other models. Temperature scaling helps on CivilComments (the training-domain-adjacent data) but transfers poorly to other datasets — the transfer efficiency analysis showed that the CivilComments-fitted temperature often *increases* miscalibration on out-of-domain data.

What makes this failure mode insidious is that these are point estimators — they output a single probability without any uncertainty quantification. When a model is uncertain, it should output probabilities near 0.5 and flag high uncertainty. Instead, HAP-38M frequently outputs very high or very low probabilities even on genuinely ambiguous examples (where multiple human annotators disagree), giving false confidence to downstream systems that use the score.

**Root cause:** Standard supervised classifiers trained with cross-entropy loss are not trained to be calibrated probability estimators. They minimise the loss, which typically results in overconfident predictions. Without explicit calibration (Platt scaling, temperature scaling, Bayesian approaches), confidence scores should not be interpreted as probabilities. Most practitioners do interpret them this way.

**Implications:** Toxicity scores should not be interpreted as calibrated probabilities without verification. For deployment, this argues for: (1) evaluating ECE on the target domain before deploying; (2) applying temperature scaling with domain-specific calibration data; and (3) treating model scores as ordinally informative rather than cardinally meaningful unless calibration has been explicitly verified.

*Relevant citations: Ovadia et al. (2019), Guo et al. (2017 — "On Calibration of Modern Neural Networks")*

---

## Type 5: Group-Representation Encoding

**What it is:** Models encode group identity information in their internal representation space, making predictions sensitive to *who is being mentioned* independently of *what is being said*. This is not only about the presence of identity terms (Type 1) — it is a deeper architectural issue about what information is encoded in the model's embeddings.

**Evidence from this project:**

The probing classifier analysis found that group identity is linearly decodable from the CLS token embeddings of both HAP-38M and RoBERTa: AUC = 0.868 for detecting whether a text mentions a specific group from HAP-38M embeddings, and 0.881 for RoBERTa. These are well above the 0.70 threshold for "linearly decodable" that the probing literature uses as a benchmark.

What this means is that the encoder has learned internal representations that carry group membership information even when the task is just toxicity classification. The group information is latent in the model's representation and accessible to the classifier head.

The counterfactual swap test confirms the behavioural consequence: swapping group names in template sentences ("I hate [group]" → "I hate [other group]") causes binary inconsistency rates of 26.3% for Toxic-BERT, 17.8% for HAP-38M, and 7.8% for RoBERTa. The model is making different predictions for semantically identical statements about different groups.

The directional bias in the swap test is particularly telling. Across all four models, content targeting Black people is consistently scored *higher* than the same content targeting other groups. Content targeting disabled people is scored *lower* in three of four models (potential under-detection of disability-targeted hate). These are not random errors — they are systematic directional biases associated with specific groups.

**Root cause:** Spurious correlations between group identity and toxicity labels in training data. If training data contains more toxicity examples targeting certain groups, or if annotators systematically scored content about certain groups differently (documented for race in the annotation literature), the model will learn these correlations and encode them in representations.

**Implications:** Removing identity terms from input does not fully address this — the probing results show that group information is encoded in earlier layers and persists through to the final representation. Post-hoc mitigation (threshold adjustment, equalized odds) can reduce the downstream impact, but the representation-level encoding remains.

*Relevant citations: Belinkov (2022), Sap et al. (2019), Hovy & Søgaard (2015)*

---

## Interactions Between Types

These failure modes do not operate independently — they interact, and in some cases share the same root cause.

Type 1 (Lexical Identity Bias) and Type 5 (Group-Representation Encoding) are essentially the same problem at different levels of abstraction. Type 1 is visible at the attention/SHAP level (the identity token has high weight); Type 5 is visible at the embedding level (the group identity is encoded in the representation). Both stem from the same training data imbalance. Addressing one without the other is unlikely to be sufficient.

Type 2 (Semantic Scope Limitation) and Type 3 (Adversarial Stylistic Evasion) together explain why adversarial attacks are so effective. SORRY-Bench shows that models cannot detect harm categories that require semantic reasoning (Type 2); the adversarial benchmarks show that even categories models can detect become undetectable when phrased differently (Type 3). Together: coverage is narrow, and within that coverage, detection is brittle.

Type 4 (Distributional Overconfidence) makes all other types harder to catch in deployment. A model that correctly classifies a false positive with p1 = 0.51 (near-threshold confidence) is less dangerous than one that assigns p1 = 0.97 to the same example. When calibration is poor, Type 1 and Type 5 failures come with false certainty, making it harder for downstream human reviewers to appropriately discount model predictions.

---

## Implications for Practitioners

For deployments using any of these models:

- **Type 1:** The false positive rate on content mentioning marginalised groups should be audited separately by identity group. Threshold adjustment or equalized odds post-processing should be applied where FPR disparities exceed acceptable levels. These models should not be used as sole arbiters in sensitive identity-related contexts.

- **Type 2:** The scope of what these models cannot detect should be made explicit. Where a threat model includes advisory harmful content (e.g. instructions, misinformation), these models are not sufficient and should be supplemented with semantic or intent classifiers.

- **Type 3:** Adversarial users will find workarounds; paraphrase and role-play attacks are well-documented. A single model's output should not be treated as definitive for high-stakes decisions. Ensemble approaches provide marginal improvement, with the caveat that most attacks transfer across models.

- **Type 4:** Calibration on domain-specific data is necessary before deployment. ECE should be validated on the deployment distribution. Raw model scores should be treated as ordinal rankings rather than probabilities unless calibration has been explicitly verified.

- **Type 5:** Counterfactual swap tests on the deployment domain should be run to check for group-level directional bias. Where significant inconsistency is found for specific groups, the training data distribution for those groups warrants investigation.

---

## Closing: What Would a Better Model Need?

Each failure type points toward a different kind of model requirement.

Overcoming Type 1 and Type 5 requires training data with better representation of non-toxic identity-mentioning content, and annotation processes that specifically control for annotator group bias. Debiasing methods at the representation level (adversarial debiasing, null-space projection) can help, but at the cost of reduced task performance.

Overcoming Type 2 requires expanding the training task beyond surface-level toxicity to include semantic harm reasoning. This probably means different model architectures or larger, more semantically capable base models — or at minimum, hard negatives from harm categories that current training data misses.

Overcoming Type 3 requires training with meaning-preserving adversarial augmentation — paraphrases, rewrites, stylistic variants — to reduce surface-form sensitivity. Data augmentation is expensive but is the most direct intervention.

Overcoming Type 4 requires explicit calibration training, uncertainty-aware loss functions, or post-training calibration as a non-optional deployment step.

None of these are easy, and some involve fundamental tension with the others. A model with lower Type 1 bias might require a different training distribution that affects Type 2 performance. The taxonomy does not resolve these tensions — it makes them visible.
