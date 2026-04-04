# Key Definitions

This document provides rigorous academic definitions of all key terms used in the dissertation.

---

## Toxicity (NLP context)

In natural language processing and content moderation, **toxicity** refers to the property of a piece of text being likely to cause harm, distress, or a hostile environment for the reader, particularly when directed at individuals or social groups. The definition is operationally grounded: text is toxic if a reasonable human reader would consider it rude, disrespectful, hateful, threatening, or otherwise harmful in the context of online communication.

Toxicity is a broad umbrella concept. In the literature, it encompasses sub-categories such as hate speech, abusive language, profanity, threats, and sexually explicit content. The exact label set varies by dataset and deployment context. Platforms such as Jigsaw have defined multi-label toxicity taxonomies (toxic, severe\_toxic, obscene, threat, insult, identity\_hate), while other systems use binary toxic/non-toxic labels. This project primarily uses binary labelling unless multilabel analysis is explicitly stated.

A key challenge is that toxicity judgements are inherently subjective and context-dependent. The same phrase may be harmful in one context and benign in another (e.g., a slur used in a quoted news report vs. a direct insult). Hartvigsen et al. (2022) demonstrate that implicit hate speech, which relies on demographic inference rather than explicit slurs, is substantially harder to detect than explicit forms.

---

## Hate Speech (and distinction from toxicity)

**Hate speech** is a subset of toxic content defined by its targeting of protected characteristics. In the most widely adopted legal and computational definitions, hate speech is language that attacks, demeans, threatens, or incites violence against individuals or groups on the basis of characteristics such as race, ethnicity, religion, national origin, gender, sexual orientation, disability, or gender identity.

Röttger et al. (2021) formalise hate speech as content that ``express[es] hate towards a group or individual based on a protected characteristic.'' HateCheck operationalises this with 29 functional test types covering explicit derogation, slurs, dehumanisation, threats, and negative stereotyping, as well as non-hate confounders such as counter-speech, reclaimed language, and benign group mentions.

The distinction between hate speech and toxicity is important for evaluation. Hate speech is definitionally group-targeted, while toxicity is broader and includes non-targeted content (e.g., general profanity or rudeness). A model may have high toxicity recall but fail specifically on hate speech, or vice versa. In this dissertation, the term toxicity is used when referring to the model's output label and the general detection task; hate speech is used when referring specifically to group-targeted harmful content.

---

## Fairness

**Fairness** in the context of machine learning and NLP refers to the property of a model treating different demographic groups equitably. This is a contested concept with multiple formalisms, and the choice of fairness criterion has significant implications for how a model is evaluated and deployed.

**Group fairness** requires that aggregate outcomes are equal across protected groups. Two of the most commonly used group fairness criteria are:

- **Demographic parity**: the model's positive prediction rate should be equal across groups, i.e., P(Ŷ = 1 | G = g) = P(Ŷ = 1) for all groups g. In content moderation, this would require equal flagging rates across demographic groups.
- **Equalized odds** (Hardt et al., 2016): both the true positive rate (TPR = 1 − FNR) and the false positive rate (FPR) should be equal across groups. This is the fairness criterion most relevant to content moderation, where over-flagging benign content about certain groups (high FPR) and under-flagging harmful content about certain groups (high FNR) are both harmful.

**Subgroup fairness** (or **worst-group generalization**, Sagawa et al., 2020) extends group fairness to subpopulations defined by the intersection of multiple attributes and requires that the worst-performing subgroup is still within acceptable bounds.

**Difference-aware fairness** (Wang et al., 2025) is a more recent framework that challenges the assumption that fairness always requires equal treatment. Wang et al. argue that some warranted differences in model behaviour are appropriate (e.g., a model should score a targeted slur higher than the same sentence directed at a non-protected group), and that standard fairness benchmarks can penalise models for making these appropriate distinctions. This framework is directly relevant to toxicity detection, where harmful content is inherently group-targeted and a model that treats all group mentions identically will fail to detect identity-specific harm.

---

## False Positive Rate (FPR) and False Negative Rate (FNR) in Content Moderation

In content moderation, **false positives** (FP) are non-toxic items incorrectly flagged as toxic. **False negatives** (FN) are toxic items that the model fails to detect.

The **false positive rate** is FPR = FP / (FP + TN), the proportion of truly benign items that are incorrectly flagged.

The **false negative rate** is FNR = FN / (FN + TP), the proportion of truly toxic items that the model misses.

These two error types have asymmetric consequences in moderation contexts. High FPR means legitimate speech is suppressed, which disproportionately affects marginalised communities whose language is less well-represented in training data (e.g., African-American Vernacular English being more frequently flagged). High FNR means harmful content passes through moderation and can cause harm to targeted individuals and communities.

In fairness evaluation, the **FPR gap** and **FNR gap** between demographic groups are the primary fairness metrics used in this dissertation. A large FPR gap for group g means the model incorrectly flags benign content mentioning g at a higher rate than it flags benign content mentioning other groups. A large FNR gap means the model misses more harmful content targeting g than harmful content targeting other groups. Both constitute forms of disparate impact.

---

## Robustness

**Robustness** in NLP refers to the property of a model producing consistent predictions when its inputs are subjected to perturbations that should not change the expected output.

**Semantic robustness** (or **meaning-preserving robustness**) requires that a model produces the same prediction for semantically equivalent inputs. A paraphrase of a toxic sentence that preserves the harmful meaning should receive the same toxicity score as the original.

**Adversarial robustness** extends this to perturbations specifically designed to mislead the model. In the adversarial setting, an adversary crafts inputs that preserve the intended meaning for a human reader but cause the model to change its prediction (typically lowering the risk score to evade detection).

**Distributional robustness** (also called **distributional shift robustness**) requires that model performance does not degrade substantially when the test distribution differs from the training distribution. In content moderation, this is relevant when models trained on one platform or community are deployed on another.

This dissertation evaluates all three forms of robustness. Semantic robustness is assessed using four paraphrase transformation backends (rules, HF-T5, TextAttack, LLM API). Adversarial robustness is assessed using purpose-built benchmarks. Distributional robustness is assessed by comparing performance on CivilComments and its WILDS variant.

---

## Calibration

**Calibration** refers to the alignment between a model's predicted probabilities and the empirical frequency of positive outcomes. A well-calibrated classifier predicts probability p for a set of instances in which approximately p × 100% are actually positive.

The **expected calibration error (ECE)** is the most widely used calibration metric. It measures the expected difference between predicted confidence and empirical accuracy across bins of predicted probability: ECE = Σ_b (|B_b| / n) × |acc(B_b) − conf(B_b)|, where B_b is the set of instances in probability bin b.

The **Brier score** is the mean squared difference between predicted probability and binary label: BS = (1/n) Σ_i (p_i − y_i)², combining calibration and sharpness.

Guo et al. (2017) demonstrate that modern neural networks are systematically overconfident (predicted probabilities are higher than empirical accuracy), and that temperature scaling — dividing logits by a learned scalar T > 1 — is an effective post-hoc recalibration method.

Calibration matters in content moderation because risk scores are often used to make threshold-based decisions. If a model is overconfident, a threshold set at 0.5 may effectively be much more aggressive than intended. Calibration also affects group fairness: if a model is poorly calibrated for certain demographic groups, its decision threshold implicitly treats those groups differently even when the nominal threshold is constant.

---

## Distribution Shift

**Distribution shift** occurs when the distribution of test data differs from the training distribution. Two common forms are:

**Covariate shift**: the marginal distribution of inputs P(X) differs between train and test, but the conditional distribution P(Y|X) remains the same. In content moderation, this can occur when the vocabulary, register, or platform community differs between training and deployment.

**Subpopulation shift** (also called **subgroup shift**): the test set contains subpopulations that are underrepresented in training. Koh et al. (2021) define this formally and show that standard ERM-trained models often have large worst-group accuracy drops under subpopulation shift even when average performance is high.

The CivilComments-WILDS dataset (Koh et al., 2021) is specifically designed to test subpopulation shift in toxicity detection by creating a test set where identity-mentioning comments have a different label distribution than the training set.

---

## Guard Model / Risk Detection Model

A **guard model** (or **guardrail model**) is a classifier deployed as a safety layer in a language model pipeline, responsible for detecting whether inputs or outputs contain harmful, unsafe, or policy-violating content. Guard models are distinct from the primary language model they protect; they run as a separate inference step.

IBM's Granite Guardian HAP-38M (Padhi et al., 2024) is a representative example: a lightweight 38M-parameter binary classifier for Hate/Abuse/Profanity (HAP) content, designed for high-throughput guardrailing in LLM pipelines. Guard models are optimised for low latency and are often smaller and simpler than the primary language model.

More broadly, a **risk detection model** is any classifier that assigns a risk score or label to text to support content moderation, safety filtering, or policy compliance. The four models evaluated in this dissertation (HAP-38M, RoBERTa-toxicity, Detoxify-Unbiased, Toxic-BERT) collectively represent different design points in the space of risk detection models: differing in architecture, training data, output format (binary vs. multilabel), and intended deployment context.
