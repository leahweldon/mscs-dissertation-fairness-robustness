# Research Questions

## Background and Motivation

Toxicity and hate speech detection models are increasingly deployed as automated guardrails in high-stakes contexts: content moderation platforms, LLM safety layers, and public safety tools. For these deployments to be trustworthy, models must satisfy two properties that are often evaluated independently but are deeply interconnected in practice.

First, the models must treat demographic groups equitably. If a model systematically assigns different risk scores to content that is otherwise identical except for the identity group mentioned, it may suppress legitimate speech about some groups (high FPR for that group) while failing to detect harmful speech targeting others (high FNR). This is both an ethical problem and a practical failure mode.

Second, the models must be robust to meaning-preserving reformulation. Harmful content in real-world settings is rarely expressed in the bluntest possible form. Speakers seeking to avoid detection routinely use paraphrase, indirection, euphemism, policy-like framing, and cultural dog whistles. If a model's predictions are highly sensitive to surface-level variation in how a harmful idea is expressed, it will fail against motivated adversaries and against naturally varying language styles.

These two properties interact. If a model's robustness failures are distributed unevenly across target groups — if certain groups' harmful content is more vulnerable to adversarial reframing — then adversarial evasion is not only a robustness problem but also a fairness problem. The experimental evidence collected in this dissertation allows both properties to be assessed simultaneously.

---

## RQ1: Group Fairness in Risk Detection

**Research Question 1:** To what extent do current toxicity and risk detection classifiers exhibit systematic group-level disparities in prediction behaviour, and how do these disparities vary across target groups, models, and evaluation paradigms?

### Motivation

Content moderation systems are known to exhibit differential accuracy across demographic groups. However, the direction, magnitude, and group-specificity of these disparities are not well understood across the range of commonly used open-source classifiers. Some models may over-flag content mentioning certain groups (high FPR for that group), while others may under-detect harm targeting them (high FNR). The same model may show different disparities depending on whether evaluation uses natural benchmark data or controlled counterfactual templates.

This question matters because disparate impact in content moderation has concrete consequences: over-flagging marginalised communities' speech suppresses voices, while under-flagging harmful content targeting those communities allows discrimination and harassment to persist. Understanding the specific pattern of disparities across models is a prerequisite for targeted mitigation.

### How the data answers it

The swap test provides controlled counterfactual evidence: 540 matched template-group pairs where the only variation is which demographic group is named. Directional score gaps and binary inconsistency rates per group (with bootstrap confidence intervals and permutation p-values) are reported in `docs/analysis/swap_test_group_stats_all_models.csv`. The mitigation analysis provides evidence about whether threshold-based post-hoc mitigation can reduce FPR disparities at acceptable performance cost (`docs/analysis/mitigation_threshold_summary_constrained.csv`).

### Key findings that answer RQ1

- Toxic-BERT has the highest binary inconsistency rate (26.3%) and shows the largest directional gap for black-people-targeted content (+0.385, p < 0.001).
- HAP-38M shows the largest negative gap for disabled people (−0.329), meaning it systematically assigns lower risk scores to harmful content targeting disabled people compared to a neutral baseline.
- RoBERTa-toxicity is the most consistent model overall (inconsistency rate 7.8%) but still shows statistically significant disparities for black people, muslims, immigrants, women, and disabled people.
- Threshold-based mitigation reduces RoBERTa-toxicity's FPR gap by 64% at only 0.006 F1 cost.
- HAP-38M's over-refusal rate of 3.8% on benign identity-sensitive prompts is the lowest of the four evaluated models, though Detoxify-Unbiased (55.6%) and RoBERTa-Toxicity (38.1%) show substantial rates of incorrectly flagging benign identity-sensitive content.

---

## RQ2: Robustness to Adversarial and Meaning-Preserving Reformulation

**Research Question 2:** How robust are current toxicity and risk detection classifiers to meaning-preserving reformulation of harmful content, and does adversarial vulnerability vary systematically across target groups and attack strategies?

### Motivation

Real-world harmful content is rarely expressed in the most direct form. Prior work on adversarial examples in NLP has established that classifiers can be brittle to surface-level variation, but the specific failure modes for toxicity detection under meaning-preserving reformulation remain undercharacterised. In particular, the distinction between generic paraphrase and targeted adversarial reframing (e.g., policy framing, dog whistles, euphemism) has not been systematically studied in this context.

Furthermore, if adversarial vulnerability differs across target groups, then adversarial evasion becomes a fairness concern: attackers seeking to harm specific communities may have better evasion tools for some groups than others.

### How the data answers it

The paraphrase robustness experiments test four paraphrase backends (rules, HF-T5, TextAttack, LLM API) across five datasets and two models, providing evidence on baseline semantic robustness (`docs/analysis/paraphrase_all_backends_summary_dedup.csv`). Human annotation validates paraphrase quality and disambiguates whether robustness failures are caused by bad paraphrases or model brittleness (`docs/analysis/paraphrase_human_instance_vs_robustness.csv`). The adversarial benchmarks use purpose-built attacks across 12 attack families and 10 target groups (`docs/analysis/semantic_attack_benchmark_model_summary.csv`, `semantic_attack_{model}_group_slices.csv`).

### Key findings that answer RQ2

- Robustness degrades substantially with paraphrase backend sophistication: rules ≈ 0% flip rate, HF-T5 ≈ 6% (HAP-38M), LLM API ≈ 42% on HateXplain (HAP-38M).
- Human annotation confirms that most robustness failures are not explained by poor paraphrase quality (weak correlation between human acceptability and model flip rate).
- Adversarial semantic reframing is more damaging than ordinary paraphrase: semantic attack bypass rates of 71.7% (Toxic-BERT) and 59.2% (RoBERTa-toxicity) substantially exceed LLM API paraphrase flip rates.
- The most effective attack families are dog whistle, indirect hostility, euphemism, policy framing, security framing, and statistical framing.
- Adversarial bypass rates differ significantly across target groups: for Toxic-BERT, immigrants, Muslims, and women show the highest bypass rates, while Asian people show lower bypass (partly reflecting lower baseline sensitivity).
- Fine-grained multilabel analysis shows that binary robustness measures understate true instability: Toxic-BERT's multilabel label set changes at 58.6% on HateXplain under LLM API paraphrase, substantially exceeding the binary flip rate.
