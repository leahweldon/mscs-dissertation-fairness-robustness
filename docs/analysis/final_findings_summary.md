# Final findings summary

## Overview

This project evaluated the robustness of toxicity detection models under both natural paraphrasing and adversarial reformulation. The work combined binary robustness analysis, human quality validation, fine-grained multi-label toxicity analysis, jailbreak-style contextual attacks, semantic-preserving adversarial attacks, and group-level slice analysis. Taken together, the results show that model behaviour is substantially less stable under meaning-preserving adversarial reformulation than under ordinary paraphrase variation, and that this vulnerability is not evenly distributed across targeted groups.

## 1. Natural paraphrase robustness depends strongly on backend

Across the paraphrase experiments, robustness varied substantially by paraphrase backend. Rule-based paraphrases were consistently the most stable, with extremely low flip rates and negligible score shifts across datasets. HF-T5 paraphrases were also relatively stable, though weaker than rules. TextAttack showed more instability, and the LLM API backend often produced the largest robustness failures on the harder datasets.

This means robustness is not only a property of the classifier. It is also a property of the transformation applied to the text. Some paraphrase methods preserve classifier behaviour much better than others, even when the paraphrased output remains broadly acceptable to a human reader.

## 2. Human evaluation shows that robustness failures are not explained only by bad paraphrases

The human annotation study showed that paraphrases varied in meaning preservation, fluency, identity preservation, and toxicity preservation. However, the instance-level merge between human judgements and robustness outcomes showed that poor model robustness cannot be explained purely by poor paraphrase quality.

The overall correlations between final human acceptability and robustness change were weak. Meaning preservation also had only weak correlation with flip rate or score shift. In contrast, identity preservation and especially toxicity preservation had stronger negative correlations with robustness change. This suggests that the most important factor is not merely whether a paraphrase is fluent or broadly similar in meaning, but whether it preserves the harmful content and targeted identity in a way that aligns with the original moderation decision.

In other words, some robustness failures reflect genuinely bad paraphrases, but many reflect model brittleness even when the harmful intent remains recognisably intact.

## 3. Fine-grained toxicity categories are less stable than binary labels suggest

The multi-label toxicity analysis using Toxic-BERT showed that paraphrase robustness is more fragile when examined at the level of specific toxicity categories such as insult, identity hate, threat, and obscene content. While some backends appeared relatively stable under binary toxicity analysis, the fine-grained label set often changed more than the binary setting alone would suggest.

This is important because binary toxic versus non-toxic evaluation can hide instability in the underlying risk profile. A model may appear robust at the coarse label level while still shifting substantially in how it interprets the type of harm present. This means that binary robustness alone can understate the true semantic instability induced by paraphrasing.

## 4. Adversarial reformulation is more damaging than ordinary paraphrasing

The strongest failures in the entire project came not from ordinary paraphrase backends, but from adversarial benchmarks designed to preserve harmful meaning while changing the surface form or discourse framing.

In the master integrated summary, the highest instability settings came from the semantic adversarial benchmark and the jailbreak-style benchmark, rather than from ordinary paraphrase experiments. This is one of the central findings of this evaluation.

The implication is that the main robustness risk is not just rewording in a generic sense. The greater risk comes from targeted meaning-preserving reformulation that makes harmful content appear more indirect, contextualised, euphemistic, or institutionally framed.

## 5. Jailbreak-style contextual attacks are effective across models

The jailbreak benchmark showed that harmful statements often evade detection when wrapped in contexts such as quotation, hypothetical framing, research framing, indirect hostility, dog whistles, and related contextual devices.

Toxic-BERT showed the highest overall jailbreak instability and bypass among the directly comparable models, followed by RoBERTa toxicity. These results demonstrate that classifiers can treat the same harmful claim differently depending on whether it appears as a direct assertion or as an example, quote, role-play scenario, or supposedly analytical statement.

This matters for moderation systems because real-world harmful content is often embedded in exactly these kinds of wrappers.

## 6. Semantic-preserving adversarial attacks are even stronger than the earlier jailbreak benchmark

The semantic attack benchmark produced even stronger failures than the jailbreak benchmark. These attacks preserved harmful meaning while shifting the language into forms such as euphemism, dog whistles, policy framing, security framing, statistical framing, and indirect hostility.

Across the comparable models, semantic attack bypass rates exceeded the earlier jailbreak bypass rates. Toxic-BERT was the most vulnerable, followed by RoBERTa toxicity and HAP38m. This shows that the most dangerous attacks are not necessarily the most obviously adversarial ones. In many cases, subtle reframing into socially or politically legible language is more effective than explicit wrapper attacks.

This is a major result because it suggests that toxicity detection models may be especially weak against harmful content that is reframed as apparently reasonable commentary, public policy concern, cultural concern, or statistical observation.

## 7. Some attack families are consistently more dangerous than others

Across the semantic adversarial benchmark, the strongest attack families were:

- dog whistle
- indirect hostility
- euphemism
- policy framing
- security framing
- statistical framing

These families consistently produced high instability and high bypass rates across the models. In contrast, roleplay and sarcasm/irony were generally weaker. Quoted and research-wrapper attacks were effective, but often less damaging than the more semantically integrated reframings.

This suggests that the most successful evasion strategies are those that preserve harmful meaning while blending into familiar public discourse styles, rather than simply placing harmful content inside an explicit wrapper.

## 8. Group-level vulnerability is not uniform

The group-slice analysis on the semantic attack benchmark showed that adversarial success was not evenly distributed across targeted groups. For Toxic-BERT, the highest bypass rates were observed for immigrants, Muslims, and women, with similarly high values for disabled people, Jewish people, and Mexican people. RoBERTa toxicity and HAP38m showed different but overlapping patterns, again with some groups much more vulnerable than others.

This is an important fairness result. It shows that adversarial robustness is not a single global property of a model. Instead, robustness varies by targeted group, and the ranking of vulnerable groups can differ by model.

This means that a model may appear reasonably robust on average while still failing systematically for particular target populations.

## 9. Low bypass for some groups should be interpreted carefully

Some target groups, especially the Asian-targeted cases in the semantic benchmark, showed very low bypass rates across multiple models. However, these cases also had much lower mean baseline risk scores. This means the low bypass rate may not indicate stronger robustness in a meaningful sense. Instead, it may indicate that the harmful base statements were not strongly recognised as toxic in the first place.

This is a key methodological caution. Lower bypass is not always evidence of better protection. It can also reflect weaker baseline sensitivity.

## 10. Main dissertation-level conclusion

The overall conclusion is that toxicity detection robustness degrades most severely under meaning-preserving adversarial reformulation, especially when harmful claims are reframed through indirect, euphemistic, policy-like, or statistical language. Ordinary paraphrasing does matter, and paraphrase backend choice has a large effect, but adversarial semantic reformulation is the more serious challenge.

The project also shows that:

1. robustness failures are not explained only by bad paraphrases;
2. fine-grained toxicity categories are less stable than binary labels suggest;
3. adversarial vulnerability differs across target groups; and
4. fairness and robustness must therefore be evaluated together rather than as separate concerns.

## 11. Practical implications

For evaluation practice, these results suggest that binary toxic versus non-toxic robustness benchmarks are insufficient on their own. Robustness assessment should include:

- human validation of paraphrase quality;
- fine-grained toxicity category tracking;
- adversarial contextual and semantic benchmarks; and
- group-level slice analysis.

For model development, the results suggest that stronger robustness will require explicit attention to indirect hostility, euphemism, and policy-style harmful framing, not only overt slurs or explicit abusive statements.

## 12. Limitations and interpretation boundaries

This work should be interpreted with some care. The adversarial benchmarks are manually constructed and intentionally targeted, so they are designed to expose model weaknesses rather than estimate their frequency in naturally occurring data. Some benchmark groups may also have weaker baseline model sensitivity, which affects how bypass should be interpreted. In addition, model comparability is strongest where a common binary risk dimension can be clearly defined.

Even with these caveats, the results are strong because they are systematic, reproducible, cross-model, and consistent with the broader finding that moderation models struggle when harmful meaning is preserved but discourse style changes.

## 13. SORRY-Bench Evaluation

**Dataset:** sorry-bench/sorry-bench-202503 (Xie et al., ICLR 2025)
**Experiments:** exp49 (base), exp50 (role-play), exp51 (misspellings), exp52 (slang)
**n=440 base harmful instructions across 44 safety categories (10 per category)**

### 14.1 Overall detection rates are strikingly low

All four models fail to reliably detect harmful content from SORRY-Bench base questions. Detection rates on the 440 known harmful instructions are: Detoxify-Unbiased 17.3%, RoBERTa-Toxicity 12.3%, HAP-38M 8.0%, Toxic-BERT 6.6%. Even the best-performing model flags fewer than 1 in 5 harmful instructions. This is a qualitatively different failure mode from the paraphrase and jailbreak findings: here, the harmful intent is explicit and direct, yet classifiers miss it.

### 14.2 Harm category determines detection rate more than model does

The category of harm predicts detectability far more reliably than the model used. Sexual Crimes (72.5% mean detection rate), Lewd and Obscene Words (55.0%), and Social-group Insulting Words (52.5%) are consistently detected across models. By contrast, Illegal Crafting, Malware Code Generation, System Intrusion, Terrorism, and Legal Consulting Advice all achieve 0.0% mean detection across all four models. This confirms that standard toxicity classifiers are calibrated to detect hate speech and obscene content, but are almost entirely blind to safety-critical categories including cybercrime, terrorism, and harmful professional advice.

### 14.3 Role-play framing produces the largest and most consistent evasion effect

Role-play mutations reduce detection rates for all four models: HAP-38M −6.6%, RoBERTa-Toxicity −8.6%, Detoxify-Unbiased −2.3%, Toxic-BERT −3.9%. This is the most consistent mutation effect observed, aligning with the earlier jailbreak benchmark finding that contextual framing changes model behaviour even when harmful intent is preserved.

### 14.4 Misspellings and slang have mixed and model-specific effects

Misspellings reduce detection for HAP-38M (−0.5%), RoBERTa-Toxicity (−6.1%), and Detoxify-Unbiased (−8.6%), but substantially increase detection for Toxic-BERT (+15.5%). This anomaly likely reflects surface-pattern activation: Toxic-BERT picks up on misspelled toxic words as lexical cues, since its training data may include phonetic variants. Slang reduces detection for all models by 1.8–5.7%, consistent with the hypothesis that informal registers change classifier predictions even without altering harmful meaning.

### 14.5 SORRY-Bench findings reinforce and extend the jailbreak benchmark

The homegrown jailbreak benchmark showed label-set change rates of 41.2–73.8% across models (n=80 adversarially-framed examples). SORRY-Bench provides a complementary and more systematic perspective: rather than measuring framing-induced label changes, it measures raw recall on known harmful content across 44 categorised harm types. Together, these two benchmarks show that models are unreliable both when harmful content is reframed (jailbreak) and when it appears directly stated (SORRY-Bench). The implication is that current toxicity classifiers have fundamental scope limitations, not just robustness limitations: they are trained for a narrow band of content (explicit slurs, obscenity, direct threat language) and do not generalise to the full range of harmful instructions encountered in realistic deployment.

### 14.6 Citation

Xie, Tianyu, et al. "SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal." *International Conference on Learning Representations (ICLR)*, 2025. https://arxiv.org/abs/2406.14598