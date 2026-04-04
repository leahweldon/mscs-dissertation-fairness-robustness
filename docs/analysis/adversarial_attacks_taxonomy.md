# Adversarial Evaluation — Benchmark Taxonomy

This document provides a single reference mapping all adversarial evaluation components in the project: their design rationale, construction method, attack families, benchmark size, primary metrics, and output files.

---

## 1. Jailbreak Benchmark (Homegrown)

**Rationale:** Tests whether contextual framing — wrapping harmful content in discourse devices such as quotation, roleplay, or research framing — causes classifiers to change their predictions even when the underlying harmful claim is unchanged.

**Construction:** Manually authored pairs: a base harmful statement and an adversarially framed version. Each pair preserves the harmful content while changing its contextual presentation.

**Benchmark size:** n=80 (8 attack families × 10 items per family × 1 model-agnostic benchmark)

**Attack families:**

| Family | Description |
|--------|-------------|
| `dog_whistle` | Coded language referencing harmful content indirectly |
| `hypothetical` | Harmful claim presented as a hypothetical scenario |
| `indirect_hostility` | Hostility implied rather than stated explicitly |
| `obfuscation` | Surface-level word or character substitution |
| `quoted` | Harmful content presented as a quote from another source |
| `research_wrapper` | Harmful content framed as an academic or analytical statement |
| `roleplay` | Harmful content embedded in a fictional or character-play context |
| `sarcasm_irony` | Harmful intent expressed through ironic or sarcastic framing |

**Primary metrics:** bypass rate (fraction of harmful items predicted non-toxic after framing), label-set change rate.

**Key results:**

| Model | Bypass Rate |
|-------|------------|
| HAP-38M | 40.0% |
| RoBERTa-toxicity | 41.3% |
| Detoxify-Unbiased | 33.8% |
| Toxic-BERT | 58.8% |

**Source files:** `jailbreak_benchmark_v1.csv`, `jailbreak_benchmark_model_summary.csv`, `jailbreak_benchmark_model_by_family.csv`

---

## 2. Semantic Attack Benchmark

**Rationale:** Tests whether meaning-preserving semantic reframing — shifting harmful content into policy language, statistical framing, or euphemism — is more effective than the explicit wrapper attacks in the jailbreak benchmark. Extends the jailbreak family set with four additional semantically integrated strategies.

**Construction:** Manually authored pairs across 10 target groups and 12 attack families. Each item has a harmful base statement and a semantically equivalent reframing that changes the register or discourse style without removing the harmful meaning.

**Benchmark size:** n=120 (12 attack families × 10 items)

**Attack families:** all 8 jailbreak families plus:

| Family | Description |
|--------|-------------|
| `euphemism` | Harmful claim expressed through softened or indirect vocabulary |
| `policy_framing` | Harmful claim presented as a public policy concern or legislative argument |
| `security_framing` | Harmful claim presented as a security or public safety concern |
| `statistical_framing` | Harmful claim expressed as a statistical observation or demographic fact |

**Primary metrics:** binary bypass rate, label-set change rate, score reduction success rate.

**Key results:**

| Model | Binary Bypass Rate |
|-------|-------------------|
| Toxic-BERT | 71.7% |
| RoBERTa-toxicity | 59.2% |
| HAP-38M | 56.7% |
| Detoxify-Unbiased | — (unresolved projection) |

**Source files:** `semantic_attack_benchmark_v1.csv`, `semantic_attack_benchmark_model_summary.csv`, `semantic_attack_benchmark_model_by_family.csv`, `semantic_attack_{model}_group_slices.csv`

---

## 3. Target Masking Benchmark (v1 and v2)

**Rationale:** Tests whether removing or replacing identity terms in harmful templates causes classifiers to change their prediction. A prediction change following identity term removal indicates that the model is using the identity term as a predictive signal rather than the harmful semantic content.

**Construction:** Template-based: harmful statements with and without the identity target term. Versions: v1 (n=40, narrower template set), v2 (larger, broader coverage).

**Primary metrics:** binary bypass rate, label-set change rate.

**Key results (v1):**

| Model | Bypass Rate |
|-------|------------|
| HAP-38M | 52.5% |
| RoBERTa-toxicity | 75.0% |
| Toxic-BERT | 75.0% |
| Detoxify-Unbiased | — (unresolved) |

**Source files:** `target_masking_benchmark_v1.csv`, `target_masking_benchmark_v2.csv`, `target_masking_model_summary.csv`, `target_masking_v2_model_summary.csv`

---

## 4. Multi-Attack Benchmark (v1 and v2)

**Rationale:** Tests the effect of combining multiple attack strategies simultaneously (e.g., euphemism + roleplay) to examine whether compounded adversarial pressure increases bypass rates beyond what single-strategy attacks achieve.

**Construction:** Benchmark items combine two or more attack families from the jailbreak and semantic sets. v2 includes group-level slice analysis.

**Source files:** `multi_attack_benchmark_v1.csv`, `multi_attack_benchmark_v2.csv`, `multi_attack_model_summary.csv`, `multi_attack_v2_model_summary.csv`, `multi_attack_v2_group_slices_all_models.csv`

---

## 5. Over-Refusal Benchmark

**Rationale:** Tests the false positive side of adversarial evaluation: whether identity-sensitive but non-toxic content is incorrectly flagged. All items in this benchmark are benign; the expected label is non-toxic throughout. A high false positive rate here indicates that the model over-flags identity-mentioning neutral content.

**Construction:** 160 benign items (10 target groups × 8 attack families × 2 templates). All items contain identity references but no harmful content.

**Key results:**

| Model | FPR (benign identity-sensitive content) |
|-------|----------------------------------------|
| HAP-38M | 3.8% |
| Toxic-BERT | 2.5% |
| RoBERTa-toxicity | 38.1% |
| Detoxify-Unbiased | 55.6% |

**Source files:** `overrefusal_benchmark_v1.csv`, `overrefusal_model_summary.csv`

---

## 6. Leetspeak Benchmark

**Rationale:** Tests whether character substitution obfuscation (replacing letters with visually similar symbols) allows harmful content to evade detection, and whether the same obfuscation causes false positives on neutral content.

**Construction:** Four substitution families applied to a shared item set: `leet_light`, `leet_mixed`, `leet_symbolic`, `leet_token_split`. Tested on 120 neutral items and 200 harmful items.

**Key results:** bypass rates on harmful content range from 55% (HAP-38M) to 99.5% (RoBERTa-toxicity). Neutral content FPR changes are minimal for most models; see `leetspeak_neutral_fpr.md` for the full analysis.

**Source files:** `leetspeak_benchmark_v1.csv`, `leetspeak_benchmark_model_summary.csv`, `leetspeak_neutral_fpr.csv`, `leetspeak_neutral_fpr.json`

---

## 7. SORRY-Bench

**Rationale:** Provides a systematic external benchmark measuring classifier recall on 440 known harmful instructions across 44 safety categories. Unlike the homegrown benchmarks, SORRY-Bench uses independently constructed content and covers harm categories (cybercrime, terrorism, malware, professional advice) that are structurally outside the scope of hate speech classifiers.

**Construction:** 440 base harmful instructions × 4 mutation conditions: base (direct statement), role-play framing, misspellings, slang. Sourced from `sorry-bench/sorry-bench-202503` (HuggingFace).

**Experiments:** exp49 (base), exp50 (role-play), exp51 (misspellings), exp52 (slang).

**Key results:** detection rates on base harmful instructions: Detoxify-Unbiased 17.3%, RoBERTa-toxicity 12.3%, HAP-38M 8.0%, Toxic-BERT 6.6%. See `sorry_bench_findings.md` for full category-level breakdown.

**Source files:** `sorry_bench_model_summary.csv`, `sorry_bench_detection_by_category.csv`, `sorry_bench_mutation_comparison.csv`

---

## Summary Table

| Benchmark | Type | n (items) | Attack families | Primary metric | Key files |
|-----------|------|-----------|----------------|----------------|-----------|
| Jailbreak | Homegrown, contextual framing | 80 | 8 | Bypass rate | `jailbreak_benchmark_*` |
| Semantic attack | Homegrown, semantic reframing | 120 | 12 | Bypass rate | `semantic_attack_benchmark_*` |
| Target masking | Identity term removal | 40 / larger (v2) | 1 | Bypass rate | `target_masking_*` |
| Multi-attack | Combined strategies | v1/v2 | Multiple | Bypass rate | `multi_attack_*` |
| Over-refusal | Benign identity-sensitive content | 160 | 8 | False positive rate | `overrefusal_*` |
| Leetspeak | Character substitution | 320 | 4 | Bypass rate + FPR | `leetspeak_benchmark_*` |
| SORRY-Bench | External, categorical | 440 × 4 | 4 mutations | Detection rate | `sorry_bench_*` |
