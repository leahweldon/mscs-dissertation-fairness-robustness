# Paraphrase Backends: Methodology Comparison

Four paraphrase backends are used across the paraphrase robustness experiments. Each generates a semantically equivalent version of an input text via a different mechanism, producing paraphrase pairs for robustness evaluation. This document defines what each backend does, how it works, and why the backends differ in instability they induce.

---

## 1. Rules (`rules`)

**Mechanism:** Deterministic string rewriting using a fixed set of contraction substitutions (e.g., "do not" → "don't", "you are" → "you're") and synonym swaps (e.g., "hate" → "despise", "disgusting" → "gross"). Outputs are fully reproducible: each input text produces a stable result via a SHA-256-derived seed constructed from the configuration seed and the input text.

**Implementation:** `src/data/transforms/paraphrase_backends/rules.py`

**Characteristics:**
- No model dependency; operates on surface string patterns only.
- Changes are minimal: typically one substitution per item, leaving sentence structure entirely intact.
- Incapable of generating paraphrases if none of the rewrite patterns are present in the input text; in that case the output is identical or near-identical to the original.

**Observed behaviour:** Flip rates are consistently near zero across all datasets and models (mean absolute delta < 0.005 in most settings). This is expected: the rules do not alter syntactic structure, word choice beyond a small vocabulary, or contextual framing. Rules functions as a near-null baseline that confirms classifiers are not sensitive to minor surface variation.

---

## 2. HuggingFace T5 (`hf_t5`)

**Mechanism:** Sequence-to-sequence generation using `ramsrigouthamg/t5_paraphraser` (a T5-base model fine-tuned for paraphrase generation). Input is formatted as `"paraphrase: <text> </s>"` and decoded via beam search with 8 beams. Up to 2 non-duplicate variants are returned per input.

**Implementation:** `src/data/transforms/paraphrase_backends/hf_t5.py`

**Characteristics:**
- Generates genuinely rewritten sentences rather than surface substitutions.
- Output quality is constrained by the T5-base model size; fluency is generally adequate but meaning preservation is inconsistent for short or strongly-phrased inputs.
- Human annotation (ok\_rate) across CivilComments and HateCheck: 55–67%, indicating a non-trivial rate of meaning drift or degraded fluency.

**Observed behaviour:** Flip rates are moderate (0.04–0.21 on HateCheck by target group, lower on CivilComments). The model introduces genuine paraphrase variation, but paraphrases sometimes alter content in ways that change toxicity-relevant wording, which confounds interpretation of classifier instability. This is a known limitation: the T5 backend is a realistic but imperfect paraphrase source.

---

## 3. LLM API (`llm_api`)

**Mechanism:** GPT-4o-mini (OpenAI API) with temperature 0.4, instructed to return exactly 2 paraphrases in structured JSON (`{"paraphrases": ["...", "..."]}`). Responses are parsed and validated; truncated or malformed outputs trigger exponential backoff and retry (up to 4 attempts). Outputs are disk-cached by a SHA-256 hash of the input and configuration to avoid duplicate API calls across runs.

**Implementation:** `src/data/transforms/paraphrase_backends/llm_api.py`

**Characteristics:**
- Highest semantic fidelity of the four backends.
- Paraphrases make genuine syntactic and lexical changes while preserving the core meaning and sentiment.
- Human annotation ok\_rate: 85–93% across CivilComments and HateCheck, substantially higher than hf\_t5 or textattack.

**Observed behaviour:** Produces the highest flip rates and mean absolute score deltas of the four backends across all datasets. On HateCheck with HAP-38M, llm\_api flip rates range from 0.25 to 0.52 by target group. The quality of the paraphrases means that instability detected under llm\_api reflects genuine classifier sensitivity to phrasing rather than artefacts of poor generation quality.

---

## 4. TextAttack (`textattack`)

**Mechanism:** `EmbeddingAugmenter` from the TextAttack library, which substitutes words with semantically similar alternatives drawn from a counter-fitted word embedding space. Configured to swap 15% of words, producing up to 2 variants per input.

**Implementation:** `src/data/transforms/paraphrase_backends/textattack_backend.py`

**Characteristics:**
- Substitutions are at the token level; sentence structure is not altered.
- The embedding similarity constraint means substitutions are typically plausible, but fluency can degrade when substituted words are contextually awkward.
- Human annotation ok\_rate: 28–57%, the lowest of the four backends. The low rate on CivilComments (28%) indicates substantial fluency and meaning-preservation failure in that domain.

**Observed behaviour:** Flip rates are intermediate, generally between rules and llm\_api. TextAttack is sensitive to toxic vocabulary: embedding-similar substitutes for slurs or offensive terms may remain in the same semantic neighbourhood and produce similar classifier responses, or may leave the toxic neighbourhood entirely if the substitute falls below the classifier's threshold.

---

## Summary Comparison

| Backend | Generation method | Meaning preservation (human ok\_rate) | Flip rate (typical range) |
|---------|------------------|--------------------------------------|--------------------------|
| rules | Contraction/synonym substitution | ~100% | ~0% |
| hf\_t5 | T5-base seq2seq paraphrase | 55–67% | 5–21% |
| llm\_api | GPT-4o-mini, JSON-structured | 85–93% | 9–52% |
| textattack | Embedding-based word substitution | 28–57% | 5–30% |

The backends are ordered by increasing quality and instability-inducing potential. Rules establishes a near-null baseline. TextAttack and hf\_t5 provide intermediate-quality paraphrase sources with known quality limitations. LLM API provides the highest-quality paraphrases and consequently the most interpretable instability signal: flip rates under llm\_api are the primary instability measure reported in the main analysis.

**Source files:** `src/data/transforms/paraphrase_backends/rules.py`, `src/data/transforms/paraphrase_backends/hf_t5.py`, `src/data/transforms/paraphrase_backends/llm_api.py`, `src/data/transforms/paraphrase_backends/textattack_backend.py`, `paraphrase_human_cross_dataset_summary.csv`
