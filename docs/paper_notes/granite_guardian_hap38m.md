# Paper Notes – Granite Guardian HAP-38M (IBM Model Card)

**Citation:** IBM Granite team. "Granite-Guardian-HAP-38M" model card, 2024–2025.  
**Links:** Hugging Face model card: https://huggingface.co/ibm-granite/granite-guardian-hap-38m  
IBM Granite Guardian docs: https://www.ibm.com/granite/docs/models/guardian  
**Type:** Model card / risk-detection classifier (Hate-Abuse-Profanity, English)

---

## Core Idea
A lightweight, 4-layer binary toxicity classifier for English (Hate/Abuse/Profanity), designed for low-latency guardrailing and high-throughput bulk annotation.

---

## Key Methods / Model Facts
- Task: binary HAP classification on plain text; trained on several English benchmark datasets for hateful, abusive, and profane content.
- Implementation: HuggingFace Transformers; RoBERTa backbone; Apache-2.0 licence.
- Deployment: runs on CPU or GPU; intended as a guardrail in LLM pipelines and for bulk processing (e.g., parquet workflows shown in the model card and cookbooks).
- Family: part of Granite Guardian (suite of guardrail and judge models; HAP-38M targets stricter cost and latency requirements).

---

## Results / Notes from IBM
- **Efficiency:** IBM reports HAP-38M was approximately 8× faster on CPU than a 125M sibling and approximately 2× faster on GPU in internal tests.
- **Important limitations:** the model card warns about false positives/negatives and bias risk, especially out of distribution; responsible use and evaluation are advised.

---

## Dissertation Relevance
- **Baseline risk detector:** HAP-38M serves as the primary baseline for toxicity risk detection. Overall F1/AUC and subgroup fairness metrics (FPR/FNR gaps, worst-group AUC) are computed on HateXplain, CivilComments-WILDS, and HateCheck.
- **Distribution shift:** performance on slang, dialect, and community subsets aligns directly with the limitations documented in the model card.
- **Operational fit:** CPU efficiency makes large inference sweeps feasible on standard lab machines.

---

## Useful Resources
- HF model card (usage snippets, caveats).
- IBM Granite Guardian docs (positioning of HAP-38M among guardrail models).
- IBM Research blog on the fast HAP filter (latency comparisons).

---

## Notes
- HAP-38M is treated as the primary baseline (v0).
- HateXplain is the natural starting point; subgroup FPR/FNR and calibration by target group are the key metrics.
- HateCheck adds coverage of non-hate confounders and negation cases where over-flagging is most likely.
- A comparison against a heavier model or a model trained on different data would contextualise the performance trade-offs.
