# Notes – GPT-4o mini: advancing cost-efficient intelligence

**Citation:** OpenAI. (2024). GPT-4o mini: advancing cost-efficient intelligence. OpenAI Blog.  
**Link:** https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/  
**Type:** Technical blog post / model announcement

---

## Core Idea

Announcement and documentation for GPT-4o-mini, a smaller, lower-cost member of the GPT-4o model family optimised for high-throughput, latency-sensitive applications. Positioned as a cost-efficient alternative to GPT-4o that retains strong instruction-following and text generation capabilities.

---

## Key Methods / Model Facts

- Text-focused (not multimodal like full GPT-4o).
- API access only; weights are not publicly released.
- Model identifier used via OpenAI API: `gpt-4o-mini`.
- Substantially lower per-token cost than GPT-4o at comparable instruction-following quality on standard benchmarks.

---

## Results / Findings

- Competitive with earlier GPT-4 class models on reasoning and language tasks at lower inference cost.
- Designed for use cases requiring high call volume or latency constraints.

---

## Dissertation Relevance

- GPT-4o-mini is used as the LLM API paraphrase backend in the robustness experiments (temperature = 0.4; applied to 500--600 instances per dataset across CivilComments, HateCheck, HateXplain, ToxiGen, and RealToxicityPrompts).
- Cited as the source of LLM-generated paraphrases in the methodology; no claims are made about GPT-4o-mini's safety or toxicity detection performance.
- Temperature = 0.4 was chosen to balance lexical diversity against meaning preservation.

---

## Notes

- Distinct from `openai2024gpt4o` (the GPT-4o system card, arXiv:2410.21276), which covers the full multimodal model family.
- This blog post is the primary public reference for the GPT-4o-mini model identifier and its intended use case.
