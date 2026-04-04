# Notes – GPT-4o System Card

**Citation:** OpenAI. (2024). arXiv:2410.21276.  
**Link:** https://arxiv.org/abs/2410.21276  
**Type:** Technical report (model system card)

---

## Core Idea
The official system card for the GPT-4o model family, documenting architecture overview, safety evaluations, and deployment considerations. GPT-4o-mini is a smaller, lower-cost variant designed for high-throughput applications.

---

## Key Methods / Model Facts
- GPT-4o is a multimodal model (text, vision, audio); GPT-4o-mini is text-focused and optimised for latency and cost.
- System card covers red-teaming results, CBRN risk evaluation, and safety mitigations.
- API access only; model weights are not publicly available.

---

## Results / Findings
- GPT-4o achieves state-of-the-art on multiple reasoning and instruction-following benchmarks at the time of publication.
- GPT-4o-mini achieves performance competitive with earlier GPT-4 class models at substantially lower inference cost.

---

## Dissertation Relevance
- GPT-4o-mini is used as the LLM API paraphrase backend in the robustness experiments (temperature 0.4; used for n=500–600 instances per dataset). The system card provides the necessary reference for this component of the experimental pipeline.

---

## Useful Resources
- arXiv: https://arxiv.org/abs/2410.21276
- OpenAI API documentation for GPT-4o-mini access and rate limits.

---

## Notes
- Cited for methodological completeness as the source of the LLM-generated paraphrases, not for any finding about GPT-4o itself.
- The temperature setting (0.4) is a deliberate choice to balance lexical diversity against meaning preservation in the paraphrase generation task.
