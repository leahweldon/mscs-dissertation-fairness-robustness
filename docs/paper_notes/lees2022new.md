# Paper Notes – A New Generation of Perspective API: Efficient Multilingual Character-Level Transformers

**Citation:** Lees, A., Tran, V. Q., Tay, Y., Sorensen, J., Gupta, J., Metzler, D., & Vasserman, L. (2022). KDD 2022.  
**Link:** https://dl.acm.org/doi/10.1145/3534678.3539147  
**Type:** Conference paper (model + system)

---

## Core Idea
Describes the architecture and training behind the updated Perspective API toxicity classifier, which uses character-level multilingual transformers to improve efficiency and cross-lingual coverage while maintaining or improving accuracy on toxicity detection tasks.

---

## Key Methods
- Architecture: character-level transformer enabling multilingual tokenisation without language-specific vocabularies.
- Training data: large-scale multilingual comment data with crowd-sourced toxicity ratings.
- Evaluation: toxicity classification, cross-lingual transfer, and production-scale latency benchmarks.

---

## Results / Findings
- Character-level tokenisation achieves competitive accuracy on English while substantially improving performance on morphologically rich languages.
- Throughput improvements enable deployment at production scale without sacrificing detection quality.

---

## Dissertation Relevance
- Background reference situating the evaluated classifiers within the broader landscape of deployed content moderation systems. Perspective API is one of the most widely used production toxicity classifiers; understanding its design provides context for comparing the academic models evaluated here.

---

## Useful Resources
- ACM DL: https://dl.acm.org/doi/10.1145/3534678.3539147
- Perspective API: https://perspectiveapi.com/

---

## Notes
- Perspective API is not one of the four primary evaluated models; this paper is background context rather than a direct methodological reference.
