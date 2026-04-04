# Paper Notes – Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)

**Citation:** Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). *Journal of Machine Learning Research*, 21(140), 1–67.  
**Link:** https://jmlr.org/papers/v21/20-074.html  
**Type:** Journal article (model architecture)

---

## Core Idea
Introduces T5 (Text-to-Text Transfer Transformer), a unified framework that reformulates every NLP task as a text-to-text problem. Conducts a comprehensive empirical study of transfer learning design choices at scale using the C4 dataset.

---

## Key Methods
- All tasks (translation, summarisation, classification, question answering) are cast as generating a text string given a text input.
- Pre-training on C4 (Colossal Clean Crawled Corpus), a cleaned version of Common Crawl.
- Systematic ablation of pre-training objectives, model sizes, fine-tuning strategies, and multi-task setups.
- Models range from T5-Small (60M) to T5-11B (11B parameters).

---

## Results / Findings
- T5-11B achieves state-of-the-art across GLUE, SuperGLUE, SQuAD, and CNN/DailyMail summarisation at the time of publication.
- The study identifies span-corruption as the most effective pre-training objective among those tested.
- Multi-task pre-training followed by fine-tuning outperforms pure multi-task learning without fine-tuning.

---

## Dissertation Relevance
- The HuggingFace T5 paraphrase backend used in the robustness experiments is built on T5. Understanding the model's pre-training regime provides context for why T5-based paraphrases have particular lexical and syntactic characteristics.

---

## Useful Resources
- JMLR paper: https://jmlr.org/papers/v21/20-074.html
- HuggingFace: `t5-base`, `t5-large`, and the `Vamsi/T5_Paraphrase_Paws` paraphrase-specific fine-tune used in experiments.

---

## Notes
- T5 is the architectural basis for the paraphrase backend; the specific paraphrase model (`Vamsi/T5_Paraphrase_Paws`) is fine-tuned on PAWS (Paraphrase Adversaries from Word Scrambling), which affects the type and style of paraphrases it produces.
