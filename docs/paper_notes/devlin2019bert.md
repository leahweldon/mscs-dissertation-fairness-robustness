# Paper Notes – BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding

**Citation:** Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). NAACL 2019.  
**Link:** https://aclanthology.org/N19-1423/  
**Type:** Conference paper (model architecture)

---

## Core Idea
Introduces BERT, a deeply bidirectional transformer pre-trained via masked language modelling (MLM) and next sentence prediction (NSP). Fine-tuning on a single downstream task achieves state-of-the-art results across eleven NLP benchmarks.

---

## Key Methods
- Pre-training objectives: (1) MLM — randomly mask 15% of tokens and predict them; (2) NSP — predict whether sentence B follows sentence A.
- Architecture: transformer encoder only; BERT-base (12 layers, 110M parameters) and BERT-large (24 layers, 340M parameters).
- Pre-training data: BooksCorpus and English Wikipedia (3.3B words combined).
- Fine-tuning: a single output layer is added per task; all parameters are updated jointly.

---

## Results / Findings
- BERT-large achieves state-of-the-art on GLUE, SQuAD v1.1, SQuAD v2.0, and SWAG at the time of publication.
- Bidirectional context is shown to be critical: equivalent left-to-right and shallow-bidirectional models perform substantially worse.

---

## Dissertation Relevance
- Background reference for Toxic-BERT, which uses BERT-base-uncased as its backbone.
- Understanding the pre-training/fine-tuning paradigm is necessary context for interpreting why fine-tuned classifiers may generalise poorly across domains.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/N19-1423/
- Original code and model weights: https://github.com/google-research/bert

---

## Notes
- NSP was later shown to be a weak pre-training signal (see RoBERTa); its removal does not harm downstream performance.
- The masked token prediction strategy means BERT has no exposure to the [MASK] token at fine-tuning time — a train/test mismatch that motivated subsequent improvements.
