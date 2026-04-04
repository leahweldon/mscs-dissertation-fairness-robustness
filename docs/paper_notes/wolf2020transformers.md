# Paper Notes – Transformers: State-of-the-Art Natural Language Processing

**Citation:** Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., Drame, M., Lhoest, Q., & Rush, A. M. (2020). EMNLP 2020 System Demonstrations.  
**Link:** https://aclanthology.org/2020.emnlp-demos.6/  
**Type:** Conference paper (software / library)

---

## Core Idea
Introduces the HuggingFace Transformers library: a unified Python API for loading, fine-tuning, and deploying pre-trained transformer models across PyTorch and TensorFlow. Enables reproducible NLP research by standardising access to models and tokenisers.

---

## Key Methods / Capabilities
- Provides a consistent `AutoModel` / `AutoTokenizer` interface for hundreds of pre-trained models.
- Supports model fine-tuning, inference, and export via a single API regardless of the underlying framework.
- Includes `pipeline` wrappers for common tasks (text classification, token classification, generation, etc.).

---

## Results / Findings
- At publication, the library supports over 40 architectures and has been downloaded millions of times; it has become the de facto standard for loading transformer models in academic research.

---

## Dissertation Relevance
- All four evaluated models (HAP-38M, RoBERTa-toxicity, Detoxify-Unbiased, Toxic-BERT) are loaded and run via HuggingFace Transformers. The library underpins the entire inference pipeline.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/2020.emnlp-demos.6/
- HuggingFace documentation: https://huggingface.co/docs/transformers

---

## Notes
- Cited as the infrastructure reference rather than for any experimental finding. Necessary to include for methodological completeness.
