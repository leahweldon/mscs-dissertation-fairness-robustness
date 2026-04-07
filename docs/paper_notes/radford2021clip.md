# Paper Notes – Learning Transferable Visual Models From Natural Language Supervision (CLIP)

**Citation:** Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., et al. (2021). ICML 2021, pp. 8748–8763.  
**Link:** https://proceedings.mlr.press/v139/radford21a.html  
**Type:** Conference paper (multimodal representation learning)

---

## Core Idea
Trains a dual-encoder model (image encoder + text encoder) on 400M image-caption pairs using a contrastive objective, producing a shared embedding space where semantically aligned image-text pairs are close. The resulting CLIP score (cosine similarity between image and caption embeddings) measures image-text semantic alignment without task-specific labels.

---

## Key Methods
- **Architecture:** ViT image encoder + Transformer text encoder; trained with InfoNCE contrastive loss on WebImageText (400M pairs).
- **Zero-shot transfer:** class labels are embedded as text prompts ("a photo of a {class}"); the image is classified by nearest-neighbour lookup in text embedding space.
- **CLIP score:** cosine similarity between image and text embeddings; widely used as a semantic alignment filter in downstream pipelines.

---

## Results / Findings
- Achieves competitive zero-shot performance on ImageNet and 27 downstream datasets without any task-specific training.
- CLIP scores correlate well with human judgements of image-caption relevance.
- The shared embedding space is robust to domain shift across diverse image types.

---

## Dissertation Relevance
- Cited in the Future Work section (multimodal content moderation extension): CLIP scores proposed as a semantic alignment filter to select high-quality image-caption pairs for evaluating whether text-only toxicity classifiers can detect harmful content conveyed through images.
- Analogy drawn to BERTScore as a quality filter in the paraphrase robustness analysis: CLIP score plays the same role for image-caption semantic fidelity.

---

## Useful Resources
- ICML proceedings: https://proceedings.mlr.press/v139/radford21a.html
- OpenAI blog / model weights: https://openai.com/research/clip

---

## Notes
- CLIP is cited solely for its relevance to the speculative multimodal extension in Future Work; it is not used in any experiments in this dissertation.
- The analogy to BERTScore as a quality gate is the key connection to justify citing CLIP in a text-focused dissertation.
