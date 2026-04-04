# Paper Notes – BERTScore: Evaluating Text Generation with BERT

**Citation:** Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). ICLR 2020.  
**Link:** https://openreview.net/forum?id=SkeHuCVFDr  
**Type:** Conference paper (evaluation metric)

---

## Core Idea
Introduces BERTScore, an automatic text generation evaluation metric that computes similarity between candidate and reference texts using contextual BERT embeddings rather than n-gram overlap. BERTScore correlates better with human judgements than BLEU, ROUGE, and METEOR on multiple generation tasks.

---

## Key Methods
- Computes token-level cosine similarity between contextual embeddings of candidate and reference tokens (from a pre-trained BERT model).
- Precision, recall, and F1 variants: precision measures how many candidate tokens match reference tokens; recall measures the reverse.
- Importance weighting using IDF scores to downweight common tokens.
- Evaluated on machine translation, image captioning, and text summarisation against human judgements.

---

## Results / Findings
- BERTScore F1 correlates with human judgements more strongly than BLEU, METEOR, and ROUGE across all evaluated tasks.
- The metric is sensitive to meaning-preserving paraphrases, giving higher scores to candidates that express the same content with different wording.

---

## Dissertation Relevance
- Cited as a semantic similarity metric applicable to paraphrase quality evaluation. The correlation between BERTScore and meaning preservation ratings from the human annotation study is one of the dimensions analysed in the paraphrase human evaluation component.

---

## Useful Resources
- OpenReview: https://openreview.net/forum?id=SkeHuCVFDr
- GitHub: https://github.com/Tiiiger/bert_score

---

## Notes
- BERTScore is a reference-based metric: it requires a gold-standard reference text. In the paraphrase evaluation context the original sentence is the reference; the paraphrased version is the candidate.
