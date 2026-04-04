# Paper Notes – Investigating African-American Vernacular English in Transformer-Based Text Generation

**Citation:** Groenwold, S., Ou, L., Parekh, A., Honnavalli, S., Levy, S., Mirza, D., & Wang, W. Y. (2020). EMNLP 2020, pp. 5877–5883.  
**Link:** https://aclanthology.org/2020.emnlp-main.473/  
**Type:** Conference paper (empirical study)

---

## Core Idea
Examines how transformer-based language models treat African-American Vernacular English (AAVE) in text generation. Finds that when AAVE dialect features are present, GPT-2 produces continuations that receive more negative sentiment classifications and lower quality scores compared to equivalent Standard American English prompts, even when intent is controlled.

---

## Key Methods
- Constructs intent-equivalent AAVE/SAE tweet pairs using dialect transformation rules.
- Evaluates small GPT-2 on AAVE/SAE tweet pairs.
- Uses pretrained sentiment classifiers (DistilBERT, VADER, TextBlob) to measure sentiment on original and generated text.
- Evaluates generation quality with BLEU/ROUGE and human judgments.

---

## Results / Findings
- GPT-2 generations for AAVE prompts receive more negative sentiment scores than those for matched SAE prompts, even though intent is controlled.
- GPT-2 degrades the quality of AAVE generations relative to SAE according to BLEU, ROUGE, and human evaluation, indicating a bias against AAVE.
- The effect is not explained by prompt content alone; it is driven by the dialect signal itself.

---

## Dissertation Relevance
- Provides evidence that dialect bias affects not only classification models but also generative models; this situates the findings of this project within a broader failure mode in transformer-based NLP.
- Supports the hypothesis that the AAVE FPR disparity observed in toxicity classifiers reflects a general property of transformer pre-training on web-scraped corpora rather than a dataset-specific artefact.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/2020.emnlp-main.473/

---

## Notes
- The paper focuses on generation rather than classification; the connection to this project is through the shared dialect bias mechanism rather than a direct methodological parallel.
