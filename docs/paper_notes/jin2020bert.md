# Paper Notes – Is BERT Really Robust? A Strong Baseline for Natural Language Attack on Text Classification and Entailment

**Citation:** Jin, D., Jin, Z., Zhou, J. T., & Szolovits, P. (2020). AAAI 2020, pp. 8018–8025.  
**Link:** https://ojs.aaai.org/index.php/AAAI/article/view/6311  
**Type:** Conference paper (adversarial NLP / methodology)

---

## Core Idea
Introduces TextFooler, an adversarial attack that generates semantically similar, human-imperceptible adversarial examples by substituting words with their nearest semantic neighbours. Demonstrates that BERT and other transformer classifiers are highly vulnerable to this word-level perturbation, significantly overturning the assumption that deep models are inherently robust.

---

## Key Methods
- TextFooler: (1) rank words in the sentence by their contribution to the classification decision; (2) replace the most important words with semantically similar alternatives (from a pre-trained embedding space) that satisfy grammaticality and semantic similarity constraints.
- Evaluated on six text classification and NLI datasets; attacks five models including BERT, WordLSTM, and WordCNN.
- Semantic similarity measured via USE (Universal Sentence Encoder) cosine similarity; a minimum threshold filters semantically divergent substitutions.

---

## Results / Findings
- TextFooler reduces BERT's accuracy from over 90% to under 10% on several datasets with human-imperceptible perturbations.
- Success rates are consistently high across models and tasks; no evaluated model is substantially more robust than others.
- Human evaluation confirms that adversarial examples preserve meaning and are grammatically natural.

---

## Dissertation Relevance
- Provides context and motivation for why word-substitution paraphrase backends (TextAttack) introduce robustness instability. The vulnerability of BERT-class models to synonym substitution is directly relevant to interpreting the TextAttack flip rates observed in the paraphrase robustness experiments.

---

## Useful Resources
- AAAI proceedings: https://ojs.aaai.org/index.php/AAAI/article/view/6311
- DOI: https://doi.org/10.1609/aaai.v34i05.6311
- TextFooler code: https://github.com/jind11/TextFooler

---

## Notes
- TextFooler is the attack implemented in TextAttack and used as the TextAttack paraphrase backend in this project. The word-substitution mechanism explains why TextAttack produces higher flip rates than rule-based or T5 paraphrase methods.
