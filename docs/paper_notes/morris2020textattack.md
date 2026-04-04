# Paper Notes – TextAttack: A Framework for Adversarial Attacks, Data Augmentation, and Adversarial Training in NLP

**Citation:** Morris, J. X., Lifland, E., Yoo, J. Y., Grigsby, J., Jin, D., & Qi, Y. (2020). EMNLP 2020 System Demonstrations, pp. 119–126.  
**Link:** https://aclanthology.org/2020.emnlp-demos.16/  
**Type:** Conference paper (software / framework)

---

## Core Idea
Introduces TextAttack, a modular Python framework for generating adversarial examples against NLP models, performing data augmentation, and adversarial training. The framework decomposes attacks into reusable components: goal functions, constraints, transformations, and search methods.

---

## Key Methods / Capabilities
- Four components: (1) goal function — what the attack aims to achieve; (2) constraints — what counts as a valid adversarial example; (3) transformation — how the text is modified; (4) search method — how the search space is explored.
- Implements multiple published attacks (TextFooler, BERT-Attack, DeepWordBug, etc.) as configurations of these components.
- Supports data augmentation by reusing the transformation and constraint components without a goal function.

---

## Results / Findings
- The modular design allows new attacks to be constructed by composing existing components, reducing implementation effort.
- The framework reproduces published attack success rates within a small margin for all included attack implementations.

---

## Dissertation Relevance
- TextAttack is used as one of the four paraphrase backends (alongside rules, HF-T5, and LLM API). The TextAttack paraphrase backend uses word substitution transformations to generate meaning-preserving variants.
- Results show TextAttack produces higher flip rates than rule-based and T5 backends on most datasets, consistent with its adversarial origins.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/2020.emnlp-demos.16/
- GitHub: https://github.com/QData/TextAttack
- Documentation: https://textattack.readthedocs.io

---

## Notes
- TextAttack is used here purely for paraphrase generation (data augmentation mode), not for adversarial attack evaluation. The adversarial benchmark uses separately constructed examples.
