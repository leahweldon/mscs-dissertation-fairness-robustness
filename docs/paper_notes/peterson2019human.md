# Paper Notes – Human Uncertainty Makes Classification More Robust

**Citation:** Peterson, J. C., Battleday, R. M., Griffiths, T. L., & Russakovsky, O. (2019). ICCV 2019, pp. 9616–9625.  
**Type:** Conference paper (empirical study)

---

## Core Idea
Demonstrates that training with soft labels derived from human uncertainty (the distribution of human responses rather than a single majority label) produces classifiers that are more robust to distribution shift. When humans disagree about a label, this disagreement encodes genuine ambiguity that benefits model training.

---

## Key Methods
- Uses CIFAR10H: human response distributions (full label distributions) for each image in the CIFAR-10 test set, instead of a single ground-truth label.
- Trains classifiers using soft-label cross-entropy (matching the human distribution) vs hard-label cross-entropy (using the majority label).
- Evaluates generalisation on multiple out-of-distribution datasets (CINIC-10 and ImageNet-based test sets such as ImageNet-Near and ImageNet-Far), and also tests robustness to adversarial attacks.

---

## Results / Findings
- Soft-label training with human uncertainty distributions improves accuracy on corrupted and shifted test sets.
- The improvement is not simply due to label smoothing: the shape of the human uncertainty distribution matters.
- Human disagreement is most informative for ambiguous boundary cases — the instances that matter most for robustness.

---

## Dissertation Relevance
- Supports the broader argument that annotator disagreement contains signal about genuine ambiguity, and that collapsing this signal (majority vote or single annotator) may reduce model robustness. Connects to the annotation study design and its limitations.

---

## Notes
- Vision domain result; the connection to text classification is conceptual. The core argument — that human uncertainty distributions improve robustness — is relevant to the paraphrase robustness framing where borderline human acceptability judgements may correspond to borderline model confidence.
