# Paper Notes – All You Need is "Love": Evading Hate Speech Detection

**Citation:** Gröndahl et al., 2018  
**Link:** https://aclanthology.org/W18-5112  
**Type:** Paper

## Core Idea
Systematic evaluation of simple text perturbation strategies (typos, character substitutions, word replacements, appending innocuous words) for evading seven hate speech classifiers. Finds that trivial surface-level modifications bypass most models with high success rates, exposing fragility to character-level attacks.

## Key Methods
Seven hate speech classifiers evaluated. Attack strategies: character-level substitutions (leet speak, special characters), word-level replacements (synonyms, slang), and appending positive words (e.g. "love"). Datasets: Twitter and Stormfront hate speech corpora. Evaluation: bypass rate per attack type per model.

## Results / Findings
Appending the word "love" to hate speech bypasses most classifiers. Character substitutions and deliberate typos are highly effective. No single model is robust to all attack types. Models trained on one corpus generalise poorly to attack patterns tuned on another.

## Dissertation Relevance
Direct precedent for the character-level adversarial evaluation (leetspeak, target masking). Motivates why surface-level fragility is expected in BERT/RoBERTa-family classifiers and supports the interpretation that character-level bypass rates reflect a tokenisation-level vulnerability rather than a semantic one. Cited alongside Morris et al. (2020) in the robustness background.

## Useful Resources
ACL Anthology: https://aclanthology.org/W18-5112  
ALW2 workshop proceedings.

## Notes
One of the earliest systematic evasion studies for hate speech; predates transformer-based classifiers. Results transfer well: the same bypass strategies remain effective against the four models evaluated in this dissertation.
