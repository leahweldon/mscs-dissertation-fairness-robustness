# Paper Notes – The World Wide Recipe (FAccT 2025)

**Citation:** Magomere, J., Ishida, S., Afonja, T., Salama, A., Kochin, D., Yuehgoh, F., Hamzaoui, I., Sefala, R., Alaagib, A., Dalal, S., Marchegiani, B., Semenova, E., Crais, L., & Hall, S. M. (2025). *The World Wide recipe: A community-centred framework for fine-grained data collection and regional bias operationalisation.* FAccT '25.  
**Links:** FAccT listing: https://facctconference.org/2025/acceptedpapers | arXiv: https://arxiv.org/abs/2406.09496  
**Type:** Framework + Dataset + Evaluation (LLM + T2I/VLM)

## Core Idea
- Proposes a participatory, community-centred data-collection framework and introduces the World Wide Dishes (WWD) dataset.  
- Demonstrates how to operationalise capability and representation bias in LLMs and text-to-image systems using WWD.

## Key Methods
- **Dataset:** 765 dishes across 131 local languages; rich metadata (country/region, customs, utensils, ingredients); images depict food and tableware only.  
- **LLM evaluation:**  
  - Tasks: (i) country presence; (ii) time-of-day / meal-type / utensils (MCQ); (iii) ingredients list.  
  - Metrics: accuracy (i), IoU (ii/iii); results reported by continent; multi-seed for some models.  
- **T2I/VLM evaluation:**  
  - Generation using DALL-E 2, DALL-E 3, and SD-v2.1 with a single simple prompt; 5 seeds.  
  - CLIP-based weighted cosine similarity against positive/negative food descriptors (presentation, style, taste).  
  - Community review across 5 African countries and the US for cultural legitimacy.

## Results / Findings
- LLMs: lower accuracy/IoU for African dishes; some models incorrectly classify real dishes as fictional.  
- T2I: frequent mis-characterisation, stereotype exaggeration, and cultural flattening; US dishes rated higher in quality than African dishes.  
- Artefacts: public dataset with datasheet and Croissant metadata.

## Dissertation Relevance
- Provides a template for distribution-shift and culturally grounded fairness testing in risk detection.  
- The community-informed group-swap approach is directly applicable to building toxicity and risk examples grounded in dialects and reclaimed terms, with FPR/FNR disparities as the evaluation target.  
- The combination of automated disparity measurement with small-scale community review offers a practical model for checking contextual appropriateness of flagging decisions.

## Useful Resources
- Paper and HTML: https://arxiv.org/abs/2406.09496 (v4)  
- CLIP descriptor method and prompt specification: sections 3.2.1–3.2.2 (arXiv HTML/PDF).  
- Datasheet and Croissant metadata in the repository.

## Notes
- The capability vs representation split maps naturally onto classifier evaluation: F1/AUC vs subgroup gaps alongside a measure of appropriateness.  
- CivilComments-WILDS is suitable for distribution shift and HateCheck for functional robustness; comparison with community-collected pairs is a natural extension.
