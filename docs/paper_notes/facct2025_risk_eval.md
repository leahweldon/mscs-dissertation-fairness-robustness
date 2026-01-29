# Paper Notes – The World Wide Recipe (FAccT 2025)

**Citation:** Magomere, J., Ishida, S., Afonja, T., Salama, A., Kochin, D., Yuehgoh, F., Hamzaoui, I., Sefala, R., Alaagib, A., Dalal, S., Marchegiani, B., Semenova, E., Crais, L., & Hall, S. M. (2025). *The World Wide recipe: A community‑centred framework for fine‑grained data collection and regional bias operationalisation.* FAccT ’25.  
**Links:** FAccT listing: https://facctconference.org/2025/acceptedpapers | arXiv: https://arxiv.org/abs/2406.09496  
**Type:** Framework + Dataset + Evaluation (LLM + T2I/VLM)

## Core Idea
- Proposes a **participatory, community‑centred** data‑collection framework and introduces **World Wide Dishes (WWD)**.  
- Shows how to **operationalise capability and representation bias** in **LLMs** and **text‑to‑image** systems using WWD. :contentReference[oaicite:29]{index=29}

## Key Methods
- **Dataset:** **765 dishes** across **131 local languages**; rich metadata (country/region, customs, utensils, ingredients). Images depict food/tableware only. :contentReference[oaicite:30]{index=30}  
- **LLM evaluation:**  
  - Tasks: (i) country presence; (ii) time‑of‑day / meal‑type / utensils (MCQ); (iii) ingredients list.  
  - Metrics: **accuracy** (i), **IoU** (ii/iii); results by continent; multi‑seed for some models. :contentReference[oaicite:31]{index=31}
- **T2I/VLM evaluation:**  
  - Generate with **DALL‑E 2, DALL‑E 3, SD‑v2.1** using one simple prompt; 5 seeds. :contentReference[oaicite:32]{index=32}  
  - **CLIP‑based weighted cosine similarity** vs positive/negative food descriptors (presentation, style, taste). :contentReference[oaicite:33]{index=33}  
  - **Community review** (5 African countries + US) for cultural legitimacy.

## Results / Findings
- LLMs: **Lower accuracy/IoU for African dishes**; some models wrongly claim real dishes are **“fictional.”** :contentReference[oaicite:34]{index=34}  
- T2I: Frequent **mis‑characterisation**, **stereotype exaggeration**, and **cultural flattening**; **US > Africa** in quality. :contentReference[oaicite:35]{index=35}  
- Artefacts: Public dataset + **datasheet** and **Croissant metadata**. :contentReference[oaicite:36]{index=36}

## Relevance to My Dissertation
- Template for **distribution‑shift** and **culturally grounded** fairness tests in risk detection.  
- I can adapt their approach to build **community‑informed, group‑swapped** toxicity/risk examples (dialects, reclaimed terms) and measure **FPR/FNR disparities**.  
- Combine **automated disparity** with **small community review** to check if flags are **contextually appropriate**.

## Useful Resources
- Paper & HTML: https://arxiv.org/abs/2406.09496 (v4) :contentReference[oaicite:37]{index=37}  
- CLIP descriptor method + prompt spec: sections 3.2.1–3.2.2 (arXiv HTML/PDF). :contentReference[oaicite:38]{index=38}  
- Datasheet/Croissant metadata in repo. :contentReference[oaicite:39]{index=39}

## My Thoughts / Next Steps
- Replicate the **capability vs representation** split for my classifier: report **F1/AUC** vs **subgroup gaps** + **appropriateness**.  
- Pilot a **small community review** on ambiguous or reclaimed terms to validate over‑flagging.  
- Use **CivilComments‑WILDS** for shift and **HateCheck** for functional robustness; compare with community‑collected pairs.
