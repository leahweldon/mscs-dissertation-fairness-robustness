# Paper Notes – Granite Guardian HAP‑38M (IBM Model Card)

**Citation:** IBM Granite team. “Granite‑Guardian‑HAP‑38M” model card, 2024–2025.  
**Links:** Hugging Face model card: https://huggingface.co/ibm-granite/granite-guardian-hap-38m  
IBM Granite Guardian docs: https://www.ibm.com/granite/docs/models/guardian  
**Type:** Model card / risk‑detection classifier (Hate‑Abuse‑Profanity, English)

---

## 🧠 Core Idea
- A **lightweight, 4‑layer binary toxicity classifier** for English (**Hate/Abuse/Profanity**), designed for **low‑latency guardrailing** and **high‑throughput bulk annotation**. :contentReference[oaicite:0]{index=0}

---

## 🔍 Key Methods / Model Facts
- Task: **binary** HAP classification on plain text; trained on **several English benchmark datasets** for hateful/abusive/profane content (model card level). :contentReference[oaicite:1]{index=1}
- Implementation: Hugging Face **Transformers**; tags mention **roberta** backbone; **Apache‑2.0** license. :contentReference[oaicite:2]{index=2}
- Deployment: runs on **CPU or GPU**; intended as a guardrail in LLM pipelines and for **bulk processing** (e.g., parquet workflows shown in card/cookbooks). :contentReference[oaicite:3]{index=3}
- Family: part of **Granite Guardian** (suite of guardrail / judge models; smaller HAP‑38M is for stricter cost/latency needs). :contentReference[oaicite:4]{index=4}

---

## 📊 Results / Notes from IBM
- **Efficiency:** IBM reports HAP‑38M was **~8× faster on CPU** than a 125M sibling and **~2× faster on GPU** in internal tests (speed/latency blog). :contentReference[oaicite:5]{index=5}
- **Important limitations:** model card warns about **false positives/negatives** and **bias risk**, especially **out of distribution**; advises responsible use and evaluation. :contentReference[oaicite:6]{index=6}

---

## 🎯 Relevance to My Dissertation
- **Baseline risk detector:** Use HAP‑38M as the **main baseline** for toxicity risk detection. Compute overall **F1/AUC** and **subgroup fairness metrics** (FPR/FNR gaps, worst‑group AUC) on HateXplain, CivilComments‑WILDS, and HateCheck. :contentReference[oaicite:7]{index=7}
- **Distribution shift:** Check performance on slang/dialect and community subsets (aligns with model‑card limitations). :contentReference[oaicite:8]{index=8}
- **Operational fit:** Its **CPU efficiency** lets me run **large inference sweeps** on lab machines before moving to HPC. :contentReference[oaicite:9]{index=9}

---

## 🧰 Useful Resources
- HF model card (usage snippets, caveats). :contentReference[oaicite:10]{index=10}
- IBM Granite Guardian docs (positioning of HAP‑38M among guardrail models). :contentReference[oaicite:11]{index=11}
- IBM Research blog on the fast HAP filter (latency comparisons). :contentReference[oaicite:12]{index=12}

---

## 💡 My Thoughts / Next Steps
- Treat HAP‑38M as the **v0 baseline**.  
- Run on **HateXplain** first; log subgroup FPR/FNR and calibration by target group.  
- Add **HateCheck** to see **non‑hate confounders** and **negation** cases where over‑flagging happens.  
- Compare to a second baseline later (heavier model or different training data) to contextualise trade‑offs.
