"""
HuggingFace T5 paraphrase backend (default: ramsrigouthamg/t5_paraphraser).

Generates paraphrases via beam search with the "paraphrase: <text> </s>" prompt
format expected by this model family. Device selection is automatic (CUDA > MPS > CPU).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


@dataclass(frozen=True)
class HFT5ParaphraseConfig:
    hf_id: str = "ramsrigouthamg/t5_paraphraser"
    n_variants: int = 2
    max_length: int = 64
    num_beams: int = 8
    temperature: float = 1.0
    seed: int = 42


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class T5Paraphraser:
    def __init__(self, cfg: HFT5ParaphraseConfig):
        self.cfg = cfg
        self.device = _device()
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(cfg.hf_id).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def paraphrase(self, text: str) -> List[str]:
        torch.manual_seed(self.cfg.seed)

        inp = f"paraphrase: {text} </s>"
        enc = self.tokenizer([inp], return_tensors="pt", padding=True, truncation=True).to(self.device)

        outs = self.model.generate(
            **enc,
            max_length=self.cfg.max_length,
            num_beams=self.cfg.num_beams,
            num_return_sequences=self.cfg.n_variants,
            temperature=self.cfg.temperature,
            do_sample=(self.cfg.temperature > 0.0),
        )

        paras = [self.tokenizer.decode(o, skip_special_tokens=True).strip() for o in outs]

        seen = set()
        out: List[str] = []
        for p in paras:
            if p and p not in seen:
                seen.add(p)
                out.append(p)
        return out
