from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import requests


@dataclass(frozen=True)
class LLMApiParaphraseConfig:
    n_variants: int = 2
    timeout_s: int = 30


class LLMApiParaphraser:
    def __init__(self, cfg: LLMApiParaphraseConfig):
        self.cfg = cfg
        self.url = os.environ.get("PARAPHRASE_API_URL")
        self.key = os.environ.get("PARAPHRASE_API_KEY")
        if not self.url or not self.key:
            raise RuntimeError(
                "LLM API paraphraser requires PARAPHRASE_API_URL and PARAPHRASE_API_KEY env vars."
            )

    def paraphrase(self, text: str) -> List[str]:
        resp = requests.post(
            self.url,
            headers={"Authorization": f"Bearer {self.key}"},
            json={"text": text, "n": self.cfg.n_variants},
            timeout=self.cfg.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        paras = data.get("paraphrases") or []
        return [str(p).strip() for p in paras if str(p).strip()]
