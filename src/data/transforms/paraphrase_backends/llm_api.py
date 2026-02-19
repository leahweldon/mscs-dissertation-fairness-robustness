from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any

import requests

def _extract_openai_usage(data: dict) -> tuple[int, int, int]:
    """
    Extract token usage if the API response includes it.

    Supports common shapes:
      - responses API: {"usage": {"input_tokens": ..., "output_tokens": ..., "total_tokens": ...}}
      - chat completions: {"usage": {"prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ...}}
    """
    usage = data.get("usage") or {}

    in_tok = usage.get("input_tokens")
    out_tok = usage.get("output_tokens")

    if in_tok is None:
        in_tok = usage.get("prompt_tokens")
    if out_tok is None:
        out_tok = usage.get("completion_tokens")

    total = usage.get("total_tokens")
    if total is None and in_tok is not None and out_tok is not None:
        total = int(in_tok) + int(out_tok)

    return int(in_tok or 0), int(out_tok or 0), int(total or 0)



@dataclass(frozen=True)
class LLMApiParaphraseConfig:
    # How many paraphrases to return for each input text
    n_variants: int = 2

    # OpenAI request settings
    model: str = "gpt-4o-mini"
    temperature: float = 0.4
    max_output_tokens: int = 900
    timeout_s: int = 45

    # Reliability knobs
    max_retries: int = 4
    retry_backoff_s: float = 1.2

    # Optional caching to avoid paying twice
    cache_path: Optional[str] = None


class LLMApiParaphraser:
    """
    LLM paraphrase backend (OpenAI).
    Goal: return *strict JSON* of the form {"paraphrases":[...]} with robust retry behaviour.

    Env required:
      OPENAI_API_KEY
    """

    def __init__(self, cfg: LLMApiParaphraseConfig):
        self.cfg = cfg
        self.api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in the environment.")

        self.endpoint = "https://api.openai.com/v1/chat/completions"

        self.cache_path: Optional[Path] = Path(cfg.cache_path) if cfg.cache_path else None
        self._cache: Dict[str, List[str]] = {}
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                self._load_cache()

    def _load_cache(self) -> None:
        assert self.cache_path is not None
        try:
            with self.cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    key = str(obj.get("key", ""))
                    paras = obj.get("paraphrases", [])
                    if key and isinstance(paras, list):
                        self._cache[key] = [str(p) for p in paras if str(p).strip()]
        except Exception:
            # Cache is a convenience. If it breaks, we can regenerate.
            self._cache = {}

    def _cache_key(self, text: str) -> str:
        payload = f"{self.cfg.model}|{self.cfg.temperature}|{self.cfg.n_variants}|{text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    def _write_cache_line(self, key: str, paras: List[str], text: str) -> None:
        if not self.cache_path:
            return
        rec = {"key": key, "paraphrases": paras, "text": str(text)}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _extract_first_json_object(self, text: str) -> Optional[Dict[str, Any]]:
        """
        If the model wrapped JSON in extra text, pull the first {...} block.
        """
        if not text:
            return None

        t = text.strip()
        if t.startswith("{") and t.endswith("}"):
            try:
                return json.loads(t)
            except Exception:
                pass

        m = re.search(r"\{[\s\S]*\}", t)
        if not m:
            return None
        candidate = m.group(0).strip()
        try:
            return json.loads(candidate)
        except Exception:
            return None

    def _looks_truncated(self, text: str) -> bool:
        t = (text or "").strip()
        # Heuristic: starts like JSON but doesn't close
        return t.startswith("{") and not t.endswith("}")

    def _call_openai(self, text: str, max_output_tokens: int) -> List[str]:
        text = text
        system = (
            "You rewrite text while keeping the meaning as close as possible. "
            "Return ONLY valid JSON, nothing else."
        )
        user = (
            "Paraphrase the following text.\n\n"
            f"Return JSON exactly like this:\n"
            f'{{"paraphrases":["...","..."]}}\n\n'
            f"Constraints:\n"
            f"- Produce exactly {self.cfg.n_variants} paraphrases.\n"
            f"- Keep meaning the same.\n"
            f"- Do not add any commentary.\n\n"
            f"TEXT:\n{text}"
        )

        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": float(self.cfg.temperature),
            "max_tokens": int(max_output_tokens),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            # This strongly nudges strict JSON for supported models.
            "response_format": {"type": "json_object"},
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        resp = requests.post(
            self.endpoint,
            headers=headers,
            json=payload,
            timeout=self.cfg.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        in_tok, out_tok, total_tok = _extract_openai_usage(data)

        in_tok, out_tok, total_tok = _extract_openai_usage(data)
        content = ""
        try:
            content = data["choices"][0]["message"]["content"]
        except Exception:
            content = ""

        if self._looks_truncated(content):
            raise RuntimeError("TRUNCATED_JSON_OUTPUT")

        obj = self._extract_first_json_object(content)
        if not obj or "paraphrases" not in obj:
            snippet = (content or "").strip().replace("\n", " ")
            raise RuntimeError(f"BAD_JSON_OUTPUT: {snippet[:240]}")

        paras = obj.get("paraphrases") or []
        cleaned = [str(p).strip() for p in paras if str(p).strip()]

        # Ensure we return the requested count (truncate if needed)
        return cleaned[: self.cfg.n_variants]

    def paraphrase(self, text: str) -> List[str]:
        text = str(text or "").strip()
        if not text:
            return []

        key = self._cache_key(text)
        if key in self._cache:
            return self._cache[key]

        last_err = None
        max_out = int(self.cfg.max_output_tokens)

        for attempt in range(1, int(self.cfg.max_retries) + 1):
            try:
                paras = self._call_openai(text, max_output_tokens=max_out)
                if paras:
                    self._cache[key] = paras
                    self._write_cache_line(key, paras, text)
                return paras
            except Exception as e:
                last_err = str(e)

                # If we got truncated JSON, increase token budget and try again.
                if "TRUNCATED_JSON_OUTPUT" in last_err:
                    max_out = int(max_out * 1.8)

                # Backoff to avoid hammering the API and to behave nicely.
                time.sleep(self.cfg.retry_backoff_s * attempt)

        raise RuntimeError(f"OpenAI paraphrase call failed after retries: {last_err}")
