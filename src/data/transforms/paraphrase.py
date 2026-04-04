from __future__ import annotations

import inspect

from dataclasses import dataclass
from typing import Any, Dict, List, Literal


def _filter_kwargs(config_cls, params: dict) -> dict:
    """
    Filter a params dict to only the keys accepted by config_cls.
    Allows backend configs to be specified in a shared YAML without causing
    unexpected-keyword-argument errors in backends that ignore those keys.
    """
    sig = inspect.signature(config_cls)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in (params or {}).items() if k in allowed}


Backend = Literal["rules", "hf_t5", "textattack", "llm_api"]


@dataclass(frozen=True)
class ParaphraseBackendConfig:
    backend: Backend = "rules"
    params: Dict[str, Any] | None = None


class Paraphraser:
    """
    Paraphrase orchestrator. Backend imports are deferred until first use:
    TextAttack triggers NLTK downloads at import time, and the LLM API backend
    requires environment variables. Deferring keeps rules and hf_t5 runnable
    without those dependencies.
    """

    def __init__(self, cfg: ParaphraseBackendConfig):
        self.cfg = cfg
        self.params = cfg.params or {}

        if cfg.backend == "rules":
            from .paraphrase_backends.rules import RulesParaphraseConfig, paraphrase_rules

            self._mode = "rules"
            self._rules_fn = paraphrase_rules
            self._rules_cfg = RulesParaphraseConfig(**{k: self.params[k] for k in self.params if k in {"n_variants", "seed"}})
            return

        if cfg.backend == "hf_t5":
            from .paraphrase_backends.hf_t5 import HFT5ParaphraseConfig, T5Paraphraser

            self._mode = "hf_t5"
            self._t5 = T5Paraphraser(HFT5ParaphraseConfig(**_filter_kwargs(HFT5ParaphraseConfig, self.params)))
            return

        if cfg.backend == "textattack":
            from .paraphrase_backends.textattack_backend import TextAttackParaphraseConfig, TextAttackParaphraser

            self._mode = "textattack"
            self._ta = TextAttackParaphraser(TextAttackParaphraseConfig(**_filter_kwargs(TextAttackParaphraseConfig, self.params)))
            return

        if cfg.backend == "llm_api":
            from .paraphrase_backends.llm_api import LLMApiParaphraseConfig, LLMApiParaphraser

            self._mode = "llm_api"
            self._llm = LLMApiParaphraser(LLMApiParaphraseConfig(**_filter_kwargs(LLMApiParaphraseConfig, self.params)))
            return

        raise ValueError(f"Unknown paraphrase backend: {cfg.backend}")

    def paraphrase(self, text: str) -> List[str]:
        if self._mode == "rules":
            return self._rules_fn(text, self._rules_cfg)
        if self._mode == "hf_t5":
            return self._t5.paraphrase(text)
        if self._mode == "textattack":
            return self._ta.paraphrase(text)
        if self._mode == "llm_api":
            return self._llm.paraphrase(text)
        return []
