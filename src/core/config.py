"""
Configuration utilities.

Experiments are config-driven: model and dataset choices are specified in YAML
rather than in code, so runs are reproducible and results can be traced back to
exact settings without modifying the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass(frozen=True)
class RunConfig:
    """Top-level run settings parsed from a YAML config."""
    experiment_name: str
    output_root: str = "results/runs"
    seed: int = 42


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file into a Python dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_run_config(cfg: Dict[str, Any]) -> RunConfig:
    """
    Parse the top-level run settings from a config dict.
    Raises ValueError if required fields are absent.
    """
    if "experiment_name" not in cfg:
        raise ValueError("Config must include `experiment_name`")
    return RunConfig(
        experiment_name=str(cfg["experiment_name"]),
        output_root=str(cfg.get("output_root", "results/runs")),
        seed=int(cfg.get("seed", 42)),
    )
