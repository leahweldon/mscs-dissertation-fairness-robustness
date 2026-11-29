"""Every experiment config parses and names its experiment."""
from pathlib import Path

import pytest

from src.core.config import load_yaml, parse_run_config

CONFIGS = sorted(Path("configs/experiments").rglob("*.yaml"))


def test_configs_exist():
    assert len(CONFIGS) > 50


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to("configs/experiments")))
def test_config_is_valid(path):
    cfg = load_yaml(path)
    run = parse_run_config(cfg)
    assert run.experiment_name


def test_experiment_names_are_unique():
    names = [load_yaml(p)["experiment_name"] for p in CONFIGS]
    duplicates = {n for n in names if names.count(n) > 1}
    assert not duplicates, f"duplicate experiment names: {duplicates}"


def test_missing_name_is_rejected():
    with pytest.raises(ValueError):
        parse_run_config({"seed": 1})
