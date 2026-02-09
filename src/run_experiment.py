"""
Main entrypoint for running experiments.

Usage:
  python -m src.run_experiment --config configs/experiments/exp01_baselines.yaml

For now this sets up run logging correctly. Next step: wire in dataset/model execution.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.core.config import load_yaml, parse_run_config
from src.core.logging import make_run_dir, write_config_copy, write_metadata


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config file")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    run_cfg = parse_run_config(cfg)

    # repo root is assumed to be current working directory when running from repo
    repo_root = Path.cwd()

    run_dir = make_run_dir(run_cfg, repo_root)

    # Store the exact config used (as text) for reproducibility.
    cfg_text = cfg_path.read_text(encoding="utf-8")
    write_config_copy(run_dir, cfg_text)

    # Write metadata (git hash, python version, etc.)
    write_metadata(run_dir, run_cfg)

    print(f"[ok] Created run directory: {run_dir}")
    print("[next] In Step 3 we will add dataset loading and model inference here.")


if __name__ == "__main__":
    main()
