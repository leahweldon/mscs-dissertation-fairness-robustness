"""
Run logging utilities.

Each experiment run writes into a timestamped directory under results/runs/,
containing a copy of the config, a metadata snapshot (git commit, platform,
Python version), and all output files (predictions, metrics, plots).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from .config import RunConfig


def _git_commit_hash(repo_root: Path) -> Optional[str]:
    """Best-effort git commit hash capture for traceability."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return None


def _safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def make_run_dir(run_cfg: RunConfig, repo_root: Path) -> Path:
    """
    Create a unique run directory:
    results/runs/YYYY-MM-DD_HHMMSS_<experiment_name>/
    """
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_name = f"{ts}_{run_cfg.experiment_name}"
    run_dir = Path(run_cfg.output_root) / run_name
    run_dir = repo_root / run_dir
    _safe_mkdir(run_dir)
    return run_dir


def write_metadata(run_dir: Path, run_cfg: RunConfig, extra: Dict[str, Any] | None = None) -> None:
    """Write a metadata.json file into the run directory."""
    repo_root = run_dir
    # Walk up until we find .git (best effort)
    while repo_root != repo_root.parent and not (repo_root / ".git").exists():
        repo_root = repo_root.parent

    meta: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment_name": run_cfg.experiment_name,
        "seed": run_cfg.seed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": _git_commit_hash(repo_root),
        "cwd": os.getcwd(),
    }
    if extra:
        meta.update(extra)

    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_config_copy(run_dir: Path, cfg_text: str) -> None:
    """Store the exact YAML config used for this run."""
    (run_dir / "config_used.yaml").write_text(cfg_text, encoding="utf-8")


def write_json(run_dir: Path, name: str, payload: Dict[str, Any]) -> Path:
    """Convenience helper for writing small JSON outputs."""
    out_path = run_dir / name
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
