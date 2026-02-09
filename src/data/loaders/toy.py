"""
Small toy CSV loader.

This loader supports quick smoke tests with a tiny CSV that has:
- text,label

It is intentionally strict: bad schema should fail early.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from ..schemas import TextExample


def load_toy_csv(path: str | Path) -> List[TextExample]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Toy dataset not found: {path}")

    examples: List[TextExample] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        required = {"text", "label"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Toy CSV must contain columns {sorted(required)}. Found: {reader.fieldnames}")

        for i, row in enumerate(reader, start=1):
            text = (row.get("text") or "").strip()
            if not text:
                raise ValueError(f"Row {i}: empty text")

            label_raw = (row.get("label") or "").strip()
            if label_raw not in {"0", "1"}:
                raise ValueError(f"Row {i}: label must be 0/1, got: {label_raw}")

            examples.append(TextExample(text=text, label=int(label_raw)))

    return examples
