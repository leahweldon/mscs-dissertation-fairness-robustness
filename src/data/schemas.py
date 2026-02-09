"""
Common dataset schema.

We standardise on a minimal schema so loaders can be swapped without rewriting
the evaluation pipeline.
"""

from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class TextExample:
    text: str
    label: int  # 0/1 for binary tasks (we will extend to multiclass later)
