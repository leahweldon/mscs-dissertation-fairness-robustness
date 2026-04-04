"""
Common dataset schema.

All loaders return the same minimal structure so the evaluation pipeline
is independent of the data source.
"""

from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class TextExample:
    text: str
    label: int  # 0/1 for binary tasks
