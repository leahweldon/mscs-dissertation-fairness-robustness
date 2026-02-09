"""
Download required NLTK corpora locally for TextAttack.

We install into: ./.nltk_data
This keeps the setup reproducible and avoids relying on global user directories.

If SSL verification fails on macOS, run:
  export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
then rerun this script.
"""

from __future__ import annotations

import os
from pathlib import Path

import certifi
import nltk

TARGET = Path(".nltk_data")
TARGET.mkdir(parents=True, exist_ok=True)

# Ensure NLTK searches here first
os.environ["NLTK_DATA"] = str(TARGET)

# Help SSL on macOS
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

PKGS = [
    "punkt",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "averaged_perceptron_tagger",
    "universal_tagset",
]

for pkg in PKGS:
    print(f"Downloading {pkg} ...")
    nltk.download(pkg, download_dir=str(TARGET))

print("Done.")
print("NLTK_DATA directory:", TARGET.resolve())
