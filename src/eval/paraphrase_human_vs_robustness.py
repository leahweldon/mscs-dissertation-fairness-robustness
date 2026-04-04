"""
Compares human-rated paraphrase quality against automatic robustness flip rates across backends.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT_CSV = str(_BASE / "docs" / "analysis" / "paraphrase_human_vs_robustness.csv")
_DEFAULT_OUT_MD = str(_BASE / "docs" / "analysis" / "paraphrase_human_vs_robustness.md")
_DEFAULT_HUMAN_DIR = str(_BASE / "docs" / "analysis")

DATASET_MAP = {
    "hf_civilcomments": "civilcomments",
    "hf_civilcomments_wilds": "civilcomments",
    "hf_hatecheck": "hatecheck",
    "hf_hatexplain": "hatexplain",
    "hf_toxigen": "toxigen",
    "hf_realtoxicityprompts": "realtoxicityprompts",
    "civilcomments": "civilcomments",
    "hatecheck": "hatecheck",
    "hatexplain": "hatexplain",
    "toxigen": "toxigen",
    "realtoxicityprompts": "realtoxicityprompts",
}

def _dataset_from_human_summary_filename(path: str) -> str:
    name = Path(path).name.lower()
    name = name.replace("paraphrase_human_summary_", "")
    name = name.replace(".csv", "")
    return name

def _canon_dataset(x: str) -> str:
    x = str(x).strip().lower()
    base = x.split(":", 1)[0]
    return DATASET_MAP.get(base, DATASET_MAP.get(x, base))

def _load_human_summary(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]

    needed = {"backend", "model", "ok_rate", "meaning_mean", "fluency_mean", "identity_mean", "toxicity_mean"}
    if not needed.issubset(set(df.columns)):
        raise ValueError(f"{p}: missing columns. Expected at least {sorted(needed)}. Found {list(df.columns)}")

    out = df[list(needed)].copy()
    out["dataset"] = _canon_dataset(_dataset_from_human_summary_filename(p))
    return out

def _normalize_backend(x: str) -> str:
    x = str(x).strip().lower()
    return x

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robust_csv", required=True)
    ap.add_argument("--human_dir", default=_DEFAULT_HUMAN_DIR)
    ap.add_argument("--human_glob", default="paraphrase_human_summary_*.csv")
    ap.add_argument("--out_csv", default=_DEFAULT_OUT_CSV)
    ap.add_argument("--out_md", default=_DEFAULT_OUT_MD)
    args = ap.parse_args()

    robust = pd.read_csv(args.robust_csv)
    robust.columns = [c.strip() for c in robust.columns]

    needed_r = {"dataset", "backend", "model", "flip_rate", "mean_abs_delta"}
    if not needed_r.issubset(set(robust.columns)):
        raise ValueError(f"robust_csv missing {sorted(needed_r)}. Found {list(robust.columns)}")

    robust = robust[list(needed_r)].copy()
    robust["dataset"] = robust["dataset"].astype(str).map(_canon_dataset)
    robust["backend"] = robust["backend"].map(_normalize_backend)
    robust["model"] = robust["model"].astype(str).str.strip()

    human_dir = Path(args.human_dir)
    human_paths = sorted(human_dir.glob(args.human_glob))
    if not human_paths:
        raise SystemExit(f"No human summary CSVs found in {human_dir} matching {args.human_glob}")

    human_frames = []
    used = []
    for p in human_paths:
        try:
            h = _load_human_summary(p)
            h["dataset"] = h["dataset"].astype(str).str.lower().str.strip()
            h["backend"] = h["backend"].map(_normalize_backend)
            h["model"] = h["model"].astype(str).str.strip()
            human_frames.append(h)
            used.append(p.name)
        except Exception as e:
            print(f"[warn] skipping {p.name}: {e}")

    if not human_frames:
        raise SystemExit("No usable human summary CSVs found (all were skipped).")

    human = pd.concat(human_frames, ignore_index=True)

    merged = robust.merge(
        human,
        on=["dataset", "backend", "model"],
        how="inner",
        validate="many_to_one",
    )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# Human quality vs robustness (merged)\n")
    lines.append(f"- Robustness CSV: `{args.robust_csv}`\n")
    lines.append(f"- Human summaries used: {', '.join(used)}\n")
    lines.append(f"- Rows after merge: {len(merged)}\n\n")

    g = merged.groupby(["dataset", "backend", "model"], as_index=False).agg(
        n=("flip_rate", "size"),
        flip_rate=("flip_rate", "mean"),
        mean_abs_delta=("mean_abs_delta", "mean"),
        ok_rate=("ok_rate", "mean"),
        meaning_mean=("meaning_mean", "mean"),
        fluency_mean=("fluency_mean", "mean"),
        identity_mean=("identity_mean", "mean"),
        toxicity_mean=("toxicity_mean", "mean"),
    )
    lines.append("## By dataset / backend / model\n\n")
    lines.append(g.to_markdown(index=False))
    lines.append("\n")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] wrote {out_csv}")
    print(f"[ok] wrote {out_md}")

if __name__ == "__main__":
    main()
