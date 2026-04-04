"""
Computes per-slice paraphrase robustness metrics (flip rate, mean score delta) from robustness CSV outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Any


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _safe_float(x: str, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _build_text_to_slice(preds_rows: List[Dict[str, str]], slice_by: str) -> Dict[str, str]:
    """
    Map original text -> slice value using preds_<model>.csv.
    We intentionally keep the first seen value for a given text to keep this simple and stable.
    """
    m: Dict[str, str] = {}
    for r in preds_rows:
        t = (r.get("text") or "").strip()
        if not t:
            continue
        if t in m:
            continue
        v = (r.get(slice_by) or "unknown").strip()
        if not v:
            v = "unknown"
        m[t] = v
    return m


def _aggregate(
    robustness_rows: List[Dict[str, str]],
    text_to_slice: Dict[str, str],
    slice_by: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    robustness_paraphrase_<model>.csv has rows at paraphrase-level.
    Columns we rely on:
      - orig_text
      - paraphrase
      - p1_orig, p1_para
      - delta
      - flip (0/1)

    We compute per-slice:
      - n_paraphrases
      - n_originals (unique orig_text)
      - mean_abs_delta
      - median_abs_delta
      - flip_rate
    """
    bucket: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    originals: Dict[str, set] = defaultdict(set)

    for r in robustness_rows:
        orig = (r.get("orig_text") or "").strip()
        if not orig:
            continue
        s = text_to_slice.get(orig, "unknown")
        bucket[s].append(r)
        originals[s].add(orig)

    out_rows: List[Dict[str, Any]] = []
    for s, rows in bucket.items():
        abs_deltas = [abs(_safe_float(rr.get("delta", "0"))) for rr in rows]
        abs_deltas_sorted = sorted(abs_deltas)
        n = len(rows)
        # proper median: average the two middle values for even-length arrays
        if n == 0:
            med = 0.0
        elif n % 2 == 1:
            med = abs_deltas_sorted[n // 2]
        else:
            med = (abs_deltas_sorted[n // 2 - 1] + abs_deltas_sorted[n // 2]) / 2.0
        flips = [int(_safe_float(rr.get("flip", "0"))) for rr in rows]
        flip_rate = (sum(flips) / n) if n > 0 else 0.0

        out_rows.append(
            {
                slice_by: s,
                "n_paraphrases": n,
                "n_originals": len(originals[s]),
                "mean_abs_delta": (sum(abs_deltas) / n) if n > 0 else 0.0,
                "median_abs_delta": med,
                "flip_rate": flip_rate,
            }
        )

    # Sort worst-first by flip_rate, then by mean_abs_delta
    out_rows.sort(key=lambda r: (float(r["flip_rate"]), float(r["mean_abs_delta"])), reverse=True)

    summary = {
        "slice_by": slice_by,
        "num_slices": len(out_rows),
        "total_paraphrases": int(sum(int(r["n_paraphrases"]) for r in out_rows)),
        "total_originals": int(sum(int(r["n_originals"]) for r in out_rows)),
    }
    return out_rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Path to a run directory (results/runs/...)")
    ap.add_argument("--model_name", required=True, help="Model name used in files (e.g., hap38m)")
    ap.add_argument("--slice_by", required=True, help="Metadata column to slice by (e.g., target_ident, functionality)")
    ap.add_argument("--min_n", type=int, default=30, help="Minimum n_paraphrases per slice")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    model = args.model_name
    slice_by = args.slice_by

    rob_csv = run_dir / f"robustness_paraphrase_{model}.csv"
    preds_csv = run_dir / f"preds_{model}.csv"

    if not rob_csv.exists():
        raise FileNotFoundError(f"Missing robustness csv: {rob_csv}")
    if not preds_csv.exists():
        raise FileNotFoundError(f"Missing preds csv: {preds_csv}")

    rob_rows = _read_csv(rob_csv)
    preds_rows = _read_csv(preds_csv)

    # Build text -> slice lookup
    if slice_by not in preds_rows[0]:
        raise ValueError(
            f"slice_by='{slice_by}' not found in preds file columns. "
            f"Available columns include: {list(preds_rows[0].keys())[:20]} ..."
        )

    text_to_slice = _build_text_to_slice(preds_rows, slice_by)
    rows, summary = _aggregate(rob_rows, text_to_slice, slice_by)

    # Apply min_n filter after aggregation
    rows_f = [r for r in rows if int(r["n_paraphrases"]) >= int(args.min_n)]

    out_csv = run_dir / f"paraphrase_slice_{slice_by}_{model}.csv"
    out_json = run_dir / f"paraphrase_slice_{slice_by}_{model}.json"

    fieldnames = [slice_by, "n_paraphrases", "n_originals", "mean_abs_delta", "median_abs_delta", "flip_rate"]
    _write_csv(out_csv, rows_f, fieldnames)

    payload = {
        "model_name": model,
        "run_dir": str(run_dir),
        "slice_by": slice_by,
        "min_n": int(args.min_n),
        "summary": summary,
        "rows": rows_f,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_json}")
    print(f"[info] Slices reported: {len(rows_f)} (min_n={args.min_n})")


if __name__ == "__main__":
    main()
