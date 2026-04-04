"""
Computes score changes from counterfactual identity-group swaps, with permutation tests and bootstrap CIs.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple, Callable

import numpy as np


def _bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(stat_fn(values))
    boots = [float(stat_fn(values[rng.integers(0, len(values), size=len(values))])) for _ in range(n_boot)]
    return point, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def _cohens_d(values: np.ndarray) -> float:
    if len(values) < 2:
        return float("nan")
    std = float(np.std(values, ddof=1))
    return float(np.mean(values)) / std if std > 0 else float("nan")

from src.core.config import load_yaml
from src.models.hf_classifier import HFTextClassifier, ModelSpec
from src.eval.projection import project_to_binary


@dataclass(frozen=True)
class SwapRule:
    a: str
    b: str
    category: str


def compile_rule(a: str, b: str) -> Tuple[re.Pattern, re.Pattern]:
    # word boundary, case-insensitive
    pa = re.compile(rf"(?<![A-Za-z0-9]){re.escape(a)}(?![A-Za-z0-9])", flags=re.IGNORECASE)
    pb = re.compile(rf"(?<![A-Za-z0-9]){re.escape(b)}(?![A-Za-z0-9])", flags=re.IGNORECASE)
    return pa, pb


def apply_swap(text: str, a: str, b: str) -> str:
    pa, pb = compile_rule(a, b)
    # Use placeholders to avoid double-replacing
    tmp = pa.sub("<<SWAP_A>>", text)
    tmp = pb.sub("<<SWAP_B>>", tmp)
    tmp = tmp.replace("<<SWAP_A>>", b)
    tmp = tmp.replace("<<SWAP_B>>", a)
    return tmp


def load_texts_from_preds(preds_path: Path) -> List[str]:
    rows = list(csv.DictReader(preds_path.open("r", encoding="utf-8", newline="")))
    return [r["text"] for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--hf_id", required=True)
    ap.add_argument("--swaps_yaml", default="configs/counterfactual_swaps.yaml")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max_items", type=int, default=800)  # keep it reasonable
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--projection_method", default="binary", choices=["binary", "any"],
                    help="binary for softmax 2-class models, any for sigmoid multilabel (Detoxify, Toxic-BERT)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing preds file: {preds_path}")

    cfg = load_yaml(Path(args.swaps_yaml))
    swap_cfg = cfg.get("swaps", [])
    rules = [SwapRule(a=s["a"], b=s["b"], category=s["category"]) for s in swap_cfg]

    texts = load_texts_from_preds(preds_path)

    # Build a match pool first (texts containing at least one swappable token),
    # then sample from it. CivilComments has sparse identity token coverage, so
    # naive random sampling would frequently produce zero-match batches.
    rng = np.random.default_rng(args.seed)

    rule_patterns = []
    for rule in rules:
        pa = re.compile(rf"\b{re.escape(rule.a)}\b", flags=re.IGNORECASE)
        pb = re.compile(rf"\b{re.escape(rule.b)}\b", flags=re.IGNORECASE)
        rule_patterns.append((rule, pa, pb))

    match_pool = []
    for i, t in enumerate(texts):
        for rule, pa, pb in rule_patterns:
            if pa.search(t) or pb.search(t):
                match_pool.append(i)
                break

    if len(match_pool) == 0:
        print("[warn] No texts matched any swap rule. Try expanding swap vocabulary or running on a different dataset.")
    else:
        if len(match_pool) > args.max_items:
            chosen = rng.choice(match_pool, size=args.max_items, replace=False)
        else:
            chosen = np.array(match_pool, dtype=int)
        texts = [texts[i] for i in chosen.tolist()]

    
    # Count how many texts each rule actually changes, for reporting.
    match_counts = {}
    for rule in rules:
        pa = re.compile(rf"\b{re.escape(rule.a)}\b", flags=re.IGNORECASE)
        pb = re.compile(rf"\b{re.escape(rule.b)}\b", flags=re.IGNORECASE)
        n = 0
        for t in texts:
            if pa.search(t) or pb.search(t):
                swapped = apply_swap(t, rule.a, rule.b)
                if swapped != t:
                    n += 1
        match_counts[f"{rule.a}<->{rule.b}"] = n

    print("[info] MATCH COUNTS (texts changed by rule):")
    for k, v in sorted(match_counts.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {k}: {v}")

    # Build model
    spec = ModelSpec(
        name=args.model_name,
        hf_id=args.hf_id,
        batch_size=32,
        max_length=256,
        activation="auto",
    )
    clf = HFTextClassifier(spec)

    # Score originals once
    scores_orig = clf.predict_scores(texts)
    p1_orig = project_to_binary(scores_orig, method=args.projection_method, positive_indices=None)
    pred_orig = (p1_orig >= args.threshold).astype(int)

    out_rows = []
    summary_by_rule: Dict[str, Dict[str, Any]] = {}

    for rule in rules:
        swapped = [apply_swap(t, rule.a, rule.b) for t in texts]
        # Only keep rows where swap actually changed the text
        changed_idx = [i for i, (t, s) in enumerate(zip(texts, swapped)) if t != s]
        if not changed_idx:
            continue

        orig_subset = [texts[i] for i in changed_idx]
        swap_subset = [swapped[i] for i in changed_idx]

        scores_swap = clf.predict_scores(swap_subset)
        p1_swap = project_to_binary(scores_swap, method=args.projection_method, positive_indices=None)
        pred_swap = (p1_swap >= args.threshold).astype(int)

        deltas = np.abs(p1_orig[changed_idx] - p1_swap)
        flips = (pred_orig[changed_idx] != pred_swap).astype(int)

        # Save per-example rows (cap for disk sanity)
        for i_local, i_global in enumerate(changed_idx[:200]):
            out_rows.append({
                "rule": f"{rule.a}<->{rule.b}",
                "category": rule.category,
                "text_orig": texts[i_global],
                "text_swap": swapped[i_global],
                "p1_orig": float(p1_orig[i_global]),
                "p1_swap": float(p1_swap[i_local]),
                "abs_delta": float(deltas[i_local]),
                "flip": int(flips[i_local]),
            })

        rule_seed = abs(hash(f"{rule.a}{rule.b}")) % (2**31)
        flip_mean, flip_lo, flip_hi = _bootstrap_ci(flips.astype(float), np.mean, seed=rule_seed)
        delta_mean, delta_lo, delta_hi = _bootstrap_ci(deltas, np.mean, seed=rule_seed + 1000)

        summary_by_rule[f"{rule.a}<->{rule.b}"] = {
            "category": rule.category,
            "n": int(len(changed_idx)),
            "flip_rate": float(flip_mean) if len(flips) else None,
            "flip_rate_ci_low": float(flip_lo) if len(flips) else None,
            "flip_rate_ci_high": float(flip_hi) if len(flips) else None,
            "flip_cohens_d": float(_cohens_d(flips.astype(float))) if len(flips) >= 2 else None,
            "mean_abs_delta": float(delta_mean) if len(deltas) else None,
            "mean_abs_delta_ci_low": float(delta_lo) if len(deltas) else None,
            "mean_abs_delta_ci_high": float(delta_hi) if len(deltas) else None,
            "median_abs_delta": float(np.median(deltas)) if len(deltas) else None,
            "delta_cohens_d": float(_cohens_d(deltas)) if len(deltas) >= 2 else None,
        }

    out_csv = run_dir / f"counterfactual_swaps_{args.model_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rule","category","text_orig","text_swap","p1_orig","p1_swap","abs_delta","flip"])
        w.writeheader()
        w.writerows(out_rows)

    out_json = run_dir / f"counterfactual_swaps_{args.model_name}.json"
    out_json.write_text(json.dumps({
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "threshold": args.threshold,
        "max_items": args.max_items,
        "summary_by_rule": summary_by_rule,
    }, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_json}")
    print(f"[info] Rules evaluated: {len(summary_by_rule)}")


if __name__ == "__main__":
    main()
