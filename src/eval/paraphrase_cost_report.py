"""
Estimates and reports API cost for LLM-based paraphrase generation runs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text) / 4))


# (input $/tok, output $/tok) — per-token prices
_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini":            (0.15e-6,  0.60e-6),
    "gpt-4o":                 (5.00e-6, 15.00e-6),
    "gpt-4o-2024-11-20":      (2.50e-6, 10.00e-6),
    "gpt-4-turbo":            (10.0e-6, 30.00e-6),
    "gpt-3.5-turbo":          (0.50e-6,  1.50e-6),
    "claude-3-5-sonnet-20241022": (3.00e-6, 15.00e-6),
    "claude-3-5-haiku-20241022":  (0.80e-6,  4.00e-6),
    "claude-3-opus-20240229":     (15.0e-6, 75.00e-6),
    "claude-3-haiku-20240307":    (0.25e-6,  1.25e-6),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_jsonl", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_md", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    cache_path = Path(args.cache_jsonl)
    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)

    in_price, out_price = _PRICING.get(args.model, (0.0, 0.0))
    if in_price == 0.0:
        print(f"[warn] model '{args.model}' not in pricing table — cost will be 0")

    total_input = 0
    total_output = 0
    calls = 0
    rows = []

    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            calls += 1

            usage = rec.get("usage", {}) or {}
            in_tok = usage.get("prompt_tokens") or usage.get("input_tokens") or rec.get("input_tokens") or 0
            out_tok = usage.get("completion_tokens") or usage.get("output_tokens") or rec.get("output_tokens") or 0

            # fall back to character estimate if API didn't log usage
            if int(in_tok) <= 0:
                prompt = rec.get("prompt") or rec.get("input") or rec.get("text") or ""
                in_tok = estimate_tokens(prompt)
            if int(out_tok) <= 0:
                paras = rec.get("paraphrases") or []
                out_text = "\n".join(str(x) for x in paras) if isinstance(paras, list) else ""
                out_tok = estimate_tokens(out_text)

            in_tok = int(in_tok)
            out_tok = int(out_tok)
            total_input += in_tok
            total_output += out_tok

            rows.append({
                "model": args.model,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": in_tok * in_price + out_tok * out_price,
            })

    total_cost = total_input * in_price + total_output * out_price

    # per-call stats
    in_arr = np.array([r["input_tokens"] for r in rows], dtype=float)
    out_arr = np.array([r["output_tokens"] for r in rows], dtype=float)
    cost_arr = np.array([r["cost_usd"] for r in rows], dtype=float)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "input_tokens", "output_tokens", "cost_usd"])
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "cost_usd": f"{r['cost_usd']:.8f}"})

    with out_md.open("w", encoding="utf-8") as f:
        f.write("# Paraphrase cost report\n\n")
        f.write(f"| Field | Value |\n|---|---|\n")
        f.write(f"| Cache | `{cache_path}` |\n")
        f.write(f"| Model | `{args.model}` |\n")
        f.write(f"| API calls | {calls} |\n")
        f.write(f"| Total input tokens | {total_input:,} |\n")
        f.write(f"| Total output tokens | {total_output:,} |\n")
        f.write(f"| Estimated cost (USD) | ${total_cost:.4f} |\n")
        if calls > 0:
            f.write(f"\n## Per-call statistics\n\n")
            f.write(f"| Metric | Mean | Std | Min | Max |\n|---|---|---|---|---|\n")
            f.write(f"| Input tokens | {in_arr.mean():.1f} | {in_arr.std(ddof=1):.1f} | {in_arr.min():.0f} | {in_arr.max():.0f} |\n")
            f.write(f"| Output tokens | {out_arr.mean():.1f} | {out_arr.std(ddof=1):.1f} | {out_arr.min():.0f} | {out_arr.max():.0f} |\n")
            f.write(f"| Cost (USD) | ${cost_arr.mean():.6f} | ${cost_arr.std(ddof=1):.6f} | ${cost_arr.min():.6f} | ${cost_arr.max():.6f} |\n")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_md}")
    print(f"[info] calls={calls} | in={total_input:,} | out={total_output:,} | cost=${total_cost:.4f}")


if __name__ == "__main__":
    main()
