"""Compare a Session B pair run: llama.cpp default split vs planner adaptive -ts split.

Reads the raw llama-bench CSV files produced by rental/session_b.sh
(rental-<date>-<card0>+<card1>-default.csv and ...-adaptive.csv), pairs decode rows by model
and depth, and reports measured adaptive/default ratios and gains. Optionally compares with the
planner prediction JSON from `node rental/planner_split.js CARD0 CARD1` (which is a simulation
at context 4096, so the depth-4096 rows are the directly comparable ones).

Usage:
    python rental/compare_pair.py --default FILE --adaptive FILE [--planner-json FILE] [--json OUT]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

MODEL_TOKENS = (("qwen2.5-14b", "14"), ("qwen2.5-32b", "32"), ("qwen2.5-7b", "7"))
DISPLAY = {"7": "Qwen2.5 7B", "14": "Qwen2.5 14B", "32": "Qwen2.5 32B"}


def model_key(filename):
    low = Path(filename).name.lower()
    for token, key in MODEL_TOKENS:
        if token in low:
            return key
    return None


def read_decode_rows(path):
    """Return ({(model_key, depth): mean_avg_ts}, {(model_key, depth): tensor_split})."""
    values, splits = {}, {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                n_gen = int(float(row.get("n_gen", 0)))
                n_prompt = int(float(row.get("n_prompt", 0)))
                depth = int(float(row.get("n_depth", 0)))
                avg_ts = float(row["avg_ts"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{Path(path).name}: not a readable llama-bench CSV row ({exc})") from exc
            if n_gen <= 0 or n_prompt != 0 or not (avg_ts > 0):
                continue   # decode rows only (tg tests)
            key = model_key(row.get("model_filename", ""))
            if key is None:
                continue
            values.setdefault((key, depth), []).append(avg_ts)
            ts = (row.get("tensor_split") or "").strip()
            if ts:
                splits[(key, depth)] = ts
    means = {k: sum(v) / len(v) for k, v in values.items()}
    return means, splits


def planner_gains(planner_path):
    """{model_key: predicted adaptive gain % over proportional} from planner_split.js JSON."""
    data = json.loads(Path(planner_path).read_text(encoding="utf-8"))
    out = {}
    for key, model in (data.get("models") or {}).items():
        a = model.get("adaptive") or {}
        p = model.get("proportional") or {}
        if a.get("fit") and p.get("fit") and p.get("rate"):
            out[str(key)] = (a["rate"] / p["rate"] - 1) * 100
    return out


def compare(default_path, adaptive_path, planner_path=None):
    default, _ = read_decode_rows(default_path)
    adaptive, splits = read_decode_rows(adaptive_path)
    predicted = planner_gains(planner_path) if planner_path else {}
    rows = []
    for key in sorted(set(k for k, _ in default) | set(k for k, _ in adaptive), key=lambda x: int(x)):
        depths = sorted({d for k, d in default if k == key} | {d for k, d in adaptive if k == key})
        for depth in depths:
            d = default.get((key, depth))
            a = adaptive.get((key, depth))
            gain = (a / d - 1) * 100 if d and a else None
            rows.append({
                "model_key": key, "model": DISPLAY.get(key, key), "depth": depth,
                "default_tps": round(d, 2) if d is not None else None,
                "adaptive_tps": round(a, 2) if a is not None else None,
                "adaptive_gain_pct": round(gain, 1) if gain is not None else None,
                "planner_gain_pct": round(predicted[key], 1) if (predicted and depth == 4096 and key in predicted) else None,
                "adaptive_tensor_split": splits.get((key, depth), ""),
            })
    return rows


def markdown(rows):
    lines = ["| Model | Depth | Default tok/s | Adaptive tok/s | Adaptive gain | Planner gain (4k sim) | Adaptive -ts |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        def fmt(x, suffix=""):
            return "—" if x is None else f"{x:+.1f}%{suffix}" if suffix == "%" else f"{x:.2f}"
        def pct(x):
            return "—" if x is None else f"{x:+.1f}%"
        lines.append(f"| {r['model']} | {r['depth']} | {fmt(r['default_tps'])} | {fmt(r['adaptive_tps'])} | "
                     f"{pct(r['adaptive_gain_pct'])} | {pct(r['planner_gain_pct'])} | "
                     f"{r['adaptive_tensor_split'] or '—'} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare Session B default vs adaptive llama-bench CSVs")
    ap.add_argument("--default", required=True, help="raw llama-bench CSV from the default -sm layer run")
    ap.add_argument("--adaptive", required=True, help="raw llama-bench CSV from the adaptive -ts run")
    ap.add_argument("--planner-json", help="planner_split.js JSON for the same pair (optional)")
    ap.add_argument("--json", help="also write the comparison rows as JSON")
    args = ap.parse_args(argv)
    rows = compare(args.default, args.adaptive, args.planner_json)
    print(markdown(rows))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    main()
