"""Compare virtual GPU mixes on the same workload."""
import argparse
import csv
import json
from html import escape
from pathlib import Path
from memory import MemoryLab
from fabric import number

ROOT = Path(__file__).parent


def configure(base, catalog, models):
    profiles = {d["id"]: d for d in base["devices"]}
    profiles.update(catalog["extra_profiles"])
    devices = []
    for model in models:
        if model not in profiles:
            raise ValueError(f"Unknown GPU {model}. Available: {', '.join(profiles)}")
        suffix = 1 + sum(d["model"] == model for d in devices)
        key = model if suffix == 1 else f"{model}#{suffix}"
        devices.append(dict(profiles[model], id=key, model=model))
    ids = {d["id"] for d in devices}
    links = [l for l in base.get("overrides", []) if {l["src"], l["dst"]} <= ids]
    host = catalog["host_link"].copy()
    if "budget_gbps" in catalog and devices:
        host["gbps"] = min(number(host, "gbps"), number(catalog, "budget_gbps")/len(devices))
    return dict(base, devices=devices, overrides=links, host_link=host)


def compare(name, cfg, limit):
    lab = MemoryLab(cfg)
    warm, demand, pred, moved, count = lab.benchmark(limit)
    details = []
    for s in pred.stages:
        layout = lab.layouts[s]
        details.append(f"{s.device} x{s.count} ({s.allocated/1000:.3f} GB, "
                       f"{layout.pinned} retained, {layout.slots} rolling slots)")
    return dict(system=name, installed=" + ".join(lab.devices), gbps_each=cfg["host_link"]["gbps"],
                warm_ms=round(warm.elapsed, 3) if warm else None,
                demand_ms=round(demand.elapsed, 3), prefetch_ms=round(pred.elapsed, 3),
                saved_pct=round(100*(1-pred.elapsed/demand.elapsed), 2),
                host_gb=round(moved/1000, 3), plans=count, placement=" > ".join(details))


def html(rows, base, catalog):
    def winner(metric):
        feasible = [r for r in rows if r[metric] is not None]
        if not feasible:
            return "No fit"
        r = min(feasible, key=lambda r: r[metric])
        return f"{escape(r['system'])} &middot; {r[metric]:,.2f} ms"

    body = ""
    for r in sorted(rows, key=lambda x: x["prefetch_ms"]):
        warm = "Doesn't fit" if r["warm_ms"] is None else f"{r['warm_ms']:,.2f}"
        body += f"""<tr><td><b>{escape(r['system'])}</b><br>{escape(r['installed'])}</td>
        <td>{warm}</td><td>{r['demand_ms']:,.2f}</td><td>{r['prefetch_ms']:,.2f}</td>
        <td><strong>{r['saved_pct']:.1f}%</strong></td><td>{r['host_gb']:.2f}</td></tr>
        <tr><td colspan=6><details><summary>{r['gbps_each']:.2f} GB/s per card &middot; {r['plans']:,} placements</summary>
        {escape(r['placement'])}</details></td></tr>"""
    return f"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>GPU system comparison</title>
<style>body{{background:#0c1422;color:#c6d7ed;font:16px/1.5 Segoe UI,sans-serif;margin:5vh auto;
max-width:1100px;padding:0 18px}}strong,summary{{color:#58dcca}}h1,b{{color:white}}
section{{background:#142237;padding:18px;border-radius:12px;overflow:auto}}table{{width:100%;
border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{text-align:right;padding:10px;white-space:nowrap}}
td:first-child,th:first-child{{text-align:left}}tr:nth-child(even) td{{border-bottom:1px solid #38506a;
font-size:14px;padding-top:0;white-space:normal}}summary{{cursor:pointer}}pre{{overflow:auto}}</style>
<body><strong>VIRTUAL GPU LAB / SYNTHETIC EXPERIMENT</strong><h1>GPU mix and weight prefetching</h1>
<p>Fastest warm run &nbsp; <b>{winner('warm_ms')}</b><br>
Fastest prefetched start &nbsp; <b>{winner('prefetch_ms')}</b></p>
<section><table><tr><th>Installed GPUs</th><th>Warm ms</th><th>Demand ms</th>
<th>Prefetch ms</th><th>Cold time saved</th><th>Host GB</th></tr>{body}</table></section>
<p>Warm runs use the original scheduler with weights already loaded. Both cold runs use the same
placement and begin with empty weight storage. Savings are relative to on-demand loading.
If weights cannot stay resident, the simulator searches streaming placements instead.</p>
<p>Host bandwidth budget: {catalog.get('budget_gbps','uncapped')} GB/s, divided equally across installed cards
up to the per-card limit. Idle shares stay idle. Dynamic contention, compatibility, power and price
are outside this comparison. Times are uncalibrated.</p>
<details><summary>Simulation inputs</summary><pre>{escape(json.dumps([base,catalog], indent=2))}</pre></details></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", help="Ordered profile IDs, repeats allowed")
    parser.add_argument("--config", type=Path, default=ROOT/"experiment.json")
    parser.add_argument("--catalog", type=Path, default=ROOT/"systems.json")
    parser.add_argument("--limit", type=int, default=100000)
    parser.add_argument("--out", default="comparison")
    parser.add_argument("--budget", type=float, help="Total host GB/s split evenly across installed GPUs")
    args = parser.parse_args()
    try:
        base = json.loads(args.config.read_text(encoding="utf-8-sig"))
        catalog = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
        if args.budget is not None:
            catalog["budget_gbps"] = args.budget
        if args.gpus:
            catalog["systems"] = {"Custom": args.gpus}
        rows = []
        for name, models in catalog["systems"].items():
            row = compare(name, configure(base, catalog, models), args.limit)
            rows.append(row)
            print(name, row["warm_ms"], row["demand_ms"], row["prefetch_ms"], row["saved_pct"], flush=True)
        if not rows:
            raise ValueError("No systems configured")
        with open(args.out+".csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        Path(args.out+".html").write_text(html(rows, base, catalog), encoding="utf-8")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
