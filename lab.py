"""Run the virtual GPU lab and write a standalone experiment report."""
import argparse
import json
from html import escape
from pathlib import Path
from fabric import Lab


def report(cfg, lab, best, equal, count, single):
    def comparison(label, run):
        if run is None:
            return f"<tr><td>{label}</td><td colspan=4>Exceeds device memory</td></tr>"
        return (f"<tr><td>{label}</td><td>{escape(run.placement)}</td>"
                f"<td>{run.first_ms:.2f}</td><td>{run.transfer_ms:.2f}</td>"
                f"<td>{run.elapsed:.2f}</td></tr>")

    gain = f"{1-best.elapsed/equal.elapsed:.1%} less time than equal split" if equal else "Equal split exceeds VRAM"
    rows = lanes = ""
    for i, s in enumerate(best.stages):
        d = lab.devices[s.device]
        capacity = d["vram_gb"]
        busy = lab.batches*s.duration/best.elapsed
        key = escape(s.device)
        rows += f"""<tr><td>{escape(str(d.get('name', s.device)))}</td><td>{s.first+1} &ndash; {s.end}</td>
        <td>{s.allocated/1000:.3f} / {capacity} GB <meter value="{s.allocated/1000}" max="{capacity}"></meter></td>
        <td>{s.duration:.2f}</td><td>{busy:.1%}</td></tr>"""
    for lane in range(2*len(best.stages)-1):
        label = "Transfer" if lane%2 else escape(best.stages[lane//2].device)
        lanes += f'<div class="lane"><span>{label}</span><div class="track">'
        for row, batch, start, end in best.events:
            if row != lane:
                continue
            color = "#ffb057" if lane%2 else ("#58dcca" if batch%2==0 else "#76a7ff")
            lanes += (f'<i title="Batch {batch+1} | {start:.3f} to {end:.3f} ms" '
                      f'style="background:{color};left:{100*start/best.elapsed}%;'
                      f'width:{100*(end-start)/best.elapsed}%"></i>')
        lanes += "</div></div>"
    return f"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Virtual GPU Lab</title>
<style>
*{{box-sizing:border-box}}body{{background:#0c1422;color:#ecf3fc;font:16px/1.6 Segoe UI,sans-serif;
margin:5vh auto;max-width:1080px;padding:0 20px}}section{{background:#142237;border:1px solid #2d415b;
border-radius:14px;padding:22px;margin:18px 0;overflow:auto}}h1,h2{{margin:0 0 10px;line-height:1.2}}
h1{{font-size:clamp(32px,6vw,60px)}}h2{{font-size:21px}}b,summary{{color:#58dcca}}summary{{cursor:pointer}}
p,th,span{{color:#afc2da}}table{{width:100%;text-align:left;white-space:nowrap;border-collapse:collapse}}
td,th{{padding:10px;border-bottom:1px solid #2d415b;font-variant-numeric:tabular-nums}}
.lane{{display:grid;grid-template-columns:110px 1fr;align-items:center;margin:7px 0}}
.track{{position:relative;background:#0c1422;height:28px}}i{{position:absolute;height:100%;border-radius:3px}}
.lane:nth-child(odd) .track{{height:14px}}pre{{overflow:auto}}meter{{width:80px}}
</style><body><b>VIRTUAL GPU LAB &nbsp; / &nbsp; SIMULATION</b>
<h1>{best.elapsed:.2f} ms</h1><b>{gain}</b>
<p>{count:,} feasible placements &middot; {len(lab.layers)} layers &middot; {lab.batches} independent microbatches
&middot; {lab.buffers} activation slots per GPU</p>
<section><h2>Pipeline timeline</h2><p>0 to {best.elapsed:.2f} ms. Blue and teal alternate by batch.
Orange shows transfers. Hover for timing.</p>{lanes}</section>
<section><h2>Selected placement</h2><table><tr><th>Device</th><th>Layers</th><th>Allocated VRAM</th>
<th>Compute ms / batch</th><th>Busy</th></tr>{rows}</table></section>
<section><h2>Strategy comparison</h2><table><tr><th>Strategy</th><th>Device order and layer counts</th>
<th>First ms</th><th>Link ms</th><th>Total ms</th></tr>
{comparison("Fastest",best)}{comparison("Equal",equal)}{comparison("One slot, same split",single)}</table>
<p>Link time sums all transfers and may overlap computation. Busy measures scheduled compute time.
One slot disables overlapping transfers with computation on the same device.</p></section>
<p>Synthetic inputs. Independent links, resident weights and idealized compute and memory rates.
These estimates are uncalibrated.</p>
<details><summary>Experiment inputs</summary><pre>{escape(json.dumps(cfg,indent=2))}</pre></details></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=Path(__file__).with_name("experiment.json"))
    parser.add_argument("--output", type=Path, default=Path("report.html"))
    parser.add_argument("--limit", type=int, default=100000)
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".html" or args.output.resolve() == args.config.resolve():
            raise ValueError("Choose a separate .html output file")
        cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
        lab = Lab(cfg)
        best, count = lab.search(args.limit)
        if not best:
            raise ValueError("No placement fits. Reduce resident memory, buffers or layer sizes.")
        equal = lab.equal()
        one = Lab({**cfg, "workload": {**cfg["workload"], "buffers": 1}})
        single = one.simulate(tuple(one.stages[s.device,s.first,s.end] for s in best.stages))
        args.output.write_text(report(cfg, lab, best, equal, count, single), encoding="utf-8")
        print(f"Simulated {count} feasible placements")
        for label, run in [("Fastest", best), ("Equal", equal), ("One slot", single)]:
            print(label, f"{run.elapsed:.2f} ms  {run.placement}" if run else "out of memory")
        print(args.output.resolve())
    except (ValueError, KeyError, TypeError, OSError, OverflowError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
