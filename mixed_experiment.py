"""Same-rig correction experiment. Does not touch production training or holdouts."""
import csv
import html
import json
import statistics
import subprocess

from calibrate import ROOT, BENCH, GIB_TO_GB, kv_mb_per_token, load_architectures, read_rows

RIGS = {"CUDA-3090-3060-3060": ["3090","3060","3060"],
        "Vulkan-1080Ti-Vega": ["GTX1080Ti","VegaProxy"]}


def learn(rows):
    return {rig: statistics.median(float(x["tg128"])/x["rate"] for x in rows
                                   if x["role"] == "fit" and x["rig"] == rig)
            for rig in sorted({r["rig"] for r in rows if r["role"] == "fit"})}


def run():
    archs = load_architectures()
    rows = read_rows(BENCH / "mixed_exploratory.csv")
    payload = []
    for r in rows:
        if r["model"] == "Qwen2.5 32B":
            arch = dict(layers=64,hidden=5120,kv=8,params=32.76)
        else:
            a = archs[r["model"]]
            arch = dict(layers=a["layers"],hidden=a["hidden"],params=a["params_b"],
                        kvMb=kv_mb_per_token(a,64))
        arch["gb"] = [float(r["gib"])*GIB_TO_GB]
        ratio = "capacity" if r["shares"]=="default" else list(map(float,r["shares"].split("/")))
        payload.append(dict(model=r["model"],cards=RIGS[r["rig"]],arch=arch,ratio=ratio))
    predictions = subprocess.run(["node","mixed_predict.js"],input=json.dumps(payload),text=True,
                                 capture_output=True,check=True,cwd=ROOT)
    for r,p in zip(rows,json.loads(predictions.stdout),strict=True):
        r.update(p)
    factors = learn(rows)
    for r in rows:
        observed = float(r["tg128"])
        r["multiplier"] = factors[r["rig"]]
        r["corrected"] = r["rate"] * r["multiplier"]
        r["before_pct"] = abs(r["rate"]/observed-1)*100
        r["after_pct"] = abs(r["corrected"]/observed-1)*100
    return rows


def main():
    rows=run()
    with (ROOT/"mixed_results.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    body=[]
    for r in rows:
        cells=[r["rig"],r["role"],r["model"],r["quant"],r["shares"],r["layers"],r["tg128"],
               f"{r['rate']:.2f}",f"{r['corrected']:.2f}",
               f"{r['before_pct']:.1f}%" if r["role"]=="test" else "—",
               f"{r['after_pct']:.1f}%" if r["role"]=="test" else "—"]
        print(*cells)
        body.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in cells)+'</tr>')
    page="""<!doctype html><html lang=en><meta charset=utf-8><title>Mixed GPU experiments</title>
<style>body{font:16px/1.6 system-ui;color:#173142;margin:4% auto;max-width:1180px;padding:12px}
table{border-collapse:collapse;font-size:14px;white-space:nowrap}th,td{padding:10px;border-bottom:1px solid #ddd}
th{background:#0c6358;color:white}div{overflow:auto}a{color:#106e5b}p{max-width:90ch}</style>
<a href="calibration.html">Back to calibration</a><h1>Mixed GPU experiments</h1>
<p>Each rig has one reference run. Its measured rate divided by the planner estimate scales the other
predictions for that rig. Only test rows count as checks. The reference and test runs share a host.
These experimental multipliers do not change purchase rankings.</p>
<div><table><tr><th>Rig</th><th>Role</th><th>Model</th><th>Quant</th><th>Ratio</th><th>Est. layers</th>
<th>Actual t/s</th><th>Planner</th><th>Adjusted</th><th>Error before</th><th>After</th></tr>"""+''.join(body)+"""</table></div>
<p><a href="https://www.reddit.com/r/LocalLLaMA/comments/1kdd2zj/">CUDA report</a> ·
RTX 3090 + two RTX 3060s. The older qwen2 32B log is modeled as Qwen2.5 32B. The default
split uses available capacity as a proxy. The 24/5/5 request is rounded to whole layers.</p>
<p><a href="https://www.reddit.com/r/LocalLLaMA/comments/1wgpnah/">Vulkan report</a> ·
Power-limited GTX 1080 Ti plus an AMD GPU labeled both MI50 and Radeon VII.
The 16 GiB Vega proxy has uncertain identity. Use these comparisons only for sensitivity analysis.
All runs assume a 64-token average depth during tg128. Actual layer counts were not published.</p>
<p>Next validation requires independent machines with known hardware, exact split logs,
and matching single-GPU measurements. <a href="mixed_results.csv">Download results</a></p></html>"""
    (ROOT/"mixed_experiment.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    main()
