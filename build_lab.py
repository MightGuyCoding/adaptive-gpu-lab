"""Bundle the local simulator, inputs and UI as a single offline file."""
import csv
import json
import re
from pathlib import Path

root = Path(__file__).parent

def read(name):
    return (root / name).read_text(encoding="utf-8-sig")

def build_migration_lab(profiles, core):
    """Bundle the offline CommonJS replay modules with a closed module list."""
    modules = []
    for name in ("learning", "telemetry", "hybrid", "cost_aware",
                 "fine_migration", "async_migration", "replay_fine"):
        source = read(name + ".js")
        modules.append(f"'./{name}.js': function(module,require,__dirname){{\n{source}\n}}")
    data = {"./" + name + ".json": json.loads(read(name + ".json"))
            for name in ("learned_weights", "cost_weights", "telemetry_weights", "hybrid_gate")}
    results = json.loads(read("fine_results.json"))
    saved = {"overall": results["aggregates"]["overall"],
             "byRig": results["aggregates"]["byRig"],
             "ablation": results["ablationEffects"]["overall"]}
    payload = json.dumps(dict(profiles=profiles, data=data, saved=saved),
                         separators=(",", ":")).replace("<", "\\u003c")
    page = read("migration.html").replace("/*REPLAY_CORE*/", core + "\n" + read("live_engine.js"))
    page = page.replace("/*REPLAY_MODULES*/", ",\n".join(modules)).replace("/*REPLAY_DATA*/", payload)
    page = page.replace("/*REPLAY_UI*/", read("migration-ui.js"))
    (root / "Migration Lab.html").write_text(page, encoding="utf-8")

def build():
    base = json.loads(read("experiment.json"))
    catalog = json.loads(read("systems.json"))
    profiles = {}
    for d in csv.DictReader(read("profiles.csv").splitlines()):
        for key in ("vram_gb", "memory_gbps", "tflops", "usd"):
            raw = d[key].strip()
            d[key] = int(raw) if re.fullmatch(r"-?\d+", raw) else float(raw)
        assert d["id"] not in profiles
        profiles[d["id"]] = d
    calibration = json.loads(read("calibration.json"))
    for device, fit in calibration["params"]["devices"].items():
        assert device in profiles, f"calibration.json mentions unknown profile {device}"
        profiles[device]["cal_r"] = fit["r"]
        profiles[device]["cal_overhead_ms"] = fit["overhead_ms"]
    for device, sibling in calibration["params"].get("aliases", {}).items():
        assert device in profiles and sibling in profiles
        profiles[device]["cal_r"] = profiles[sibling]["cal_r"]
        profiles[device]["cal_overhead_ms"] = profiles[sibling]["cal_overhead_ms"]
    prefill = calibration["params"].get("prefill", {})
    for device, fit in prefill.get("devices", {}).items():
        assert device in profiles, f"prefill calibration mentions unknown profile {device}"
        profiles[device]["cal_tflops"] = fit["tflops_eff"]
        if fit.get("size_beta"):
            profiles[device]["cal_tflops_beta"] = fit["size_beta"]
    for device, sibling in calibration["params"].get("aliases", {}).items():
        if "cal_tflops" in profiles[sibling]:
            profiles[device]["cal_tflops"] = profiles[sibling]["cal_tflops"]
        if "cal_tflops_beta" in profiles[sibling]:
            profiles[device]["cal_tflops_beta"] = profiles[sibling]["cal_tflops_beta"]
    length_alpha = prefill.get("length_alpha", 0.0)
    for device in profiles:
        profiles[device]["cal_length_alpha"] = length_alpha
    confidence = calibration["params"]["confidence"]
    assert set(confidence) == set(profiles), "calibration.json must classify every profile"
    for device, info in confidence.items():
        profiles[device]["cal_class"] = info["class"]
        profiles[device]["cal_rows"] = info["train_rows"]
    data = dict(base=base, profiles=profiles, host=catalog["host_link"],
                calibration={"version": calibration["version"],
                             "reserve_gb": calibration["params"].get("reserve_gb", 1.0)})
    html = read("visual.html").replace("/*ENGINE*/", read("engine.js"))
    html = html.replace("/*DATA*/", json.dumps(data).replace("<", "\\u003c"))
    html = html.replace("<!--PLANNER-->", read("planner.html"))
    planner = read("planner.js").replace("reserve:1.25,batch:", f"reserve:{calibration['params']['reserve_gb']},batch:")
    html = html.replace("/*PLAN*/", planner).replace("/*PLANUI*/", read("planner-ui.js"))
    (root / "GPU Lab.html").write_text(html, encoding="utf-8")
    jobs = json.loads(read("layer_trials.json"))
    inputs = json.dumps(dict(profiles=profiles, jobs=jobs)).replace("<", "\u003c")
    score = read("layer_comparison.json") if (root/"layer_comparison.json").exists() else "null"
    core = "\n".join([read("engine.js"), planner, read("layer_search.js")])
    page = read("layers.html").replace("/*CORE*/", core).replace("/*INPUT*/", inputs)
    (root/"Layer Search.html").write_text(page.replace("/*SCORE*/",score),encoding="utf-8")
    saved = root / "live_results.json"
    groups = json.loads(read(saved.name))["groups"] if saved.exists() else {}
    payload = json.dumps(dict(profiles=profiles, groups=groups)).replace("<", "\u003c")
    live = read("live.html").replace("/*LIVE_CORE*/", core + "\n" + read("live_engine.js"))
    (root/"Live Execution.html").write_text(live.replace("/*LIVE_DATA*/",payload),encoding="utf-8")
    build_migration_lab(profiles, core)

if __name__ == "__main__":
    build()
