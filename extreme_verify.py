"""Rebuild the screened GGUF, verify its hash, and check actual loopback throughput."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from extreme import SUFFIX, serve
from extreme_precision import digest


def rebuild(root, model, profile, trial, destination):
    if (
        profile["model_sha256"] != digest(model)
        or profile["model_sha256"] != trial["formats"][0]["sha256"]
        or profile["winner"] is None
        or profile["configs"][profile.get("server_choice", profile["winner"])]
        != trial["config"]
    ):
        raise ValueError("Profile, trial and original model must match.")
    index = trial["screened_choice"]
    if not index:
        raise ValueError("No smaller copy met the screening criteria.")
    fmt = trial["formats"][index]
    if (
        fmt["name"] not in {"Q5_K_M", "Q4_K_M", "Q4_0"}
        or trial["config"]["backend"] != "llama"
    ):
        raise ValueError("Unknown configuration.")
    if destination.exists() or destination.suffix.lower() != ".gguf":
        raise ValueError("Choose a new .gguf output name.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "model.gguf"
        subprocess.run(
            [
                str(root / "llama" / ("llama-quantize" + SUFFIX)),
                "--allow-requantize",
                str(model),
                str(path),
                fmt["name"],
                "4",
            ],
            check=True,
            timeout=150,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if digest(path) != fmt["sha256"]:
            raise ValueError("Recreated model did not match the tested bytes.")
        with path.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return fmt["name"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--save-model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--bin-dir", type=Path, default=Path(__file__).resolve().parent / ".local_bench"
    )
    a = p.parse_args()
    profile = json.loads(a.profile.read_text(encoding="utf8"))
    trial = json.loads(a.trial.read_text(encoding="utf8"))
    if a.output.exists() or a.output.resolve() == a.save_model.resolve():
        p.error("choose a separate, new output file")
    fmt = rebuild(a.bin_dir, a.model, profile, trial, a.save_model)
    data = {}
    for name, path in [("source", a.model), (fmt, a.save_model)]:
        data[name] = serve(a.bin_dir, path, trial["config"], 64, 120)
        print(name, data[name], flush=True)
        a.output.write_text(json.dumps(data, indent=2), encoding="utf8")
    a0, b = data["source"], data[fmt]
    data["single_ratio"] = b["median_single"] / a0["median_single"]
    data["pair_ratio"] = b["median_pair"] / a0["median_pair"]
    data["lost_checks"] = [
        i for i, (x, y) in enumerate(zip(a0["checks"], b["checks"])) if x and not y
    ]
    a.output.write_text(json.dumps(data, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
