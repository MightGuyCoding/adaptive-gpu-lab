"""Optional local comparison of lower precision GGUF derivatives. Leaves original untouched."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from bench_driver import measure
from extreme import SUFFIX
from extreme_search import race


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def perplexity(exe, model, text, threads):
    proc = subprocess.run(
        [
            str(exe),
            "-m",
            str(model),
            "-f",
            str(text),
            "-c",
            "128",
            "--chunks",
            "6",
            "-ngl",
            "0",
            "-dev",
            "none",
            "-t",
            str(threads),
        ],
        capture_output=True,
        timeout=140,
        text=True,
        errors="replace",
    )
    matches = re.findall(
        r"(?:Final estimate: PPL = |\[6\])([0-9]+\.[0-9]+)",
        proc.stdout + "\n" + proc.stderr,
    )
    if proc.returncode or not matches:
        return None
    return float(matches[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--bin-dir", type=Path, default=Path(__file__).resolve().parent / ".local_bench"
    )
    a = p.parse_args()
    profile = json.loads(a.profile.read_text("utf8"))
    if profile.get("winner") is None or profile["model_sha256"] != digest(a.model):
        p.error("Need a successful Extreme profile for exactly this model.")
    cfg = profile["configs"][profile.get("server_choice", profile["winner"])]
    if cfg["backend"] != "llama":
        p.error("This precision experiment requires the default llama backend.")
    binary = a.bin_dir / "llama"
    exe = binary / ("llama-bench" + SUFFIX)
    ppl = binary / ("llama-perplexity" + SUFFIX)
    quant = binary / ("llama-quantize" + SUFFIX)
    report = dict(
        text_sha256=digest(a.text),
        config=cfg,
        formats=[],
        tokens=64,
        depth=0,
        progress=[],
    )

    def save():
        a.output.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
        )

    with a.output.open("x") as out:
        out.write("{}")
    with tempfile.TemporaryDirectory(prefix="lab-precision-") as tmp:
        files = [a.model]
        for fmt in ["Q5_K_M", "Q4_K_M", "Q4_0"]:
            file = Path(tmp) / (fmt + ".gguf")
            print("Creating temporary", fmt, flush=True)
            subprocess.run(
                [str(quant), "--allow-requantize", str(a.model), str(file), fmt, "4"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=150,
                check=True,
            )
            files.append(file)
        for name, file in zip(["source", "Q5_K_M", "Q4_K_M", "Q4_0"], files):
            val = perplexity(ppl, file, a.text, cfg["threads"])
            report["formats"].append(
                dict(name=name, bytes=file.stat().st_size, ppl=val, sha256=digest(file))
            )
            print(name, file.stat().st_size, "PPL", val, flush=True)
            save()

        def trial(i, stage):
            print(stage, i, flush=True)
            result = measure(
                str(exe), str(files[i]), cfg, 64, 3 if stage == "screen" else 5, 0, 120
            )
            if result["build"] != profile["build"]:
                raise ValueError("build changed")
            report["progress"].append(dict(index=i, stage=stage, **result))
            save()
            print(result["median"], flush=True)
            return result

        report.update(race(list(range(len(files))), trial, finalists=3))
        del report["progress"]
        base = report["formats"][0]["ppl"]
        eligible = []
        for score in report["scores"]:
            i = score["index"]
            v = report["formats"][i]["ppl"]
            if i and base and v and v <= 1.05 * base and min(score["ratios"]) > 1.03:
                eligible.append((min(score["ratios"]), i))
        report["speed_winner"] = report.pop("winner")
        report["screened_choice"] = (
            max(eligible)[1] if eligible else 0 if report["scores"] else None
        )
        save()
        print("screened choice", report["screened_choice"])


if __name__ == "__main__":
    main()
