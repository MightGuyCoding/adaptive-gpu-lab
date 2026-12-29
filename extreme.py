"""GPU Lab Extreme: compare local llama.cpp backends and verify sustained gains."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError

from bench_driver import flags, measure
from extreme_search import race
from extreme_workload import _OPENER, evaluate
from optimize import label
from search_space import parse_devices

SUFFIX = ".exe" if os.name == "nt" else ""


def environment(name):
    env = os.environ.copy()
    if "openvino" in name.lower():
        env["GGML_OPENVINO_DEVICE"] = "GPU"
    return env


def candidates(root, threads, timeout):
    """Compare one adapter per backend. Never count the same iGPU twice as a pair."""
    configs = []
    backends = [
        root / "llama",
        *sorted(root.glob("llama-sycl*")),
        *sorted(root.glob("llama-openvino*")),
    ]
    for path in backends:
        exe = path / ("llama-bench" + SUFFIX)
        if not exe.is_file():
            continue
        try:
            proc = subprocess.run(
                [str(exe), "--list-devices"],
                env=environment(path.name),
                check=True,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError):
            if path == root / "llama":
                raise RuntimeError("baseline discovery failed")
            continue
        devices = parse_devices(proc.stdout + "\n" + proc.stderr)
        if "openvino" in path.name:
            devices = [d for d in devices if "DEVICE=GPU" in d["name"]]
        if not devices:
            if path == root / "llama":
                raise RuntimeError("baseline requires an available GPU")
            continue
        base = dict(
            backend=path.name,
            devices=[devices[0]["id"]],
            layers=99,
            mode="none",
            split=[],
            threads=threads,
            flash=1,
        )
        configs.append(base)
        if "openvino" not in path.name:
            configs.append(dict(base, flash=0))
        if path.name == "llama":
            for t in sorted(
                {1, max(1, threads // 2), min(os.cpu_count() or threads, threads * 2)}
                - {threads}
            ):
                configs.append(dict(base, threads=t))
            configs.append(dict(base, devices=[], layers=0, flash=0))
    if not configs or configs[0]["backend"] != "llama":
        raise RuntimeError("Put the baseline llama-bench in BIN_DIR/llama.")
    return configs


def serve(root, model, cfg, tokens, timeout):
    """Launch a temporary local two-slot server and always reap the child."""
    exe = root / cfg["backend"] / ("llama-server" + SUFFIX)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        str(exe),
        "-m",
        str(model),
        *flags(cfg, server=True),
        "--parallel",
        "2",
        "-c",
        str(2 * max(512, tokens + 128)),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        env=environment(cfg["backend"]),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + timeout
        while proc.poll() is None:
            try:
                with _OPENER.open(
                    f"http://127.0.0.1:{port}/health", timeout=2
                ) as reply:
                    ready = reply.status == 200 and proc.poll() is None
            except (URLError, OSError):
                ready = False
            if ready:
                return evaluate(port, tokens)
            if time.monotonic() >= deadline:
                raise RuntimeError("server start timeout")
            time.sleep(0.4)
        raise RuntimeError("server exited")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument(
        "--bin-dir", type=Path, default=Path(__file__).resolve().parent / ".local_bench"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--depth", type=int, default=0)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--check-server", action="store_true")
    args = p.parse_args()
    if min(args.threads, args.tokens, args.timeout) < 1 or args.depth < 0:
        p.error("invalid workload")
    root, model = args.bin_dir.resolve(), args.model.resolve()
    if not model.is_file() or model.suffix.lower() != ".gguf":
        p.error("supply a local GGUF")
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("choose a new output file")
    with model.open("rb") as f:
        if f.read(4) != b"GGUF":
            p.error("invalid GGUF header")
        f.seek(0)
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    configs = candidates(root, args.threads, args.timeout)
    report = dict(
        model_sha256=digest,
        tokens=args.tokens,
        depth=args.depth,
        configs=configs,
        min_gain=0.03,
        completed=[],
        build=None,
    )
    args.output.touch(exist_ok=False)

    def save():
        with args.output.open("w", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)

    def trial(c, stage):
        exe = root / c["backend"] / ("llama-bench" + SUFFIX)
        i = configs.index(c)
        print(stage, i, c["backend"], label(c), flush=True)
        try:
            r = measure(
                str(exe),
                str(model),
                c,
                args.tokens,
                3 if stage == "screen" else 5,
                args.depth,
                args.timeout,
                env=environment(c["backend"]),
            )
            if i == 0 and report["build"] is None:
                report["build"] = r["build"]
            if report["build"] != r["build"]:
                raise ValueError("different build")
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
            report["completed"].append(
                dict(index=i, stage=stage, error=type(exc).__name__)
            )
            save()
            raise
        report["completed"].append(dict(index=i, stage=stage, **r))
        print(round(r["median"], 2), "tok/s", flush=True)
        save()
        return r

    report.update(race(configs, trial))
    del report["completed"]
    save()
    if report["winner"] is None:
        print("No valid baseline. No recommendation.")
        return 1
    best = configs[report["winner"]]
    print("Selected:", best["backend"], label(best))
    if args.check_server:
        report["workloads"] = {}
        for i in dict.fromkeys([0, report["winner"]]):
            report["workloads"][str(i)] = serve(
                root, model, configs[i], args.tokens, args.timeout
            )
            save()
            print("Server", i, report["workloads"][str(i)])
        baseline = report["workloads"]["0"]
        challenger = report["workloads"][str(report["winner"])]
        lost = any(
            x and not y for x, y in zip(baseline["checks"], challenger["checks"])
        )
        report["server_choice"] = (
            0
            if lost or challenger["median_single"] < baseline["median_single"]
            else report["winner"]
        )
        save()
        print("Single-request choice after probes:", report["server_choice"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
