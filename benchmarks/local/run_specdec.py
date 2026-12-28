#!/usr/bin/env python3
"""Speculative decoding benchmark for Qwen2.5 7B Q4_K_M + Qwen2.5 0.5B Q8_0 on Arc 130V.

Starts llama-server per config on 127.0.0.1:8099, sends /v1/chat/completions requests,
records llama.cpp `timings`, and writes one CSV row per request plus a JSON summary.
Stdlib only.

Usage:
  python benchmarks/local/run_specdec.py            # full run
  python benchmarks/local/run_specdec.py --quick    # smoke test (1 prompt, 1 rep, plain + gpu_n8)
  python benchmarks/local/run_specdec.py --only gpu_n8
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH_DIR = os.path.join(ROOT, "benchmarks", "local", "specdec")  # not benchmarks/local: calibrate.py reads every JSON there as a llama-bench manifest
LOCAL_BENCH = os.path.join(ROOT, ".local_bench")
LOG_DIR = os.path.join(LOCAL_BENCH, "specdec_logs")
TARGET = os.path.join(LOCAL_BENCH, "models", "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
DRAFT = os.path.join(LOCAL_BENCH, "models", "qwen2.5-0.5b-instruct-q8_0.gguf")
SERVER = os.path.join(LOCAL_BENCH, "llama", "llama-server.exe")

HOST = "127.0.0.1"
PORT = 8099
BASE_URL = f"http://{HOST}:{PORT}"

DATE_TAG = "2026-12-20-ARC130V"
N_MIN = 0

# Prompt definitions (fixed text, realistic tasks).
PROMPTS = [
    {
        "name": "code",
        "kind": "code",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a Python function `merge_intervals(intervals)` that takes a list of "
                    "[start, end] integer intervals, merges all overlapping or touching intervals, "
                    "and returns the merged list sorted by start. Include a clear docstring and "
                    "a short usage example."
                ),
            }
        ],
    },
    {
        "name": "chat",
        "kind": "chat",
        "messages": [
            {
                "role": "user",
                "content": "What's a nice, cheap way to spend a rainy Sunday afternoon at home?",
            }
        ],
    },
    {
        "name": "summarise",
        "kind": "summarise",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Summarise the following paragraph in exactly 5 bullet points.\n\n"
                    "The growth of the bicycle as everyday transport began in the 1860s with the "
                    "velocipede, a wooden-framed machine with pedals attached directly to the front "
                    "wheel. Riders called it the boneshaker because iron tyres made every bump in "
                    "the road painfully obvious. In the 1870s the penny-farthing appeared, with a "
                    "huge front wheel to allow a higher gear and greater speed, but its height made "
                    "falls dangerous and it was practical mainly for young, athletic men. The safety "
                    "bicycle of the late 1880s changed everything: two equal-sized wheels, a chain "
                    "drive to the rear wheel and a low diamond frame made cycling stable and "
                    "accessible to women and older riders as well. John Boyd Dunlop's pneumatic "
                    "tyre, patented in 1888, reduced vibration and improved comfort and speed further. "
                    "By the 1890s cycling had become a mass pastime and a symbol of freedom; it also "
                    "spurred practical changes in clothing, such as looser skirts and trousers, and "
                    "gave women more independent mobility. Manufacturers learned mass-production "
                    "techniques making bicycles that were later applied to cars and aircraft, and "
                    "early automobile pioneers like the Wright brothers and Henry Ford started in "
                    "bicycle workshops. Road-improvement campaigns by cycling clubs also lobbied for "
                    "smoother surfaces, helping create the paved road networks that motor traffic "
                    "would later depend on."
                ),
            }
        ],
    },
    {
        "name": "json",
        "kind": "rewrite_extract",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Extract the details from the text below as a single JSON object with keys "
                    "\"name\", \"role\", \"city\", \"years_experience\", and \"skills\" (a list of "
                    "strings). Return only the JSON.\n\n"
                    "Maya Chen joined Northwind Robotics in Berlin three years ago as a senior "
                    "embedded engineer. She has eight years of experience overall and works mainly "
                    "with C++, Rust, and real-time control systems."
                ),
            }
        ],
    },
]

CONFIGS = [
    {"name": "plain", "draft": False, "n_max": None},
    {
        "name": "gpu_n4",
        "draft": True,
        "device": "Vulkan0",
        "ngl": 99,
        "n_max": 4,
    },
    {
        "name": "gpu_n8",
        "draft": True,
        "device": "Vulkan0",
        "ngl": 99,
        "n_max": 8,
    },
    {
        "name": "gpu_n16",
        "draft": True,
        "device": "Vulkan0",
        "ngl": 99,
        "n_max": 16,
    },
    {
        "name": "cpu_n8",
        "draft": True,
        "device": "none",
        "ngl": 0,
        "n_max": 8,
    },
]


def build_server_args(cfg):
    args = [
        SERVER,
        "-m", TARGET,
        "-ngl", "99",
        "-c", "4096",
        "--host", HOST,
        "--port", str(PORT),
    ]
    if cfg.get("draft"):
        args += [
            "-md", DRAFT,
            "--spec-type", "draft-simple",
            "--spec-draft-n-max", str(cfg["n_max"]),
            "--spec-draft-n-min", str(N_MIN),
            "-devd", cfg["device"],
            "-ngld", str(cfg["ngl"]),
        ]
    return args


def wait_health(proc, log_path, timeout=240):
    deadline = time.time() + timeout
    url = BASE_URL + "/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    tail = "".join(f.readlines()[-30:])
            except OSError:
                pass
            raise RuntimeError(
                f"server exited early with code {proc.returncode}\n--- log tail ---\n{tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                body = r.read().decode("utf-8", errors="replace")
                if r.status == 200 and '"ok"' in body.lower():
                    return
        except urllib.error.HTTPError:
            pass
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server did not become healthy within {timeout}s (log: {log_path})")


def stop_server(proc):
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    # make sure port is free before next config
    time.sleep(1.0)


def chat_request(prompt, max_tokens=256, temperature=0.0, seed=1):
    payload = {
        "model": "local",
        "messages": prompt["messages"],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))


_PRINTED_TIMING_KEYS = False


def extract_metrics(resp):
    global _PRINTED_TIMING_KEYS
    timings = resp.get("timings") or {}
    if not _PRINTED_TIMING_KEYS:
        print("timings keys:", sorted(timings.keys()), flush=True)
        _PRINTED_TIMING_KEYS = True
    text = ""
    try:
        text = resp["choices"][0]["message"]["content"] or ""
    except Exception:
        pass
    draft_n = timings.get("draft_n")
    draft_n_accepted = timings.get("draft_n_accepted")
    acceptance = None
    if draft_n is not None and draft_n_accepted is not None and draft_n > 0:
        acceptance = draft_n_accepted / draft_n
    return {
        "text": text,
        "timings": timings,
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "draft_n": draft_n,
        "draft_n_accepted": draft_n_accepted,
        "acceptance": acceptance,
    }


def run_config(cfg, prompts, reps, warmup=True):
    name = cfg["name"]
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{name}.log")
    args = build_server_args(cfg)
    print(f"\n=== config {name}: {' '.join(args)} ===", flush=True)
    log_file = open(log_path, "wb")
    proc = None
    rows = []
    texts = {}
    try:
        proc = subprocess.Popen(
            args,
            cwd=ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        t0 = time.time()
        wait_health(proc, log_path)
        print(f"server healthy in {time.time() - t0:.1f}s (log {log_path})", flush=True)

        if warmup:
            w = chat_request(prompts[0])
            wt = w.get("timings", {})
            print(
                f"warm-up discarded: predicted_n={wt.get('predicted_n')} "
                f"tok/s={wt.get('predicted_per_second')}",
                flush=True,
            )

        for prompt in prompts:
            rep_metrics = []
            for rep in range(reps):
                resp = chat_request(prompt)
                m = extract_metrics(resp)
                m["config"] = name
                m["prompt"] = prompt["name"]
                m["rep"] = rep
                rows.append(m)
                rep_metrics.append(m)
                print(
                    f"  {name} {prompt['name']} rep{rep}: "
                    f"tok/s={m['predicted_per_second']:.3f} "
                    f"tokens={m['predicted_n']} draft_n={m['draft_n']} "
                    f"acc={m['acceptance']}",
                    flush=True,
                )
            # require identical text across reps and within config
            unique = {m["text"] for m in rep_metrics}
            if len(unique) > 1:
                print(f"  WARNING: {name}/{prompt['name']} text differs across reps", flush=True)
            texts[prompt["name"]] = rep_metrics[0]["text"]
    finally:
        stop_server(proc)
        log_file.close()
        print(f"server stopped ({name})", flush=True)
    return rows, texts


def write_csv(path, rows):
    fields = [
        "config",
        "prompt",
        "rep",
        "predicted_n",
        "predicted_ms",
        "predicted_per_second",
        "prompt_per_second",
        "draft_n",
        "draft_n_accepted",
        "acceptance",
        "same_text_as_plain",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def build_summary(rows, plain_texts, meta):
    by_cfg_prompt = {}
    for r in rows:
        by_cfg_prompt.setdefault(r["config"], {}).setdefault(r["prompt"], []).append(r)

    plain_means = {}
    for pname, rs in by_cfg_prompt.get("plain", {}).items():
        vals = [r["predicted_per_second"] for r in rs if r["predicted_per_second"] is not None]
        if vals:
            plain_means[pname] = statistics.mean(vals)

    summary = {"meta": meta, "configs": {}}
    for cfg_name, prompts_map in by_cfg_prompt.items():
        summary["configs"][cfg_name] = {}
        for pname, rs in prompts_map.items():
            tps = [r["predicted_per_second"] for r in rs if r["predicted_per_second"] is not None]
            accs = [r["acceptance"] for r in rs if r["acceptance"] is not None]
            draft_ns = [r["draft_n"] for r in rs if r["draft_n"] is not None]
            same = None
            if plain_texts is not None and pname in plain_texts:
                same = all(r["text"] == plain_texts[pname] for r in rs)
            mean_tps = statistics.mean(tps) if tps else None
            std_tps = statistics.stdev(tps) if len(tps) > 1 else (0.0 if tps else None)
            speedup = None
            if mean_tps is not None and pname in plain_means and plain_means[pname]:
                speedup = mean_tps / plain_means[pname]
            summary["configs"][cfg_name][pname] = {
                "n_reps": len(rs),
                "mean_tok_s": mean_tps,
                "std_tok_s": std_tps,
                "mean_acceptance": statistics.mean(accs) if accs else None,
                "std_acceptance": (
                    statistics.stdev(accs) if len(accs) > 1 else (0.0 if accs else None)
                ),
                "mean_draft_n": statistics.mean(draft_ns) if draft_ns else None,
                "speedup_vs_plain": speedup,
                "same_text_as_plain": same,
            }
    # overall means per config across prompts (equal prompt weighting)
    for cfg_name, prompts_map in summary["configs"].items():
        vals = [v["mean_tok_s"] for v in prompts_map.values() if v["mean_tok_s"] is not None]
        accs = [
            v["mean_acceptance"] for v in prompts_map.values() if v["mean_acceptance"] is not None
        ]
        speeds = [
            v["speedup_vs_plain"]
            for v in prompts_map.values()
            if v["speedup_vs_plain"] is not None
        ]
        summary["configs"][cfg_name]["_overall"] = {
            "mean_tok_s": statistics.mean(vals) if vals else None,
            "mean_acceptance": statistics.mean(accs) if accs else None,
            "mean_speedup_vs_plain": statistics.mean(speeds) if speeds else None,
            "all_same_text_as_plain": (
                all(v["same_text_as_plain"] is True for v in prompts_map.values())
                if all(v["same_text_as_plain"] is not None for v in prompts_map.values())
                else None
            ),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 prompt, 1 rep, plain + gpu_n8")
    ap.add_argument("--only", help="run only this config name")
    args = ap.parse_args()

    configs = CONFIGS
    prompts = PROMPTS
    reps = 3
    out_csv = os.path.join(BENCH_DIR, f"specdec-{DATE_TAG}.csv")
    out_json = os.path.join(BENCH_DIR, f"specdec-{DATE_TAG}.json")

    if args.quick:
        configs = [c for c in CONFIGS if c["name"] in ("plain", "gpu_n8")]
        prompts = PROMPTS[:1]
        reps = 1
        out_csv = os.path.join(LOG_DIR, "specdec-quick.csv")
        out_json = os.path.join(LOG_DIR, "specdec-quick.json")
        os.makedirs(LOG_DIR, exist_ok=True)
    if args.only:
        configs = [c for c in CONFIGS if c["name"] == args.only]
        if not configs:
            raise SystemExit(f"unknown config {args.only!r}; choices: {[c['name'] for c in CONFIGS]}")
        if args.only != "plain":
            # keep a plain reference if present so same_text can still be checked
            pass

    for p in (TARGET, DRAFT, SERVER):
        if not os.path.exists(p):
            raise SystemExit(f"missing required file: {p}")

    all_rows = []
    plain_texts = None
    per_config_texts = {}
    for cfg in configs:
        rows, texts = run_config(cfg, prompts, reps, warmup=True)
        if cfg["name"] == "plain":
            plain_texts = texts
        for r in rows:
            if plain_texts is not None and r["prompt"] in plain_texts:
                r["same_text_as_plain"] = r["text"] == plain_texts[r["prompt"]]
            else:
                r["same_text_as_plain"] = None
        all_rows.extend(rows)
        per_config_texts[cfg["name"]] = texts
        write_csv(out_csv, all_rows)

    # If plain was not run this time, try to recover plain texts from existing JSON? We
    # don't store full text in JSON, so same_text_as_plain stays null for --only non-plain.
    meta = {
        "date": DATE_TAG,
        "server": os.path.relpath(SERVER, ROOT).replace(os.sep, "/"),
        "target": os.path.relpath(TARGET, ROOT).replace(os.sep, "/"),
        "draft": os.path.relpath(DRAFT, ROOT).replace(os.sep, "/"),
        "host": HOST,
        "port": PORT,
        "ctx_size": 4096,
        "ngl": 99,
        "spec_draft_n_min": N_MIN,
        "spec_type": "draft-simple (for draft configs; b13523 defaults --spec-type to none)",
        "reps": reps,
        "temperature": 0,
        "seed": 1,
        "max_tokens": 256,
        "cache_prompt": False,
        "quick": args.quick,
        "only": args.only,
        "configs": [
            {k: v for k, v in c.items()} for c in configs
        ],
        "prompts": [{"name": p["name"], "kind": p["kind"]} for p in prompts],
    }
    summary = build_summary(all_rows, plain_texts, meta)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    write_csv(out_csv, all_rows)
    print(f"\nwrote {out_csv}\nwrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
