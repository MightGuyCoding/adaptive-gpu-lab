"""Hardware calibration against public GPU benchmarks.

Runs the planner's own decode simulator (through calibrate_predict.js and the bundled GPU Lab.html)
on two families of public measurements:

  * Local LLM Advisor llama.cpp measurements (CC BY 4.0) for recent consumer RTX cards, and
  * manually transcribed tables for dual P40 / dual V100 (Agile Software, Oct 2026) and the
    llama.cpp CUDA scoreboard (Llama 2 7B Q4_0).

Learnable correction on top of the simulator's assumed 55% bandwidth efficiency:
  baseline    planner defaults, 55% of nominal bandwidth.
  efficiency  one effective-bandwidth fraction per GPU, fitted on training rows only.
  overhead    the same plus one fixed millisecond overhead per token per request (fitted, non-negative).

Training rows are short-context (depth 0) single-GPU measurements of dense models plus the
single-card P40 / V100-32 Qwen2.5-32B rows. All deeper-context rows, every multi-GPU row and other-backend
checks are held out. Unseen devices inherit a matching sibling or use 55%.
"""
import csv
import datetime
import hashlib
import html
import json
import math
import re
import sqlite3
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
BENCH = ROOT / "benchmarks"
EFF = 55.0
GIB_TO_GB = 1.073741824
HW_MAP = {
    "rtx-3060-12": "3060", "rtx-3090": "3090", "rtx-4060": "4060", "rtx-4060ti-16": "4060Ti",
    "rtx-4070": "4070", "rtx-4090": "4090", "rtx-5060ti-16": "5060Ti", "rtx-5070": "5070", "rtx-5070ti": "5070Ti",
    "rtx-5080": "5080", "rtx-5090": "5090",
    "rtx-pro-6000": None, "rtx-3060": None, "2x-rtx-3090": ["3090", "3090"],
}
PLANNER_KEYS = {"Qwen2.5-32B": "32", "Llama-3.3-70B": "70"}
SPLIT_TITLES = {
    "train": "Train (short context, single GPU)",
    "holdout_depth": "Held out: deeper context on the RTX cards",
    "holdout_multigpu": "Held out: dual RTX 3090 measurements",
    "holdout_external": "Held out: dual P40 / dual V100 (Qwen2.5-32B, Llama 3.3 70B)",
    "holdout_model": "Held out: other model or quantisation (Bielik 11B, PLLuM 12B)",
    "holdout_backend": "Held out: other backend for the same GPU (Vulkan / ROCm / SYCL)",
    "holdout_p100_dual": "Held out: dual P100 layer split (gavinbrow dataset)",
    "holdout_rental": "Held out: first-party rental measurements (llama-bench)",
    "holdout_hetero": "Held out: heterogeneous pair (RTX 3060 + Arc A770, Vulkan default split)",
}
VERSION_FILES = ["profiles.csv", "engine.js", "calibrate.py", "calibrate_predict.js", "calibrate_sensitivity.js", "planner.js", "benchmarks/models.json",
                 "benchmarks/agile_store_tg128.csv", "benchmarks/agile_tesla_models.csv",
                 "benchmarks/agile_prefill_lengths.csv", "benchmarks/specpicks_matrix_rows.csv",
                 "benchmarks/llamacpp_issue_solo_rows.csv", "benchmarks/llamacpp_extra_rows.csv",
                 "benchmarks/p100_llm_benchmarks_rows.csv", "benchmarks/p100_prefill_lengths.csv",
                 "benchmarks/p100_prefill_fit.csv", "benchmarks/hetero_pair_rows.csv",
                 "benchmarks/v100_32_llama_bench_rows.csv", "benchmarks/rigbench_tokatlas_rows.csv",
                 "benchmarks/sycl_llamacpp_scoreboard.csv",
                 "benchmarks/llamacpp_cuda_scoreboard.csv",
                 "benchmarks/llamacpp_vulkan_rocm_scoreboard.csv",
                 "benchmarks/local_llm_advisor_single.csv", "benchmarks/local_llm_advisor_multigpu.csv"]


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_profiles():
    out = {}
    for row in read_rows(ROOT / "profiles.csv"):
        out[row["id"]] = dict(memory_gbps=float(row["memory_gbps"]), tflops=float(row["tflops"]),
                              vram_gb=float(row["vram_gb"]), vendor=row["vendor"],
                              architecture=row["architecture"])
    return out


def load_architectures():
    return json.loads((BENCH / "models.json").read_text(encoding="utf-8"))["models"]


def kv_mb_per_token(arch, ctx):
    """MB of growing KV traffic per token at a context of ctx tokens (ignores fixed recurrent state).

    Full-attention layers use the config's global head dimensions when present (Gemma 4 keeps a
    different head_dim and KV-head count for them); sliding layers use head_dim/kv_heads and stop
    growing at sliding_window; hybrid linear-attention layers keep a fixed state that is ignored.
    """
    full_bytes = 2 * 2 * arch.get("global_head_dim", arch["head_dim"]) * arch.get("global_kv_heads", arch["kv_heads"])
    sliding_bytes = 2 * 2 * arch["head_dim"] * arch["kv_heads"]
    growing = arch["full_layers"] * full_bytes
    if arch["sliding_layers"] and arch["sliding_window"]:
        growing += arch["sliding_layers"] * sliding_bytes * min(ctx, arch["sliding_window"]) / ctx
    return growing / 1e6


PLANNER_KV = {"32": (2, 2, 128, 8, 64), "70": (2, 2, 128, 8, 80), "14": (2, 2, 128, 8, 48),
              "7": (2, 2, 128, 4, 28)}
PLANNER_HIDDEN = {"32": 5120, "70": 8192, "14": 5120, "7": 3584}


def record_kv_gb(rec):
    """KV cache size of a row in decimal GB (planner models use the formula in planner.js)."""
    if rec["kv_mb"] is not None:
        return rec["kv_mb"] * rec["context"] / 1000
    k, v, dim, heads, layers = PLANNER_KV[rec["model_key"]]
    return k * v * dim * heads * layers * rec["context"] / 1e9


def learn_capacity(records, profiles):
    """Largest quarter-GB per-GPU reserve that every training run's memory footprint permits.

    Vendor capacity labels are GiB, so each profile's vram_gb is converted to decimal GB before
    comparing with weights and KV (both in decimal GB).
    """
    slacks = []
    for rec in records:
        if rec["split"] != "train":
            continue
        vram_gb = sum(profiles[c]["vram_gb"] * GIB_TO_GB for c in rec["cards"])
        occupied = rec["weights_gb"] + record_kv_gb(rec)
        slacks.append({"id": rec["id"], "cards": rec["cards"], "occupied_gb": occupied, "vram_gb": vram_gb,
                       "slack_per_card_gb": (vram_gb - occupied) / len(rec["cards"])})
    tightest = min(slacks, key=lambda s: s["slack_per_card_gb"])
    reserve = math.floor(max(0.0, tightest["slack_per_card_gb"]) / 0.25 + 1e-9) * 0.25
    return reserve, tightest, slacks


RENTAL_MODELS = [
    # filename token -> (display model, planner model key or None for an architecture in models.json)
    ("qwen2.5-7b", "Qwen2.5 7B", "7"),
    ("qwen2.5-14b", "Qwen2.5 14B", "14"),
    ("qwen2.5-32b", "Qwen2.5 32B", "32"),
    ("llama-3.1-8b", "Llama 3.1 8B", None),
    ("llama-2-7b", "Llama 2 7B", None),
    ("qwen3-14b", "Qwen3 14B", None),
    ("qwen3-8b", "Qwen3 8B", None),
]
RENTAL_QUANT_RE = re.compile(r"(IQ\d+_[A-Z]+|Q\d+_K(?:_[A-Z]+)?|Q\d+_\d+|BF16|F16)", re.I)


def rental_model(filename):
    """Identify a rental GGUF from its filename: display model, planner key (or None), quant."""
    name = Path(filename).name
    low = name.lower()
    model, plan_key = None, None
    for token, display, key in RENTAL_MODELS:
        if token in low:
            model, plan_key = display, key
            break
    if model is None:
        raise ValueError(f"unrecognised rental GGUF filename: {name}")
    match = RENTAL_QUANT_RE.search(name)
    if not match:
        raise ValueError(f"no quantisation token in rental GGUF filename: {name}")
    return model, plan_key, match.group(1).upper()


def load_rental_records(profiles, archs, extra_models, rental_dir=None):
    """First-party rental rows: raw llama-bench CSVs plus small JSON manifests in benchmarks/rental/.

    Every row stays in the holdout_rental split. The manifest names the date, card profile id(s) and
    the llama-bench CSV; the CSV is the unmodified output of `llama-bench -o csv`.
    """
    rental_dir = Path(rental_dir) if rental_dir is not None else BENCH / "rental"
    if not rental_dir.is_dir():
        return []
    records = []
    for manifest_path in sorted(rental_dir.glob("*.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        missing = {"date", "cards", "file"} - set(manifest)
        if missing:
            raise ValueError(f"{manifest_path.name}: missing {sorted(missing)}")
        date = str(manifest["date"])
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            raise ValueError(f"{manifest_path.name}: date must be YYYY-MM-DD")
        cards = manifest["cards"]
        if not isinstance(cards, list) or not cards or not all(isinstance(c, str) and c in profiles for c in cards):
            raise ValueError(f"{manifest_path.name}: cards must be profile ids from profiles.csv")
        csv_path = manifest_path.parent / manifest["file"]
        if not csv_path.is_file():
            raise ValueError(f"{manifest_path.name}: missing {manifest['file']}")
        source = manifest.get("source") or f"rental-{date}-{'+'.join(cards)}"
        tag = manifest_path.stem
        rows = read_rows(csv_path)
        if not rows:
            continue
        # llama-bench -o csv columns: model_filename, model_size (bytes), n_prompt, n_gen, n_depth, avg_ts...
        prefill = defaultdict(lambda: defaultdict(list))
        parsed = []
        for row in rows:
            try:
                filename = row["model_filename"]
                avg_ts = float(row["avg_ts"])
                model_size = float(str(row["model_size"]).replace(",", ""))
                n_prompt, n_gen, n_depth = int(float(row["n_prompt"])), int(float(row["n_gen"])), int(float(row["n_depth"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{csv_path.name}: not a readable llama-bench CSV row ({exc})") from exc
            if not (math.isfinite(avg_ts) and avg_ts > 0 and model_size > 0):
                continue
            parsed.append((row, filename, avg_ts, model_size / 1e9, n_prompt, n_gen, n_depth))
            if n_gen == 0 and n_prompt > 0 and n_depth == 0:
                prefill[filename][n_prompt].append(avg_ts)
        # Peek at the model metadata once per row; errors mention the CSV so a bad transcription is obvious.
        for idx, (row, filename, avg_ts, weights_gb, n_prompt, n_gen, n_depth) in enumerate(parsed):
            if n_gen <= 0:
                continue
            model, plan_key, quant = rental_model(filename)
            ctx = n_depth + n_gen / 2
            if plan_key is not None:
                key = plan_key
                facts = dict(params=float(key), layers=PLANNER_KV[key][4], hidden=PLANNER_HIDDEN[key])
                kv_mb = None
            else:
                arch = archs[model]
                key = f"cal:rental:{model}:{quant}"
                if key not in extra_models:
                    extra_models[key] = {"name": key, "layers": arch["layers"], "hidden": arch["hidden"],
                                         "params": arch["params_b"], "gb": [weights_gb] * 3, "kvMb": 0}
                facts = dict(params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"])
                kv_mb = kv_mb_per_token(arch, ctx)
            pp512 = prefill.get(filename, {}).get(512)
            pp_tps = statistics.median(pp512) if (pp512 and n_depth == 0) else None
            samples = []
            if n_depth == 0:
                for prompt_tokens, values in sorted(prefill.get(filename, {}).items()):
                    samples.append({"prompt_tokens": prompt_tokens, "pp_tps": statistics.median(values)})
            shares = None
            if len(cards) > 1:
                if row.get("split_mode","layer").lower() not in ("layer","1"):
                    raise ValueError("Only layer-split multi-GPU measurements are supported")
                weights = [float(v) for v in re.split(r"[,/; ]+",row.get("tensor_split","").strip()) if v]
                if any(weights):
                    if len(weights)!=len(cards) or not all(math.isfinite(v) and v>0 for v in weights):
                        raise ValueError("Expected one positive tensor share per GPU")
                    shares = weights
            note_bits = [f"first-party llama-bench, {row.get('gpu_info', '?')}",
                         f"backend {row.get('backends', '?')}", f"commit {row.get('build_commit', '?')}",
                         f"split_mode {row.get('split_mode', '?')}, tensor_split {row.get('tensor_split', '?')}",
                         f"fa {row.get('flash_attn', '?')}", f"file {Path(filename).name}"]
            if manifest.get("variant"):
                note_bits.append(f"variant {manifest['variant']}")
            if manifest.get("notes"):
                note_bits.append(str(manifest["notes"]))
            records.append(dict(
                id=f"rental:{tag}:{idx}", split="holdout_rental", source=source, device="+".join(cards),
                cards=list(cards), model=model, quant=quant, model_key=key, depth=n_depth, tg_n=n_gen,
                context=ctx, weights_gb=weights_gb, kv_mb=kv_mb, measured=avg_ts, pp_n=512, pp_tps=pp_tps,
                date=date, shares=shares, prefill_samples=samples, note="; ".join(note_bits), **facts))
    return records


def build_records():
    profiles = load_profiles()
    archs = load_architectures()
    extra_models, records = {}, []

    def custom_model(key, arch, weights_gb):
        extra_models[key] = {"name": key, "layers": arch["layers"], "hidden": arch["hidden"],
                             "params": arch["params_b"], "gb": [weights_gb] * 3, "kvMb": 0}

    # Local LLM Advisor single-GPU dense rows.
    path = BENCH / "local_llm_advisor_single.csv"
    for i, row in enumerate(read_rows(path)):
        if row["model"] not in archs:
            continue
        mapped = HW_MAP.get(row["hw_id"])
        if not mapped or not isinstance(mapped, str):
            continue
        arch = archs[row["model"]]
        depth, tg_n = int(row["depth"]), int(row["tg_n"])
        ctx = depth + tg_n / 2
        weights_gb = float(row["size_gib"]) * GIB_TO_GB
        key = f"cal:lla:{row['model']}:{row['quant']}"
        if key not in extra_models:
            custom_model(key, arch, weights_gb)
        assert extra_models[key]["gb"][0] == weights_gb
        records.append(dict(
            id=f"lla-single:{i}", split="train" if depth == 0 else "holdout_depth",
            source="LocalLLMAdvisor single", device=mapped, cards=[mapped], model=row["model"],
            quant=row["quant"], model_key=key, depth=depth, tg_n=tg_n, context=ctx, weights_gb=weights_gb,
            kv_mb=kv_mb_per_token(arch, ctx), measured=float(row["tg_tps"]), date=row["date"],
            params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"],
            pp_n=int(row["pp_n"]), pp_tps=float(row["pp_tps"]),
            note=f"hw_id={row['hw_id']}, build {row['build_num']}"))

    # Local LLM Advisor dual RTX 3090 dense rows (all held out).
    path = BENCH / "local_llm_advisor_multigpu.csv"
    for i, row in enumerate(read_rows(path)):
        arch = archs.get(row["model"])
        depth, tg_n = int(row["depth"]), int(row["tg_n"])
        ctx = depth + tg_n / 2
        weights_gb = float(row["size_gib"]) * GIB_TO_GB
        if arch:
            key = f"cal:lla:{row['model']}:{row['quant']}"
            if key not in extra_models:
                custom_model(key, arch, weights_gb)
            kv_mb = kv_mb_per_token(arch, ctx)
            facts = dict(params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"])
        elif row["model"] == "Llama 3.3 70B" and row["quant"] == "Q4_K_M":
            # Reported by the same source under the planner's own Llama 3.3 70B definition.
            key, kv_mb = "70", None
            facts = dict(params=70.0, layers=80, hidden=8192)
        else:
            continue
        records.append(dict(
            id=f"lla-multigpu:{i}", split="holdout_multigpu", source="LocalLLMAdvisor dual 3090",
            device="3090+3090", cards=["3090", "3090"], model=row["model"], quant=row["quant"],
            model_key=key, depth=depth, tg_n=tg_n, context=ctx, weights_gb=weights_gb,
            kv_mb=kv_mb, measured=float(row["tg_tps"]), date=row["date"],
            pp_n=int(row["pp_n"]), pp_tps=float(row["pp_tps"]), **facts,
            note=f"hw_id={row['hw_id']}, layer split"))

    # Agile Software P40 / V100-32 table. Single-card 32B rows train; the other four rows are held out.
    path = BENCH / "agile_store_tg128.csv"
    for i, row in enumerate(read_rows(path)):
        cards = row["cards"].split("+")
        train = len(cards) == 1 and row["model_key"] == "Qwen2.5-32B"
        depth, tg_n = int(row["depth"]), int(row["tg_n"])
        assert row["quant"] == "Q4_K_M"
        key = PLANNER_KEYS[row["model_key"]]
        records.append(dict(
            id=f"agile:{i}", split="train" if train else "holdout_external",
            source="Agile Software blog", device="+".join(cards), cards=cards, model=row["model"],
            quant=row["quant"], model_key=key, depth=depth, tg_n=tg_n,
            context=depth + tg_n / 2, weights_gb=float(row["weights_gb"]), kv_mb=None,
            measured=float(row["tg_tps"]), date="2026-10-14",
            params=float(key), layers=PLANNER_KV[key][4], hidden=PLANNER_HIDDEN[key],
            pp_n=512, pp_tps=float(row["pp_tps"]), note=row["config"]))

    # Agile Software Tesla model table (Bielik 11B, PLLuM 12B, Llama 3.1 8B; llama-bench build 6ad4ab0).
    # Train rows are Bielik Q4, PLLuM Q4 on V100 and P40 Llama 3.1 8B; P100 PLLuM and the Q5_K_M rows are held out.
    path = BENCH / "agile_tesla_models.csv"
    for i, row in enumerate(read_rows(path)):
        assert row["profile"] in profiles and row["model"] in archs
        arch = archs[row["model"]]
        weights_gb = float(row["weights_gb"])
        key = f"cal:agile:{row['model']}:{row['quant']}"
        if key not in extra_models:
            custom_model(key, arch, weights_gb)
        records.append(dict(
            id=f"agilemodel:{i}",
            split="train" if row["split_role"] == "train" else "holdout_model",
            source="Agile Tesla models", device=row["profile"], cards=[row["profile"]],
            model=row["model"], quant=row["quant"], model_key=key, depth=0, tg_n=128, context=64,
            weights_gb=weights_gb, kv_mb=kv_mb_per_token(arch, 64), measured=float(row["tg128"]),
            pp_n=512, pp_tps=float(row["pp512"]), params=arch["params_b"], layers=arch["layers"],
            hidden=arch["hidden"], date="2026-08-13", note=row["notes"]))

    # SpecPicks "will-it-run" matrix rows (CC BY 4.0): aggregated community/Ollama medians with context
    # not stated. Used only to close the RTX 4080 hole and add rows for RTX 3060 Ti and Arc B580.
    path = BENCH / "specpicks_matrix_rows.csv"
    planner_names = {"Qwen2.5 7B": "7", "Qwen2.5 14B": "14", "Qwen2.5 32B": "32"}
    for i, row in enumerate(read_rows(path)):
        assert row["profile"] in profiles and row["split_role"] == "train"
        model, quant, weights_gb = row["model"], row["quant"], float(row["weights_gb"])
        if model in planner_names:
            key = planner_names[model]
            facts = dict(params=float(key), layers=PLANNER_KV[key][4], hidden=PLANNER_HIDDEN[key])
            kv_mb = None
        else:
            assert model in archs, model
            arch = archs[model]
            key = f"cal:spec:{model}:{quant}"
            if key not in extra_models:
                custom_model(key, arch, weights_gb)
            facts = dict(params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"])
            kv_mb = kv_mb_per_token(arch, 64)
        records.append(dict(
            id=f"specpicks:{i}", split="train", source="SpecPicks matrix", device=row["profile"],
            cards=[row["profile"]], model=model, quant=quant, model_key=key, depth=0, tg_n=128,
            context=64, weights_gb=weights_gb, kv_mb=kv_mb, measured=float(row["tg128"]),
            date="2026-12-14", pp_n=0, pp_tps=None, note=row["notes"], **facts))

    # llama.cpp issue #28863 single-card controls on one RX 7900 XTX (ROCm, Qwen3.8 27B Q4_K_XL and Qwen2.5 7B Q8_0).
    path = BENCH / "llamacpp_issue_solo_rows.csv"
    for i, row in enumerate(read_rows(path)):
        assert row["profile"] in profiles and row["split_role"] == "train"
        model, quant, weights_gb = row["model"], row["quant"], float(row["weights_gb"])
        tg_n = int(row["tg_n"])
        ctx = tg_n / 2
        if model == "Qwen2.5 7B":
            key = "7"
            facts = dict(params=float(key), layers=PLANNER_KV[key][4], hidden=PLANNER_HIDDEN[key])
            kv_mb = None
        else:
            assert model in archs, model
            arch = archs[model]
            key = f"cal:issue:{model}:{quant}"
            if key not in extra_models:
                custom_model(key, arch, weights_gb)
            facts = dict(params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"])
            kv_mb = kv_mb_per_token(arch, ctx)
        records.append(dict(
            id=f"issue:{i}", split="train", source="llama.cpp issue solo", device=row["profile"],
            cards=[row["profile"]], model=model, quant=quant, model_key=key, depth=0, tg_n=tg_n,
            context=ctx, weights_gb=weights_gb, kv_mb=kv_mb, measured=float(row["tg128"]),
            pp_n=int(row["pp_n"]), pp_tps=float(row["pp_tps"]), date=row.get("date") or "2026-09-13",
            note=row["notes"], **facts))

    # NOTE: the diunox/arc-inference-bench Arc A770 SYCL server rows were removed again in this turn:
    # their client-side end-to-end tok/s (e.g. Mistral 7B 25.6) includes prompt time and is not
    # comparable with llama-bench decode tg (SYCL scoreboard A770 Llama 2 7B Q4_0 is 73.7 tok/s).

    # llama.cpp CUDA scoreboard (Llama 2 7B Q4_0, flash attention on).
    arch = archs["Llama 2 7B"]
    key = "cal:llama2-7b:Q4_0"
    custom_model(key, arch, 3.825807040)
    path = BENCH / "llamacpp_cuda_scoreboard.csv"
    for i, row in enumerate(read_rows(path)):
        assert row["profile"] in profiles and row["fa"] == "1"
        tg_n = 128
        ctx = tg_n / 2
        records.append(dict(
            id=f"scoreboard:{i}", split="train", source="llama.cpp #15013 scoreboard",
            device=row["profile"], cards=[row["profile"]], model="Llama 2 7B", quant="Q4_0",
            model_key=key, depth=0, tg_n=tg_n, context=ctx, weights_gb=3.825807040,
            kv_mb=kv_mb_per_token(arch, ctx), measured=float(row["tg128"]), date="viewed 2026-12-16",
            params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"],
            pp_n=512, pp_tps=float(row["pp512"]),
            note=f"{row['hardware_label']}; commit {row['commit']}; {row.get('notes', '')}"))

    # llama.cpp Vulkan (#10879) and ROCm (#15021) scoreboards, same Llama 2 7B Q4_0 model.
    # Rows whose profile's declared backend has a measurement use it for training; the other
    # backend's measurement of the same card stays held out for the backend-generalisation check.
    path = BENCH / "llamacpp_vulkan_rocm_scoreboard.csv"
    for i, row in enumerate(read_rows(path)):
        assert row["profile"] in profiles and row["fa"] in ("0", "1")
        assert row["split_role"] in ("train", "holdout_backend")
        records.append(dict(
            id=f"vulkanrocm:{i}",
            split="holdout_backend" if row["split_role"] == "holdout_backend" else "train",
            source="llama.cpp Vulkan/ROCm scoreboard", device=row["profile"], cards=[row["profile"]],
            model="Llama 2 7B", quant="Q4_0", model_key=key, depth=0, tg_n=128, context=64,
            weights_gb=3.825807040, kv_mb=kv_mb_per_token(arch, 64), measured=float(row["tg128"]),
            date="viewed 2026-12-17",
            params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"],
            pp_n=512, pp_tps=float(row["pp512"]),
            note=f"{row['hardware_label']}; backend {row['backend']}; FA {row['fa']}; commit {row['commit']}"))

    # gavinbrow/p100-llm-benchmarks (CC BY 4.0): 2x Tesla P100-PCIE-16GB, llama.cpp b10970 CUDA 12.4.
    # Six one-card rows train; seven two-card layer-split rows are held out as a dual-P100 check.
    p100_map = {"Meta-Llama-3.1-8B-Instruct": "Llama 3.1 8B", "Mistral-Small-3.2-24B-Instruct-2506": "Mistral Small 3.2 24B",
                "Qwen3.5-9B": "Qwen3.5 9B", "Qwen3.6-27B": "Qwen3.6 27B", "gemma-4-12B-it-qat": "Gemma 4 12B",
                "Qwen3.8-27B": "Qwen3.8 27B"}
    path = BENCH / "p100_llm_benchmarks_rows.csv"
    for i, row in enumerate(read_rows(path)):
        archname = p100_map[row["model"]]
        arch = archs[archname]
        weights_gb = float(row["weights_gb"])
        key = f"cal:p100:{archname}:{row['quant']}"
        if key not in extra_models:
            custom_model(key, arch, weights_gb)
        cards = row["cards"].split("+")
        assert row["split_role"] in ("train", "holdout_p100_dual")
        records.append(dict(
            id=f"p100:{i}", split=row["split_role"], source="P100 llm-benchmarks (gavinbrow)",
            device="+".join(cards), cards=cards, model=row["model"], quant=row["quant"], model_key=key,
            depth=0, tg_n=128, context=64, weights_gb=weights_gb, kv_mb=kv_mb_per_token(arch, 64),
            measured=float(row["tg128"]), pp_n=512, pp_tps=float(row["pp512"]),
            date="2026", params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"], note=row["notes"]))

    # V100 32GB llama-bench rows from the legacy-gpu-llm-notes buyers guide (PrismML fork 3ae4f51, CUDA 12.9).
    v100_map = {"Qwen3.5 4B": "Qwen3.5 4B", "Gemma 4 12B": "Gemma 4 12B", "Qwen3.8 27B": "Qwen3.8 27B"}
    path = BENCH / "v100_32_llama_bench_rows.csv"
    for i, row in enumerate(read_rows(path)):
        model, quant = row["model"], row["quant"]
        if model == "Qwen2.5-Coder 7B":
            key = "7"
            weights_gb = 4.68
            facts = dict(params=7.0, layers=PLANNER_KV[key][4], hidden=PLANNER_HIDDEN[key])
            kv_mb = None
        else:
            archname = v100_map[model]
            arch = archs[archname]
            weights_gb = float(row["weights_gb"])
            key = f"cal:v100:{archname}:{quant}"
            if key not in extra_models:
                custom_model(key, arch, weights_gb)
            facts = dict(params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"])
            kv_mb = kv_mb_per_token(arch, 64)
        records.append(dict(
            id=f"v100:{i}", split="train", source="V100 32GB llama-bench (brooks guide)", device="V100-32",
            cards=["V100-32"], model=model, quant=quant, model_key=key, depth=0, tg_n=128, context=64,
            weights_gb=weights_gb, kv_mb=kv_mb, measured=float(row["tg128"]), pp_n=512,
            pp_tps=float(row["pp512"]), date="2026-09", note=row["notes"], **facts))

    # llama.cpp SYCL scoreboard discussion #23313: llama-bench rows for Arc A770 (4), B570 (1) and B580 (2).
    llama2_key, llama2_arch = "cal:llama2-7b:Q4_0", archs["Llama 2 7B"]
    path = BENCH / "sycl_llamacpp_scoreboard.csv"
    for i, row in enumerate(read_rows(path)):
        model, quant, weights_gb = row["model"], row["quant"], float(row["weights_gb"])
        if model == "Llama 2 7B":
            key, arch, kv_mb = llama2_key, llama2_arch, kv_mb_per_token(llama2_arch, 64)
        elif model in ("Qwen2.5-Coder 14B", "R1-Distill-Qwen 14B"):
            key = "14"
            facts = dict(params=14.0, layers=PLANNER_KV[key][4], hidden=PLANNER_HIDDEN[key])
            arch, kv_mb = None, None
        else:
            assert model in archs, model
            arch = archs[model]
            key = f"cal:syclsc:{model}:{quant}"
            if key not in extra_models:
                custom_model(key, arch, weights_gb)
            kv_mb = kv_mb_per_token(arch, 64)
        if arch is not None:
            facts = dict(params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"])
        assert row["split_role"] == "train"
        records.append(dict(
            id=f"syclsc:{i}", split="train", source="SYCL scoreboard #23313", device=row["profile"],
            cards=[row["profile"]], model=model, quant=quant, model_key=key, depth=0, tg_n=128,
            context=64, weights_gb=weights_gb, kv_mb=kv_mb, measured=float(row["tg128"]), pp_n=512,
            pp_tps=float(row["pp512"]), date="2026", note=row["notes"], **facts))

    # RX 7900 XT (Qwen3 14B, ROCm train / Vulkan holdout) and RX 9070 XT (Llama 3.2 3B, ROCm train / Vulkan holdout).
    extra_map = {"Qwen3 14B": "Qwen3 14B", "Llama 3.2 3B": "Llama 3.2 3B"}
    path = BENCH / "llamacpp_extra_rows.csv"
    for i, row in enumerate(read_rows(path)):
        archname = extra_map[row["model"]]
        arch = archs[archname]
        weights_gb = float(row["weights_gb"])
        key = f"cal:extra:{archname}:{row['quant']}"
        if key not in extra_models:
            custom_model(key, arch, weights_gb)
        tg_n = int(row["tg_n"])
        ctx = tg_n / 2
        assert row["split_role"] in ("train", "holdout_backend")
        records.append(dict(
            id=f"extra:{i}", split=row["split_role"], source="llama.cpp community tables", device=row["profile"],
            cards=[row["profile"]], model=row["model"], quant=row["quant"], model_key=key, depth=0, tg_n=tg_n,
            context=ctx, weights_gb=weights_gb, kv_mb=kv_mb_per_token(arch, ctx), measured=float(row["tg128"]),
            pp_n=int(row["pp_n"]), pp_tps=float(row["pp_tps"]), date="2026", params=arch["params_b"],
            layers=arch["layers"], hidden=arch["hidden"], note=row["notes"]))

    # Token Atlas community records (Arc A750 SYCL, RTX 3070 CUDA) and RigBench dataset (RTX 4080 CUDA),
    # all llama 7B Q4_0 llama-bench rows already keyed as cal:llama2-7b:Q4_0.
    path = BENCH / "rigbench_tokatlas_rows.csv"
    for i, row in enumerate(read_rows(path)):
        assert row["profile"] in profiles and row["model"] == "Llama 2 7B" and row["quant"] == "Q4_0"
        assert row["split_role"] in ("train", "holdout_backend")
        records.append(dict(
            id=f"rigtok:{i}", split=row["split_role"], source=row["source"], device=row["profile"],
            cards=[row["profile"]], model=row["model"], quant=row["quant"], model_key=llama2_key, depth=0,
            tg_n=128, context=64, weights_gb=float(row["weights_gb"]),
            kv_mb=kv_mb_per_token(llama2_arch, 64), measured=float(row["tg128"]), pp_n=512,
            pp_tps=float(row["pp512"]), date="2025-2026", params=llama2_arch["params_b"],
            layers=llama2_arch["layers"], hidden=llama2_arch["hidden"], note=row["notes"]))

    # Public heterogeneous pair row: RTX 3060 + Arc A770 (Vulkan, issue #27137). Held out because the
    # source does not give layer counts. Approximate by capacity and report adaptive separately.
    path = BENCH / "hetero_pair_rows.csv"
    for i, row in enumerate(read_rows(path)):
        cards = row["cards"].split("+")
        assert all(c in profiles for c in cards) and row["model"] in archs
        assert row["split_role"] == "holdout_hetero" if "split_role" in row else True
        arch = archs[row["model"]]
        weights_gb = float(row["weights_gb"])
        key = f"cal:hetero:{row['model']}:{row['quant']}"
        if key not in extra_models:
            custom_model(key, arch, weights_gb)
        tg_n = int(row["tg_n"])
        ctx = tg_n / 2
        assert row.get("layout", "default-split") == "default-split"
        records.append(dict(
            id=f"hetero:{i}", split="holdout_hetero", source="llama.cpp hetero pair issue #27137",
            device="+".join(cards), cards=cards, model=row["model"], quant=row["quant"], model_key=key,
            depth=0, tg_n=tg_n, context=ctx, weights_gb=weights_gb, kv_mb=kv_mb_per_token(arch, ctx),
            measured=float(row["tg128"]), pp_n=int(row["pp_n"]), pp_tps=float(row["pp_tps"]),
            date="2026-08-15", params=arch["params_b"], layers=arch["layers"], hidden=arch["hidden"],
            note=row["notes"]))

    # First-party rental and local measurements (benchmarks/rental/, benchmarks/local/); empty until imported.
    for folder in (BENCH / "rental", BENCH / "local"):
        records.extend(load_rental_records(profiles, archs, extra_models, rental_dir=folder))

    # Basic data hygiene: unique ids and only training rows may be short-context single-card LLA rows.
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))
    return records, extra_models


def run_simulator(records, extra_models, r_by_device=None, reserve=None, *, params=None, adaptive=False):
    """Predict with the bundled planner. r_by_device maps GPU id -> fraction of nominal bandwidth."""
    rows = []
    for rec in records:
        # "experimental" compatibility lets single-card rows for Legacy/HIP/SYCL-labelled profiles
        # through; for one card (or identical cards) it produces the same timing as "realistic".
        o = {"model": rec["model_key"], "quant": 0, "context": rec["context"], "eff": EFF,
             "policy": "experimental", "offload": False}
        scales = {}
        if r_by_device is not None:
            for card in rec["cards"]:
                scales[card] = r_by_device(card) / (EFF / 100)
        strategy = "adaptive" if adaptive else rec.get("shares") or "capacity"
        rows.append(dict(o=o, cards=rec["cards"], kvMb=rec["kv_mb"], weights=rec["weights_gb"],
                         strategy=strategy, scales=scales, reserve=reserve))
    fits = {k:device_params(params,k) for k in load_profiles()} if params else {}
    payload = json.dumps({"extraModels": extra_models, "rows": rows, "fits": fits})
    result = subprocess.run(["node", "calibrate_predict.js"], cwd=ROOT, input=payload,
                            capture_output=True, text=True, check=True, encoding="utf-8")
    out = json.loads(result.stdout)
    assert len(out) == len(records)
    return out


def _weighted_fit(data):
    """Fit t = a*x + c by weighted least squares on (x, t, bw) samples, not crossing physical bounds.

    x is GB of traffic, bw the device's nominal GB/s, t milliseconds. Returns
    (r_fraction_of_nominal, overhead_ms).
    """
    # Model in milliseconds: t_ms = 1000 * x / (bw * r) + c.
    r_values = [1000 * x / (bw * t) for x, t, bw in data]
    r_median = min(statistics.median(r_values), 1.0)
    distinct = {round(x / bw, 6) for x, _, bw in data}
    if len(data) < 2 or len(distinct) < 2:
        return r_median, 0.0
    xs = [x for x, _, _ in data]
    # An intercept plus slope is only identifiable when model sizes differ enough; two rows for
    # nearly the same 11-12B model (V100: Bielik 6.7 GB, PLLuM 7.5 GB) would put the whole
    # small-model overhead into the intercept and over-predict a 70B model.
    if max(xs) - min(xs) < 0.5 * min(xs):
        return r_median, 0.0
    w = [1 / (t * t) for _, t, _ in data]
    sw = sum(w)
    xb = sum(wi * x for wi, (x, _, _) in zip(w, data)) / sw
    tb = sum(wi * t for wi, (_, t, _) in zip(w, data)) / sw
    var = sum(wi * (x - xb) ** 2 for wi, (x, _, _) in zip(w, data))
    if var <= 0:
        return r_median, 0.0
    a = sum(wi * (x - xb) * (t - tb) for wi, (x, t, _) in zip(w, data)) / var
    c = tb - a * xb
    bw = data[0][2]
    if c < 0:
        c = 0.0
        a = sum(wi * x * t for wi, (x, t, _) in zip(w, data)) / sum(wi * x * x for wi, (x, _, _) in zip(w, data))
    r = 1000 / (a * bw) if a > 0 else r_median
    if r > 1:
        r = 1.0
        c = max(0.0, sum(wi * (t - 1000 * x / (bw * r)) for wi, (x, t, _) in zip(w, data)) / sw)
    return r, c


def fit(baseline, records, profiles):
    """Learn per-device efficiency and overhead from training rows that are single-GPU and resident."""
    per_device = defaultdict(list)
    for rec, res in zip(records, baseline):
        if rec["split"] != "train" or not res["fit"]:
            continue
        gpu_parts = [p for p in res["parts"] if p["id"] != "CPU"]
        if len(gpu_parts) != 1 or res["cpuLayers"]:
            continue
        device = gpu_parts[0]["id"]
        b = res["w"]["total"]
        t_ms = 1000.0 / rec["measured"]
        bw = profiles[device]["memory_gbps"]
        per_device[device].append((b, t_ms, bw))
    devices = {}
    for device in sorted(per_device):
        r, c = _weighted_fit(per_device[device])
        devices[device] = {"r": r, "overhead_ms": c, "train_rows": len(per_device[device])}
    # Cards with no rows of their own inherit a fitted sibling with the same vendor, architecture
    # and nominal bandwidth (for example the 16 GB V100 from the V100-32 profile).
    aliases = {}
    for device, prof in profiles.items():
        if device in devices:
            continue
        for other in sorted(devices):
            o = profiles[other]
            if (prof["vendor"], prof["architecture"], prof["memory_gbps"]) == (
                    o["vendor"], o["architecture"], o["memory_gbps"]):
                aliases[device] = other
                break
    return {"assumed_eff": EFF, "devices": devices, "aliases": aliases,
            "train_rows": sum(len(v) for v in per_device.values())}


def device_params(params, device):
    """Fitted correction for a GPU; aliases inherit a sibling, other cards keep the planner default."""
    name = device if device in params["devices"] else params.get("aliases", {}).get(device)
    return params["devices"].get(name, {"r": EFF / 100, "overhead_ms": 0.0})


def prefill_gflops(rec, prompt_tokens):
    """Prompt-processing FLOPs in GFLOPs: linear projections plus quadratic attention."""
    return 2 * rec["params"] * prompt_tokens + 4 * rec["layers"] * rec["hidden"] * prompt_tokens ** 2 / 1e9


PREFILL_REF_PARAMS = 7.0


def prefill_tflops(fit, params, prompt_tokens, alpha):
    """Effective prompt-processing TFLOPS for a model of params billion at prompt_tokens.

    fit is one device entry from calibration.json params.prefill.devices: tflops_eff is the
    effective TFLOPS at the 7B reference when size_beta is non-zero, otherwise the flat median.
    """
    size = (params / PREFILL_REF_PARAMS) ** (-fit.get("size_beta", 0.0))
    length = max(1.0, prompt_tokens / 512.0) ** (-alpha)
    return fit["tflops_eff"] * size * length


def fit_prefill(records):
    """Effective prompt-processing TFLOPS per GPU from pp512 rows; higher-quant rows are held out.

    Fit rows: depth-0 pp512 rows of the training split, using Q4_K_M for Local LLM Advisor and all
    training rows of the scoreboards / agile table. The held-out check is the non-Q4_K_M (Q8_0, Q6_K)
    Local LLM Advisor depth-0 pp512 rows, so it tests transfer across quantisation and model families.

    Two extra terms, both fitted without touching the holdouts:
      * size_beta per GPU (log-log decline of effective TFLOPS with parameter count), only for a GPU
        with at least 5 pp512 rows across 4+ distinct model sizes spanning 2x and a decline of at
        least 0.10. Only P100 qualifies (beta ~0.27); other GPUs keep beta 0 and the median.
      * prompt-length decay alpha (global), fitted from the P100 Qwen3.8-27B rows in
        p100_prefill_fit.csv: effective TFLOPS scales as max(1, P/512)^-alpha for prompts longer
        than 512 tokens. The six P100 models in p100_prefill_lengths.csv and the P40 Bielik sweep
        remain held out and check this term on other models, quants and an older architecture.
    """
    archs = load_architectures()
    fit_by, hold = defaultdict(list), []
    for rec in records:
        if rec.get("depth") != 0 or rec.get("pp_n") != 512 or not rec.get("pp_tps"):
            continue
        if rec["source"] == "LocalLLMAdvisor single":
            if rec["split"] != "train":
                continue
            if rec["quant"] != "Q4_K_M":
                hold.append(rec)
                continue
        elif rec["split"] != "train":
            continue
        P = 512
        fit_by[rec["device"]].append((rec, prefill_gflops(rec, P) / (P * 1000 / rec["pp_tps"])))
    devices, size_fits = {}, {}
    for d, items in sorted(fit_by.items()):
        vals = [tf for _, tf in items]
        params = [rec["params"] for rec, _ in items]
        beta = 0.0
        base = statistics.median(vals)
        if (len(items) >= 5 and len({round(p, 4) for p in params}) >= 4
                and max(params) / min(params) >= 2.0):
            xs = [math.log(p) for p in params]
            ys = [math.log(v) for v in vals]
            xb, yb = sum(xs) / len(xs), sum(ys) / len(ys)
            var = sum((x - xb) ** 2 for x in xs)
            slope = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / var if var > 0 else 0.0
            if slope <= -0.10:
                beta = -slope
                base = math.exp(statistics.mean(
                    math.log(v) + beta * (math.log(p) - math.log(PREFILL_REF_PARAMS))
                    for p, v in zip(params, vals)))
                size_fits[d] = round(beta, 3)
        devices[d] = {"tflops_eff": round(base, 3), "size_beta": round(beta, 3), "train_rows": len(items)}

    # Prompt-length decay alpha from the independent P100 Qwen3.8-27B fit rows (pp512 and pp2048).
    alpha_rows, alpha_values = [], []
    for row in read_rows(BENCH / "p100_prefill_fit.csv"):
        arch = archs[row["model"]]
        P0, P1 = 512, 2048
        pp0, pp1 = float(row["pp512"]), float(row["pp2048"])
        def gf(arch_, P):
            return 2 * arch_["params_b"] * P + 4 * arch_["layers"] * arch_["hidden"] * P * P / 1e9
        tf0 = gf(arch, P0) / (P0 * 1000 / pp0)
        tf1 = gf(arch, P1) / (P1 * 1000 / pp1)
        a = max(0.0, math.log(tf0 / tf1) / math.log(P1 / P0))
        alpha_values.append(a)
        alpha_rows.append({"model": row["model"], "quant": row["quant"], "pp512": pp0, "pp2048": pp1,
                           "tf512": round(tf0, 2), "tf2048": round(tf1, 2), "alpha": round(a, 3)})
    alpha = round(statistics.median(alpha_values), 4) if alpha_values else 0.0

    errs = []
    for rec in hold:
        fit = devices.get(rec["device"])
        if fit is None:
            continue
        P = 512
        predicted = prefill_tflops(fit, rec["params"], P, alpha) * P * 1000 / prefill_gflops(rec, P)
        errs.append((predicted / rec["pp_tps"] - 1) * 100)
    abs_err = sorted(abs(e) for e in errs)
    validation = dict(n=len(errs), mdape_pct=round(statistics.median(abs_err), 2) if errs else None,
                      mape_pct=round(sum(abs_err) / len(abs_err), 2) if errs else None,
                      bias_pct=round(statistics.median(errs), 2) if errs else None,
                      max_ape_pct=round(abs_err[-1], 2) if abs_err else None)
    # Long-prompt holdout: P40 prompt-length sweep (Bielik 11B Q4_K_M at 2048/4096/8192 tokens).
    long_rows, long_errs = [], []
    for row in read_rows(BENCH / "agile_prefill_lengths.csv"):
        dev = row["profile"]
        if dev not in devices:
            continue
        arch = archs[row["model"]]
        P = int(row["prompt_tokens"])
        gflops = 2 * arch["params_b"] * P + 4 * arch["layers"] * arch["hidden"] * P * P / 1e9
        predicted = prefill_tflops(devices[dev], arch["params_b"], P, alpha) * P * 1000 / gflops
        measured = float(row["pp_tps"])
        error = (predicted / measured - 1) * 100
        long_errs.append(abs(error))
        long_rows.append({"prompt_tokens": P, "measured": measured, "predicted": round(predicted, 1),
                          "error_pct": round(error, 1)})
    long_validation = dict(n=len(long_errs),
                           mdape_pct=round(statistics.median(long_errs), 2) if long_errs else None,
                           rows=long_rows)
    # Second-architecture long-prompt holdout: six one-card P100 rows at 2048 prompt tokens (4.9-27B models).
    p100_rows, p100_errs = [], []
    if "P100" in devices:
        for row in read_rows(BENCH / "p100_prefill_lengths.csv"):
            arch = archs[row["model"]]
            P = int(row["prompt_tokens"])
            gflops = 2 * arch["params_b"] * P + 4 * arch["layers"] * arch["hidden"] * P * P / 1e9
            predicted = prefill_tflops(devices["P100"], arch["params_b"], P, alpha) * P * 1000 / gflops
            measured = float(row["pp_tps"])
            error = (predicted / measured - 1) * 100
            p100_errs.append(error)
            p100_rows.append({"model": row["model"], "quant": row["quant"], "prompt_tokens": P,
                              "measured": measured, "predicted": round(predicted, 1), "error_pct": round(error, 1)})
    p100_validation = dict(n=len(p100_errs),
                           mdape_pct=round(statistics.median(abs(e) for e in p100_errs), 2) if p100_errs else None,
                           min_error_pct=round(min(p100_errs), 1) if p100_errs else None,
                           max_error_pct=round(max(p100_errs), 1) if p100_errs else None,
                           rows=p100_rows)
    # First-party rental prefill rows (always held out): predicted from the single-card fitted TFLOPS.
    rental_rows, rental_errs = [], []
    for rec in records:
        if rec["split"] != "holdout_rental" or len(rec["cards"]) != 1 or not rec.get("prefill_samples"):
            continue
        fit = devices.get(rec["device"])
        if fit is None:
            continue
        for sample in rec["prefill_samples"]:
            P = sample["prompt_tokens"]
            gflops = 2 * rec["params"] * P + 4 * rec["layers"] * rec["hidden"] * P * P / 1e9
            predicted = prefill_tflops(fit, rec["params"], P, alpha) * P * 1000 / gflops
            measured = sample["pp_tps"]
            error = (predicted / measured - 1) * 100
            rental_errs.append(error)
            rental_rows.append({"device": rec["device"], "model": rec["model"], "quant": rec["quant"],
                                "prompt_tokens": P, "measured": round(measured, 1),
                                "predicted": round(predicted, 1), "error_pct": round(error, 1)})
    rental_validation = {"n": len(rental_errs),
                         "mdape_pct": round(statistics.median(abs(e) for e in rental_errs), 2) if rental_errs else None,
                         "rows": rental_rows}
    params = {"devices": devices, "length_alpha": alpha, "length_fit_rows": len(alpha_rows)}
    return params, {
        "train_rows": sum(len(v) for v in fit_by.values()), "devices": len(devices),
        "length_alpha": alpha, "length_fit_rows": len(alpha_rows), "length_fit_rows_detail": alpha_rows,
        "size_beta_devices": size_fits,
        "holdout_quant": validation, "long_prompt": long_validation, "long_prompt_p100": p100_validation,
        "rental": rental_validation,
        # Cross-check: Agile's two-card P40 Llama 3.3 70B pp512 measurement, never used for the TFLOPS fit.
        "p40_two_card_70b_pp512_predicted": round(
            prefill_tflops(devices["P40"], 70.0, 512, alpha) * 512 * 1000
            / (2 * 70 * 512 + 4 * 80 * 8192 * 512 ** 2 / 1e9), 1)
        if "P40" in devices else None}


def apply_correction(baseline, params, profiles):
    """Per-token time = max(traffic/(bandwidth*r), compute/tflops) per GPU part + link + one overhead.

    The fixed overhead is added once per token per request (the largest fitted value across the
    GPUs in the path), not once per GPU: the held-out dual-RTX-3090 rows show the single-card
    intercept does not double when layers are split over two cards.
    """
    out = []
    for res in baseline:
        if not res["fit"]:
            out.append(None)
            continue
        w = res["w"]
        layers, total, flops = w["layers"], w["total"], w["flops"]
        link = res["time"] - sum(p["ms"] * p["n"] for p in res["parts"])
        t = link
        overhead = 0.0
        for part in res["parts"]:
            if part["id"] == "CPU":
                t += part["ms"] * part["n"]
                continue
            fitted = device_params(params, part["id"])
            prof = profiles[part["id"]]
            share = part["n"] / layers
            mem_ms = total * share * 1000 / (prof["memory_gbps"] * fitted["r"])
            comp_ms = flops * share / prof["tflops"]
            t += max(mem_ms, comp_ms)
            overhead = max(overhead, fitted["overhead_ms"])
        t += overhead
        out.append(1000.0 / t if t > 0 else None)
    return out


def summarize(recs, values):
    """Absolute percentage errors of predicted rate against measured rate."""
    errs = [(v / rec["measured"] - 1) * 100 for rec, v in zip(recs, values) if v is not None]
    if not errs:
        return dict(n=0)
    abs_err = sorted(abs(e) for e in errs)
    p90 = abs_err[min(len(abs_err) - 1, math.ceil(0.9 * len(abs_err)) - 1)]
    return dict(n=len(errs), mdape_pct=round(statistics.median(abs_err), 2),
                mape_pct=round(sum(abs_err) / len(abs_err), 2), p90_ape_pct=round(p90, 2),
                bias_pct=round(statistics.median(errs), 2),
                within_10_pct=round(100 * sum(e <= 10 for e in abs_err) / len(abs_err), 1),
                within_20_pct=round(100 * sum(e <= 20 for e in abs_err) / len(abs_err), 1))


def version_hash():
    digest = hashlib.sha256()
    for name in VERSION_FILES:
        digest.update((ROOT / name).read_bytes())
    for name in ("rental", "local"):
        folder = ROOT / "benchmarks" / name
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file():
                    digest.update(path.name.encode("utf-8"))
                    digest.update(path.read_bytes())
    return digest.hexdigest()


def percent(pred, measured):
    return (pred / measured - 1) * 100


def confidence_classes(profiles, params):
    """Evidence class per catalog profile: measured (>=5 rows), sparse (1-4), alias, uncalibrated."""
    out = {}
    for device in profiles:
        if device in params["devices"]:
            rows = params["devices"][device]["train_rows"]
            out[device] = {"class": "measured" if rows >= 5 else "sparse", "train_rows": rows}
        elif device in params.get("aliases", {}):
            source = params["aliases"][device]
            out[device] = {"class": "alias", "via": source, "train_rows": params["devices"][source]["train_rows"]}
        else:
            out[device] = {"class": "uncalibrated", "train_rows": 0}
    return out


def _scenario_patches(params):
    """Profile patches for the planner decision-sensitivity run (None = keep 55% default, no overhead)."""
    conf = params["confidence"]
    direct = {d: {"cal_r": fit["r"], "cal_overhead_ms": fit["overhead_ms"]} for d, fit in params["devices"].items()}
    aliases = params.get("aliases", {})

    def with_aliases(values):
        out = dict(values)
        for alias, source in aliases.items():
            out[alias] = values.get(source)
        return out

    adopted = with_aliases(direct)
    slower, faster = {}, {}
    for device, fit in params["devices"].items():
        if conf[device]["class"] == "sparse":
            slower[device] = {"cal_r": min(1.0, fit["r"] * 0.85), "cal_overhead_ms": fit["overhead_ms"] * 1.15}
            faster[device] = {"cal_r": min(1.0, fit["r"] * 1.15), "cal_overhead_ms": fit["overhead_ms"] * 0.85}
        else:
            slower[device] = faster[device] = direct[device]
    weak_default = {d: (None if conf[d]["class"] == "sparse" else v) for d, v in direct.items()}
    return {"adopted": adopted, "sparse_slower": with_aliases(slower),
            "sparse_faster": with_aliases(faster), "weak_cards_default": with_aliases(weak_default)}


def run_sensitivity(params):
    """Re-run the planner's default question under the adopted fit and three perturbations of weak evidence."""
    scenarios = [{"name": name, "patch": patch} for name, patch in _scenario_patches(params).items()]
    payload = json.dumps({"scenarios": scenarios, "reserve":params["reserve_gb"]})
    result = subprocess.run(["node", "calibrate_sensitivity.js"], cwd=ROOT, input=payload,
                            capture_output=True, text=True, check=True, encoding="utf-8")
    raw = json.loads(result.stdout)
    out = {}
    adopted_top = adopted_target = None
    for item in raw:
        top = item["top"]
        hit = item["targetHit"]
        if item["name"] == "adopted":
            adopted_top = top["cards"] if top else None
            adopted_target = (hit["cards"], hit["cost"]) if hit else None
        out[item["name"]] = {
            "top": top, "leaders": item["leaders"], "target_hit": hit, "ladder": item["ladder"],
            "top_changed": (top["cards"] if top else None) != adopted_top,
            "target_changed": ((hit["cards"], hit["cost"]) if hit else None) != adopted_target}
    return {"question": "Planner default: Llama 3.3 70B Q4_K_M, 4096 context, $2,500 budget / $350 platform, "
                        "4 slots, 16 GB RAM, 5 tok/s target, realistic mode; value ladder explored to $4,000",
            "scenarios": out}


def unseen_device_error(records, baseline, params, profiles):
    """What the error would be on each card if it had no training rows (planner default only)."""
    by = defaultdict(list)
    for rec, res in zip(records, baseline):
        if rec["split"] == "train" and res["fit"] and len(rec["cards"]) == 1:
            by[rec["device"]].append((rec, res))
    per_device = {}
    for device in sorted(by):
        if device not in params["devices"]:
            continue
        errs = sorted(abs(res["rate"] / rec["measured"] - 1) * 100 for rec, res in by[device])
        n = len(errs)
        median = errs[n // 2] if n % 2 else (errs[n // 2 - 1] + errs[n // 2]) / 2
        per_device[device] = {"rows": n, "default_mdape_pct": round(median, 2)}
    covered = set(params["devices"]) | set(params.get("aliases", {}))
    return {"per_device": per_device,
            "median_mdape_pct": round(statistics.median(v["default_mdape_pct"] for v in per_device.values()), 2),
            "uncovered_profiles": sorted(set(profiles) - covered)}


def write_html(params, metrics, rows, version):
    def table(head, body):
        return ("<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table>")

    def num(x, digits=2):
        return "—" if x is None else f"{x:.{digits}f}"

    train_err_by_device = defaultdict(list)
    for r in rows:
        if r["split"] == "train" and r["overhead_err"] is not None:
            train_err_by_device[r["device"]].append(abs(r["overhead_err"]))
    param_rows = []
    for device, p in sorted(params["devices"].items()):
        profile = load_profiles()[device]
        errs = train_err_by_device.get(device, [])
        err_text = f"{statistics.median(errs):.1f}%" if errs else "—"
        param_rows.append([device, profile["memory_gbps"], f"{EFF}%", f"{100 * p['r']:.1f}%",
                           num(p["overhead_ms"], 3), p["train_rows"], err_text])

    metric_rows = []
    for split, title in SPLIT_TITLES.items():
        for method, label in [("baseline", "Planner default (55%)"), ("efficiency", "Learned efficiency"),
                              ("overhead", "Learned efficiency + overhead")]:
            m = metrics["by_split"][split][method]
            if not m["n"]:
                continue
            metric_rows.append([html.escape(title), label, m["n"], num(m["mdape_pct"], 1), num(m["mape_pct"], 1),
                                num(m["p90_ape_pct"], 1), f"{m['bias_pct']:+.1f}", f"{m['within_10_pct']:.0f}%"])
    fit_rows = [[html.escape(split), metrics["not_fitting"][split] or 0] for split in SPLIT_TITLES]

    conf = params["confidence"]
    by_class = {name: sorted(d for d, c in conf.items() if c["class"] == name)
                for name in ("measured", "sparse", "alias", "uncalibrated")}
    evidence_rows = [
        ["measured (5 or more training rows)", ", ".join(f"{d} ({conf[d]['train_rows']})" for d in by_class["measured"])],
        ["sparse (1 to 4 rows)", ", ".join(f"{d} ({conf[d]['train_rows']})" for d in by_class["sparse"])],
        ["alias (inherits a sibling's fit)", ", ".join(f"{d} &larr; {conf[d]['via']}" for d in by_class["alias"])],
        ["uncalibrated (55% default, no overhead)", ", ".join(by_class["uncalibrated"])],
    ]
    scenario_labels = {
        "adopted": "Adopted fit", "sparse_slower": "Sparse cards 15% slower (bandwidth -15%, overhead +15%)",
        "sparse_faster": "Sparse cards 15% faster (bandwidth +15%, overhead -15%)",
        "weak_cards_default": "Sparse, alias and uncalibrated cards reset to the 55% default"}
    sens_rows = []
    for name, s in metrics["sensitivity"]["scenarios"].items():
        top, hit = s["top"], s["target_hit"]
        top_text = (f"{' + '.join(top['cards'])} · ${top['cost']} · {top['rate']:.2f} tok/s" if top else "no fit")
        hit_text = (f"{' + '.join(hit['cards'])} · ${hit['cost']} · {hit['rate']:.2f} tok/s" if hit
                    else "none within the explored range")
        changed = f"top {'yes' if s['top_changed'] else 'no'} · target {'yes' if s['target_changed'] else 'no'}"
        sens_rows.append([html.escape(scenario_labels.get(name, name)), html.escape(top_text),
                          html.escape(hit_text), changed])

    rental_pf = metrics["prefill"].get("rental", {})
    rental_prefill_text = ""
    if rental_pf.get("n"):
        rental_prefill_text = (
            f" First-party rental prefill ({rental_pf['n']} rows, always held out): median absolute error "
            f"{rental_pf['mdape_pct']}% — "
            + html.escape("; ".join(f"{r['device']} {r['model']} {r['quant']} P={r['prompt_tokens']}: "
                                    f"predicted {r['predicted']} vs measured {r['measured']} ({r['error_pct']:+.1f}%)"
                                    for r in rental_pf["rows"])) + ".")
    detail = []
    for r in rows:
        if r["split"] == "train":
            continue
        detail.append([html.escape(r["device"]), html.escape(r["model"]), html.escape(r["quant"]), r["depth"],
                       num(r["measured"], 1), num(r["baseline"], 1), num(r["efficiency"], 1), num(r["overhead"], 1),
                       "—" if r["baseline_err"] is None else f"{r['baseline_err']:+.1f}%",
                       "—" if r["overhead_err"] is None else f"{r['overhead_err']:+.1f}%",
                       "yes" if r["sim_fit"] else "NO FIT"])

    placements = [[html.escape(r["device"]), html.escape(r["model"]),r["layout"],html.escape(r["replay_layers"]),
                   num(r["measured"]),num(r["overhead"]),html.escape(r["adaptive_layers"]),num(r["adaptive"])]
                  for r in rows if r["layout"] != "single"]
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Hardware calibration</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;margin:32px auto;max-width:1180px;padding:0 18px;color:#1b2330;background:#f6f7f9}}
h1{{font-size:26px;margin-bottom:4px}} h2{{font-size:18px;margin-top:32px}}
p,li{{max-width:900px}} .muted{{color:#5d6b7c}} .card{{background:#fff;border:1px solid #dde2e8;border-radius:10px;padding:16px 20px;margin:14px 0}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}}
th,td{{border-bottom:1px solid #e4e8ec;padding:5px 8px;text-align:left;vertical-align:top}}
th{{background:#f0f3f6;font-weight:600}} .num{{font-variant-numeric:tabular-nums}}
code{{background:#eef1f4;padding:1px 5px;border-radius:4px}} .good{{color:#1a6b3c}} .bad{{color:#9a2a2a}}
</style></head><body>
<h1>Hardware calibration of the workstation planner</h1>
<p class="muted">Generated by <code>calibrate.py</code> · bundle {version[:12]} · {metrics["date"]}</p>
<div class="card">
<p><b>What was tested.</b> The planner's decode formula was run through the bundled simulator
(<code>GPU Lab.html</code> via <code>calibrate_predict.js</code>) on {metrics["total_rows"]} public GPU
measurements of dense models: {metrics["counts"]["single"]} single-card rows from Local LLM Advisor
(llama.cpp, 11 RTX cards, 8 models, Q4_K_M / Q6_K / Q8_0 quants, context depths 0–131072), {metrics["counts"]["multigpu"]}
dual RTX 3090 rows from the same source, {metrics["counts"]["agile"]} rows from an Agile Software P40 / V100-32
table, {metrics["counts"]["agilemodels"]} rows from Agile's Tesla model benchmarks (Bielik 11B, PLLuM 12B,
Llama 3.1 8B on P40, P100, V100-16 and V100-32), {metrics["counts"]["specpicks"]} rows from the SpecPicks will-it-run matrix (CC BY 4.0; RTX 4080, RTX 3060 Ti and Arc B580; aggregated community/Ollama medians, context not stated), {metrics["counts"]["issue"]} single-card
controls from llama.cpp issue #28863 (RX 7900 XTX, ROCm, Qwen3.8 27B Q4_K_XL and Qwen2.5 7B Q8_0, llama-bench with five repeats), {metrics["counts"]["p100"]} rows from the gavinbrow P100 llama.cpp benchmark study (CC BY 4.0; 6 one-card rows train, 7 two-card layer-split rows held out), {metrics["counts"]["v100guide"]} V100 32GB llama-bench rows from the legacy-gpu-llm-notes buyers guide, {metrics["counts"]["syclscore"]} llama-bench rows from the llama.cpp SYCL discussion #23313 (Arc A770, B570, B580), {metrics["counts"]["extra"]} community llama-bench rows (RX 7900 XT Qwen3 14B, RX 9070 XT Llama 3.2 3B, each on ROCm and Vulkan), {metrics["counts"]["tokatlas"]} Token Atlas community records (Arc A750 SYCL x2, RTX 3070 CUDA from discussion #10879 comments), {metrics["counts"]["rigbench"]} RigBench dataset (CC BY 4.0) row (RTX 4080 CUDA, Llama 2 7B Q4_0 from the CUDA scoreboard), {metrics["counts"].get("rental", 0)} first-party rental rows (llama-bench, held out), {metrics["counts"].get("hetero", 0)} heterogeneous-pair public row (RTX 3060 + Arc A770 Vulkan default split, issue #27137, held out), {metrics["counts"]["scoreboard"]} rows from the llama.cpp CUDA scoreboard (Llama 2 7B Q4_0), and
{metrics["counts"]["vulkanrocm"]} rows from the llama.cpp Vulkan (#10879) and ROCm (#15021) scoreboards for the same
Llama 2 7B Q4_0 model: AMD Radeon, Instinct and Intel Arc cards plus two older NVIDIA cards. Where a Radeon, Instinct
or Intel card has measurements on both backends, the row matching the backend declared in <code>profiles.csv</code> trains
and the other backend's row is held out. The earlier diunox Arc A770 SYCL server rows were removed: their client-side
end-to-end tok/s includes prompt time and is not decode-equivalent with llama-bench tg (A770 SYCL llama-bench Llama 2 7B
Q4_0 is 73.7 tok/s, the server table had Mistral 7B at 25.6). Mixture-of-experts models and cards absent from
<code>profiles.csv</code> were left out. The RTX 4090 rows from Local LLM Advisor were added on 2026-12-17 after a
missing hardware-id mapping had silently dropped them.</p>
<p><b>How it learned.</b> Training rows are the {params["train_rows"]} short-context (depth 0) single-card rows:
{metrics["train_sources"].get("LocalLLMAdvisor single", 0)} Local LLM Advisor rows, the two single-card P40 and V100-32 rows,
{metrics["train_sources"].get("llama.cpp #15013 scoreboard", 0)} llama.cpp CUDA scoreboard rows,
{metrics["train_sources"].get("llama.cpp Vulkan/ROCm scoreboard", 0)} Vulkan/ROCm scoreboard rows,
{metrics["train_sources"].get("Agile Tesla models", 0)} Agile Tesla model rows,
{metrics["train_sources"].get("SpecPicks matrix", 0)} SpecPicks matrix rows, {metrics["train_sources"].get("llama.cpp issue solo", 0)} llama.cpp
issue single-card rows (RX 7900 XTX), {metrics["train_sources"].get("P100 llm-benchmarks (gavinbrow)", 0)} one-card P100 rows,
{metrics["train_sources"].get("V100 32GB llama-bench (brooks guide)", 0)} V100 32GB guide rows, {metrics["train_sources"].get("SYCL scoreboard #23313", 0)} SYCL scoreboard rows
(Arc A770/B570/B580), {metrics["train_sources"].get("llama.cpp community tables", 0)} community table rows (RX 7900 XT, RX 9070 XT),
{metrics["train_sources"].get("Token Atlas records", 0)} Token Atlas records (Arc A750 SYCL, RTX 3070 CUDA) and
{metrics["train_sources"].get("RigBench dataset (CC BY 4.0)", 0)} RigBench row (RTX 4080 CUDA).
Fitted on those rows only: an <i>effective bandwidth fraction</i> per GPU (replacing the planner's global 55% assumption) and a non-negative
<i>fixed overhead</i> in milliseconds per generated token per request. Every deeper-context row, every dual-RTX-3090 row,
every dual P40/V100 row, every dual-P100 row, the other-backend measurement of a dual-measured card and the held-out
model/quantisation rows (P100 PLLuM, P40 Bielik Q5_K_M, V100-32 Bielik Q5_K_M) were kept out of fitting.</p>
<p><b>Capacity calibration.</b> Two capacity rules were corrected from the same measurements. Vendor VRAM labels are
binary GiB while weights and KV are decimal GB, so the planner now multiplies profile VRAM by 1.073741824 before testing
a fit. The per-GPU reserve became {params["reserve_gb"]:.2f} GB: the largest quarter-GB value that still lets every training
run fit. The tightest training case, {html.escape(metrics["capacity"]["tightest"]["device"])}
{html.escape(metrics["capacity"]["tightest"]["model"])} {html.escape(metrics["capacity"]["tightest"]["quant"])} at depth
{metrics["capacity"]["tightest"]["depth"]}, ran with {metrics["capacity"]["tightest"]["slack_per_card_gb"]} GB free below
the card's vendor capacity. Held-out fit failures are counted separately and excluded from speed errors.</p>
<p><b>Result on held-out rows.</b> Median absolute error on deeper context falls from
{metrics["by_split"]["holdout_depth"]["baseline"]["mdape_pct"]}% (planner default) to
{metrics["by_split"]["holdout_depth"]["efficiency"]["mdape_pct"]}% (learned efficiency) and
{metrics["by_split"]["holdout_depth"]["overhead"]["mdape_pct"]}% (with overhead). On the held-out dual-card rows:
{metrics["by_split"]["holdout_multigpu"]["baseline"]["mdape_pct"]}% / {metrics["by_split"]["holdout_multigpu"]["efficiency"]["mdape_pct"]}% /
{metrics["by_split"]["holdout_multigpu"]["overhead"]["mdape_pct"]}% for dual RTX 3090 and
{metrics["by_split"]["holdout_external"]["baseline"]["mdape_pct"]}% / {metrics["by_split"]["holdout_external"]["efficiency"]["mdape_pct"]}% /
{metrics["by_split"]["holdout_external"]["overhead"]["mdape_pct"]}% for dual P40 / dual V100 (default / efficiency / overhead).</p>
</div>
<h2>Multi-GPU replay and scheduler proposals</h2>
<p>We score the measured split ratio when supplied. Otherwise we approximate the default split by usable layer capacity.
All listed cards must participate. Adaptive rates are separate, unverified predictions. A different placement needs a new measurement.
The RTX 3060 + A770 result is one Vulkan observation. The lab uses a staged transfer approximation.</p>
<div class="card">{table(["Cards","Model","Replay","Replay layers","Observed","Fit t/s","Proposed layers","Proposed t/s"],placements)}</div>
<p><a href="mixed_experiment.html">Additional community mixed GPU experiment</a></p>
<h2>Accuracy by set</h2>
{table(["Set", "Method", "Rows", "Median abs error", "Mean abs error", "P90 abs error", "Median bias", "Within 10%"], metric_rows)}
<p class="muted">Errors compare predicted tokens/s with measured tokens/s; positive bias means the prediction is faster
than the measurement. Sets with no simulator fit are counted separately: {html.escape(", ".join(f"{k}: {v}" for k, v in metrics["not_fitting"].items() if v)) or "none"}.
Held-out deeper-context error by quantisation: {html.escape(", ".join(f"{q} {v['mdape_pct']}% median over {v['n']} rows" for q, v in metrics["quant_check"].items()))} — Q4_K_M and Q8_0 sit at the same error level, so no separate quantisation term is fitted.</p>
<h2>Learned corrections</h2>
{table(["GPU", "Nominal GB/s", "Planner assumed", "Learned effective bandwidth", "Learned overhead ms/token", "Train rows", "Train median abs error"], param_rows)}
<p class="muted">Effective bandwidth is the fraction of the nominal figure actually moved per token at the fitted slope;
it is not a vendor specification. A card with no rows of its own inherits a fitted sibling with the same vendor,
architecture and nominal bandwidth ({html.escape(", ".join(f"{k} ← {v}" for k, v in params["aliases"].items())) or "none here"});
all other cards keep the planner's 55% default and no overhead.</p>
<h2>Prompt processing (prefill, time to first token)</h2>
<p class="muted">Prompt processing FLOPs are approximated as 2 x params x P + 4 x layers x hidden x P^2 for P prompt tokens
and divided by an effective TFLOPS per GPU fitted on {metrics["prefill"]["train_rows"]} depth-0 pp512 training rows
(Q4_K_M Local LLM Advisor rows plus the scoreboard rows); {metrics["prefill"]["devices"]} GPUs have a fit. A per-GPU size term
(effective TFLOPS scales as (params/7)^-size_beta) is fitted only for a GPU with at least 5 pp512 rows over 4 or more model sizes
spanning 2x or more and a log-log decline of at least 0.10: {html.escape(", ".join(f"{k} size_beta {v}" for k, v in metrics["prefill"]["size_beta_devices"].items())) or "none"}; other GPUs keep size_beta 0.
A global prompt-length decay alpha = {metrics["prefill"]["length_alpha"]} (effective TFLOPS scales as max(1, P/512)^-alpha) is fitted on
{metrics["prefill"]["length_fit_rows"]} P100 Qwen3.8-27B rows (pp512 vs pp2048, <code>p100_prefill_fit.csv</code>). Held-out check on
{metrics["prefill"]["holdout_quant"]["n"]} non-Q4_K_M (Q8_0 / Q6_K) pp512 rows: median absolute error
{metrics["prefill"]["holdout_quant"]["mdape_pct"]}% (mean {metrics["prefill"]["holdout_quant"]["mape_pct"]}%, worst
{metrics["prefill"]["holdout_quant"]["max_ape_pct"]}%). The Agile two-card P40 Llama 3.3 70B pp512 measurement (101.3 tok/s)
was not used for the fit; the fitted P40 TFLOPS predicts {metrics["prefill"]["p40_two_card_70b_pp512_predicted"]} tok/s for it.
Long-prompt holdout (P40, Bielik 11B Q4_K_M, never used at these lengths): {html.escape("; ".join(f"P={r['prompt_tokens']}: predicted {r['predicted']} vs measured {r['measured']:.1f} tok/s ({r['error_pct']:+.1f}%)" for r in metrics["prefill"]["long_prompt"]["rows"]))}; median absolute error {metrics["prefill"]["long_prompt"]["mdape_pct"]}%.
A second-architecture long-prompt holdout (P100, six one-card rows at 2048 prompt tokens from 9B to 27B models): {html.escape("; ".join(f"{r['model']} {r['quant']}: {r['predicted']} vs {r['measured']:.1f} ({r['error_pct']:+.1f}%)" for r in metrics["prefill"]["long_prompt_p100"]["rows"]))}; median absolute error {metrics["prefill"]["long_prompt_p100"]["mdape_pct"]}% (range {metrics["prefill"]["long_prompt_p100"]["min_error_pct"]:+.1f}% to {metrics["prefill"]["long_prompt_p100"]["max_error_pct"]:+.1f}%).{rental_prefill_text} With the size and length terms the P100 2K holdout is much better (small models now under-predicted, large models near zero), while the P40 sweep shifts from over- to under-prediction of similar size; both remain checked only on a few rows, so long-prompt prefill is still approximate.
The planner shows estimated prefill rate and time to first token at the chosen prompt length; rows with CPU layers add a synthetic 0.5 effective TFLOPS CPU prompt term, not a measurement.</p>
<h2>Evidence behind each card</h2>
{table(["Evidence class", "Catalog profiles"], evidence_rows)}
<p class="muted">The planner labels every card and every ranked build with the weakest evidence class it uses
(<code>measured</code> &gt; <code>sparse</code> &gt; <code>alias</code> &gt; <code>uncalibrated</code>).
Classes are stored in <code>calibration.json</code> and shown beside results in the planner.</p>
<h2>Decision sensitivity: the default planner question</h2>
<p class="muted">{html.escape(metrics["sensitivity"]["question"])}. Each row re-runs the planner search and the value ladder
with the profile parameters changed as described.</p>
{table(["Scenario", "Fastest inside the $2,500 budget", "Cheapest build reaching 5 tok/s (explored to $4,000)", "Changed vs adopted?"], sens_rows)}
<h2>Backend matters: held-out other-backend rows</h2>
<p class="muted">Seven cards were measured on both Vulkan and ROCm. The fit uses the backend declared in
<code>profiles.csv</code>; the other backend's measurement is held out. Adopted fit median absolute error on those rows:
{metrics["by_split"]["holdout_backend"]["efficiency"]["mdape_pct"]}% (planner default:
{metrics["by_split"]["holdout_backend"]["baseline"]["mdape_pct"]}%). The fitted model helps on average but individual
rows differ by up to {html.escape(str(round(max(abs(r["overhead_err"]) for r in rows if r["split"] == "holdout_backend" and r["overhead_err"] is not None), 1)))}%:
switching backend can change token generation by a similar amount to switching GPU. Treat cross-backend predictions
for AMD cards as approximate; the measured backend for every row is recorded in
<code>benchmarks/llamacpp_vulkan_rocm_scoreboard.csv</code>.</p>
<h2>What an unseen card would cost</h2>
<p class="muted">If a GPU had no training rows and fell back to the planner default (55%, no overhead), its median
absolute error on its own training measurements would be {metrics["unseen_device"]["median_mdape_pct"]}% across the
{len(metrics["unseen_device"]["per_device"])} GPUs that do have rows; per GPU:
{html.escape(", ".join(f"{k} {v['default_mdape_pct']:.1f}%" for k, v in metrics["unseen_device"]["per_device"].items()))}.
Profiles with no benchmark rows at all: {html.escape(", ".join(metrics["unseen_device"]["uncovered_profiles"]))}.</p>
<h2>Held-out rows, one by one</h2>
<div class="card">{table(["Device", "Model", "Quant", "Depth", "Measured t/s", "Default", "Efficiency", "Overhead", "Default error", "Overhead error", "Sim fit"], detail)}</div>
<h2>Limits</h2>
<ul>
<li>Single runs on rented hosts; different CPUs, drivers and thermal states. Only the four agile rows report no variance at all.</li>
<li>The simulator is dense and single-stream. Mixture-of-experts decode reads only active experts, which this model does not represent, so those rows were excluded rather than fitted.</li>
<li>{sum(1 for c in conf.values() if c["class"] == "sparse")} of the {len(params["devices"])} fitted profiles have one to four training rows, mostly from one or two small models (the Llama 2 7B Q4_0 scoreboards, the Agile Bielik/PLLuM rows, the SYCL scoreboard, the Token Atlas records and the RX 7900 XTX issue rows): every AMD and Intel card is in that group, so their efficiency for 7B-27B models is less certain than the measured cards with five or more rows.</li>
<li>Measured backends do not always match the compatibility label in <code>profiles.csv</code>: Arc A770/B570/B580 train on SYCL rows, A750 on Token Atlas SYCL rows and RTX 3070 on the Token Atlas CUDA row, while RTX 3060 Ti has only Vulkan rows and MI50-32 uses ROCm while labelled Legacy; AMD Radeon rows follow the declared backend where it exists (HIP for RX 7800/7900/9070, Vulkan for RX 6600-6900 and 7600; RX 6600 XT and the held-out RTX 3070 Vulkan row use FA-off rows).</li>
<li>KV growth of models with mixed attention comes from their Hugging Face configs: full-attention layers use global head dimensions where given (Gemma 4), sliding-attention layers stop at their window, and the fixed state of Qwen linear-attention layers is ignored. Those deeper-context rows are held out, so the residual error includes that approximation.</li>
<li>The {params["reserve_gb"]:.2f} GB reserve is estimated using only positive training examples; cards also driving a display or holding a larger compute buffer need more, so treat it as a fit check rather than an out-of-memory guarantee.</li>
<li>The learned values are written to <code>calibration.json</code> and <code>research.sqlite</code>, and <code>build_lab.py</code> injects them into <code>GPU Lab.html</code> so the planner uses them. Re-run both scripts after changing data or code.</li>
</ul>
<p class="muted">Data: Local LLM Advisor (localllmadvisor.com), CC BY 4.0. Other sources and transcription notes: <code>benchmarks/SOURCES.md</code>.
Reproduce: <code>python build_lab.py</code>, then <code>python calibrate.py</code>.</p>
</body></html>"""
    (ROOT / "calibration.html").write_text(body, encoding="utf-8")


def main():
    profiles = load_profiles()
    records, extra_models = build_records()
    reserve, tightest, _slacks = learn_capacity(records, profiles)
    tight_record = next(r for r in records if r["id"] == tightest["id"])
    baseline = run_simulator(records, extra_models, reserve=reserve)
    params = fit(baseline, records, profiles)
    prefill_params, prefill_metrics = fit_prefill(records)
    params["prefill"] = prefill_params
    params["confidence"] = confidence_classes(profiles, params)
    params["reserve_gb"] = reserve
    params["capacity"] = {
        "reserve_gb": reserve, "vram_read_as_gib": True,
        "tightest": {"id": tightest["id"], "device": tight_record["device"], "model": tight_record["model"],
                     "quant": tight_record["quant"], "depth": tight_record["depth"],
                     "slack_per_card_gb": round(tightest["slack_per_card_gb"], 3),
                     "vram_gb": round(tightest["vram_gb"], 3), "occupied_gb": round(tightest["occupied_gb"], 3)}}
    efficiency = run_simulator(records, extra_models, lambda device: device_params(params, device)["r"],
                               reserve=reserve)
    replay = run_simulator(records, extra_models, reserve=reserve, params=params)
    adaptive = run_simulator(records, extra_models, reserve=reserve, params=params, adaptive=True)
    overhead = [r.get("rate") for r in replay]
    def placement(result):
        return " / ".join(f"{p['id']} x{p['n']}" for p in result.get("parts", []))

    unseen = unseen_device_error(records, baseline, params, profiles)
    sensitivity = run_sensitivity(params)

    cols = {"baseline": [], "efficiency": [], "overhead": []}
    rows = []
    for rec, base, eff_res, over, fixed, proposed in zip(records, baseline, efficiency, overhead, replay, adaptive, strict=True):
        base_rate = base["rate"] if base["fit"] else None
        eff_rate = eff_res["rate"] if eff_res["fit"] else None
        over_rate = over if base["fit"] else None
        assert (base_rate is None) == (over_rate is None)
        cols["baseline"].append(base_rate)
        cols["efficiency"].append(eff_rate)
        cols["overhead"].append(over_rate)
        assert placement(base) == placement(fixed) == placement(eff_res)
        rows.append(dict(
            replay_layers=placement(fixed), adaptive_layers=placement(proposed), adaptive=proposed.get("rate"),
            layout="explicit ratio" if rec.get("shares") else "capacity proxy" if len(rec["cards"])>1 else "single",
            id=rec["id"], split=rec["split"], source=rec["source"], device=rec["device"], model=rec["model"],
            quant=rec["quant"], depth=rec["depth"], context=rec["context"], measured=rec["measured"],
            sim_fit=base["fit"], baseline=base_rate, efficiency=eff_rate, overhead=over_rate,
            baseline_err=None if base_rate is None else percent(base_rate, rec["measured"]),
            efficiency_err=None if eff_rate is None else percent(eff_rate, rec["measured"]),
            overhead_err=None if over_rate is None else percent(over_rate, rec["measured"]),
            weights_gb=round(base["w"]["weights"], 3) if base["fit"] else None,
            kv_gb=round(base["w"]["cache"], 3) if base["fit"] else None,
            sim_ms=None if base_rate is None else round(base["time"], 3)))

    by_split = {}
    for split in SPLIT_TITLES:
        idx = [i for i, r in enumerate(records) if r["split"] == split]
        by_split[split] = {method: summarize([records[i] for i in idx], [cols[method][i] for i in idx])
                           for method in cols}
    not_fitting = {split: sum(1 for r in rows if r["split"] == split and not r["sim_fit"]) for split in SPLIT_TITLES}
    quant_groups = defaultdict(list)
    for r in rows:
        if r["split"] == "holdout_depth" and r["overhead_err"] is not None:
            quant_groups[r["quant"]].append(abs(r["overhead_err"]))
    quant_check = {q: {"n": len(v), "mdape_pct": round(statistics.median(v), 2)}
                   for q, v in sorted(quant_groups.items())}
    today = datetime.date.today().isoformat()
    metrics = dict(date=today, total_rows=len(records), quant_check=quant_check,
                   counts=dict(single=sum(1 for r in records if r["source"] == "LocalLLMAdvisor single"),
                               multigpu=sum(1 for r in records if r["source"] == "LocalLLMAdvisor dual 3090"),
                               agile=sum(1 for r in records if r["source"] == "Agile Software blog"),
                               scoreboard=sum(1 for r in records if r["source"] == "llama.cpp #15013 scoreboard"),
                               vulkanrocm=sum(1 for r in records
                                              if r["source"] == "llama.cpp Vulkan/ROCm scoreboard"),
                               agilemodels=sum(1 for r in records if r["source"] == "Agile Tesla models"),
                               specpicks=sum(1 for r in records if r["source"] == "SpecPicks matrix"),
                               issue=sum(1 for r in records if r["source"] == "llama.cpp issue solo"),
                               p100=sum(1 for r in records if r["source"] == "P100 llm-benchmarks (gavinbrow)"),
                               v100guide=sum(1 for r in records if r["source"] == "V100 32GB llama-bench (brooks guide)"),
                               syclscore=sum(1 for r in records if r["source"] == "SYCL scoreboard #23313"),
                               extra=sum(1 for r in records if r["source"] == "llama.cpp community tables"),
                               tokatlas=sum(1 for r in records if r["source"] == "Token Atlas records"),
                               rigbench=sum(1 for r in records if r["source"] == "RigBench dataset (CC BY 4.0)"),
                               rental=sum(1 for r in records if r["split"] == "holdout_rental"),
                               hetero=sum(1 for r in records if r["split"] == "holdout_hetero")),
                   by_split=by_split, not_fitting=not_fitting, unseen_device=unseen,
                   capacity=params["capacity"], sensitivity=sensitivity, prefill=prefill_metrics,
                   train_sources=dict(Counter(r["source"] for r in records if r["split"] == "train")))
    version = version_hash()
    params_out = dict(version=version, generated=today, params=params, metrics=metrics)

    # Row-level CSV.
    fields = ["id", "split", "source", "device", "model", "quant", "depth", "context", "weights_gb", "kv_gb",
              "sim_ms", "sim_fit", "measured", "baseline", "efficiency", "overhead",
              "baseline_err", "efficiency_err", "overhead_err", "layout", "replay_layers", "adaptive_layers", "adaptive"]
    with (ROOT / "calibration.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in fields})

    (ROOT / "calibration.json").write_text(json.dumps(params_out, indent=2), encoding="utf-8")
    write_html(params, metrics, rows, version)

    db = sqlite3.connect(ROOT / "research.sqlite")
    try:
        db.execute("""create table if not exists calibration_fits(
            version text, train_rows integer, params text, metrics text)""")
        params_json, metrics_json = json.dumps(params), json.dumps(metrics)
        existing = [tuple(r) for r in db.execute(
            "select train_rows, params, metrics from calibration_fits where version=? order by rowid", (version,))]
        if existing != [(params["train_rows"], params_json, metrics_json)]:
            db.execute("delete from calibration_fits where version=?", (version,))
            db.execute("insert into calibration_fits(version,train_rows,params,metrics) values(?,?,?,?)",
                       (version, params["train_rows"], params_json, metrics_json))
            db.commit()
            db.execute("vacuum")
    finally:
        db.close()
    print(f"Rows {len(records)} · bundle {version[:12]}")
    print(f"{'set':22} {'method':11} {'n':>3} {'MdAPE%':>7} {'MAPE%':>7} {'P90%':>7} {'bias%':>7} {'<=10%':>6}")
    for split, title in SPLIT_TITLES.items():
        for method in ("baseline", "efficiency", "overhead"):
            m = by_split[split][method]
            if not m.get("n"):
                continue
            print(f"{split:22} {method:11} {m['n']:3} {m['mdape_pct']:7.1f} {m['mape_pct']:7.1f} "
                  f"{m['p90_ape_pct']:7.1f} {m['bias_pct']:+7.1f} {m['within_10_pct']:5.0f}%")
        if not_fitting[split]:
            print(f"    {split}: {not_fitting[split]} rows did not fit the simulator's capacity model")
    print(f"Reserve {reserve:.2f} GB per GPU; tightest training run leaves {tightest['slack_per_card_gb']:.2f} GB "
          f"({tight_record['device']} {tight_record['model']} depth {tight_record['depth']})")
    print("Learned:", {d: (round(p["r"], 3), round(p["overhead_ms"], 3), p["train_rows"]) for d, p in params["devices"].items()})
    print("Aliases:", params["aliases"])
    print("Prefill:", prefill_metrics)
    print(f"Unseen-device default error: median {unseen['median_mdape_pct']}% across {len(unseen['per_device'])} GPUs; "
          f"worst {max(unseen['per_device'].items(), key=lambda x: x[1]['default_mdape_pct'])}; "
          f"no benchmark rows: {', '.join(unseen['uncovered_profiles'])}")


if __name__ == "__main__":
    main()
