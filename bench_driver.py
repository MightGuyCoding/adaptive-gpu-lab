"""Helpers for driving llama.cpp benchmarks."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
from typing import Any

_MODES = frozenset({"none", "layer", "tensor"})
_REQUIRED_ROW_KEYS = (
    "build_number",
    "n_gpu_layers",
    "flash_attn",
    "n_threads",
    "n_prompt",
    "n_gen",
    "n_depth",
    "devices",
    "split_mode",
    "tensor_split",
    "samples_ts",
)


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _config(c: dict[str, Any]) -> tuple[list[str], int, str, list[int], int, int]:
    if not isinstance(c, dict):
        raise ValueError("configuration must be a dict")
    try:
        layers = _as_int(c["layers"], "layers")
        mode = c["mode"]
        flash = _as_int(c["flash"], "flash")
        threads = _as_int(c["threads"], "threads")
    except KeyError as exc:
        raise ValueError(f"missing configuration key: {exc.args[0]}") from None

    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError("mode must be none, layer, or tensor")
    if flash not in (0, 1):
        raise ValueError("flash must be 0 or 1")

    raw_devices = c.get("devices", [])
    if raw_devices is None:
        raw_devices = []
    if not isinstance(raw_devices, (list, tuple)):
        raise ValueError("devices must be a list")
    devices: list[str] = []
    for device in raw_devices:
        if not isinstance(device, str) or not device:
            raise ValueError("device ids must be non-empty strings")
        devices.append(device)

    raw_split = c.get("split", [])
    if raw_split is None:
        raw_split = []
    if not isinstance(raw_split, (list, tuple)):
        raise ValueError("split must be a list")
    split = [_as_int(value, "split value") for value in raw_split]
    if threads < 1 or layers < 0 or (not devices and layers != 0):
        raise ValueError("invalid thread count or layer placement")
    if split and (len(split) != len(devices) or min(split) <= 0):
        raise ValueError("expected one positive share per GPU")
    return devices, layers, mode, split, flash, threads


def flags(c: dict[str, Any], server: bool = False) -> list[str]:
    """Return llama.cpp argv flags for a benchmark configuration."""
    devices, layers, mode, split, flash, threads = _config(c)
    sep = "," if server else "/"
    argv = [
        "-dev",
        sep.join(devices) if devices else "none",
        "-sm",
        mode,
    ]
    if split:
        argv += ["-ts", sep.join(str(value) for value in split)]
    flash_value = ("on" if flash else "off") if server else str(flash)
    argv += ["-fa", flash_value, "-ngl", str(layers), "-t", str(threads)]
    return argv


def _row_int(row: dict[str, Any], key: str) -> int:
    return _as_int(row[key], key)


def measure(
    exe: str,
    model: str,
    c: dict[str, Any],
    tokens: int,
    repeats: int,
    depth: int,
    timeout: float,
    *, env=None,
) -> dict[str, Any]:
    """Run llama-bench for one configuration and return validated speeds."""
    devices, layers, mode, split, flash, threads = _config(c)
    tokens = _as_int(tokens, "tokens")
    repeats = _as_int(repeats, "repeats")
    depth = _as_int(depth, "depth")
    if tokens < 1:
        raise ValueError("tokens must be positive")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if depth < 0:
        raise ValueError("depth must be non-negative")

    cmd = [
        str(exe),
        "-o",
        "json",
        "-m",
        str(model),
        "-p",
        "0",
        "-n",
        str(tokens),
        "-r",
        str(repeats),
        "-d",
        str(depth),
        *flags(c),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
        shell=False, env=env,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or "").lower()
        if "out of memory" in detail or "failed to allocate" in detail:
            raise RuntimeError("insufficient memory")
        if "not support" in detail or "unsupported" in detail:
            raise RuntimeError("unsupported configuration")
        raise RuntimeError(f"llama-bench failed (exit code {proc.returncode})")

    try:
        data = json.loads(proc.stdout)
    except (TypeError, ValueError):
        raise ValueError("invalid llama-bench JSON output") from None

    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("llama-bench output must be a one-element list of objects")
    row = data[0]
    if any(key not in row for key in _REQUIRED_ROW_KEYS):
        raise ValueError("llama-bench row is missing required fields")

    build = _row_int(row, "build_number")
    expected_ints = (
        ("n_gpu_layers", layers),
        ("flash_attn", flash),
        ("n_threads", threads),
        ("n_prompt", 0),
        ("n_gen", tokens),
        ("n_depth", depth),
    )
    for key, expected in expected_ints:
        if _row_int(row, key) != expected:
            raise ValueError(f"llama-bench {key} does not match request")

    expected_devices = "/".join(devices) if devices else "none"
    if row["devices"] != expected_devices:
        raise ValueError("llama-bench devices do not match request")
    if row["split_mode"] != mode:
        raise ValueError("llama-bench split_mode does not match request")

    tensor_split = row["tensor_split"]
    if not isinstance(tensor_split, str):
        raise ValueError("llama-bench tensor_split must be a string")
    if split:
        expected_split = "/".join(f"{value:.2f}" for value in split)
        if tensor_split != expected_split:
            raise ValueError("llama-bench tensor_split does not match request")

    raw_samples = row["samples_ts"]
    if not isinstance(raw_samples, list) or len(raw_samples) != repeats:
        raise ValueError("llama-bench repetition count does not match request")

    samples: list[float] = []
    for value in raw_samples:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("llama-bench sample is not numeric")
        speed = float(value)
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("llama-bench sample must be finite and positive")
        samples.append(speed)

    return {
        "samples": samples,
        "build": build,
        "median": float(statistics.median(samples)),
    }
