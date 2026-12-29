"""Screen configurations and confirm finalists in reversed rounds."""

import math
import subprocess


def _median(values):
    """Return the overflow-safe median of non-empty positive finite floats."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    low, high = ordered[middle - 1], ordered[middle]
    return low + (high - low) / 2.0


def _clean(result):
    """Validate trial output and return cleaned samples with their median."""
    if not isinstance(result, dict) or not isinstance(result.get("samples"), list):
        raise ValueError("invalid trial result")
    samples = result["samples"]
    if not samples:
        raise ValueError("empty samples")
    clean = []
    for value in samples:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("invalid sample")
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("invalid sample")
        clean.append(value)
    return clean, _median(clean)


def _measure(configs, index, stage, trial, history):
    """Run one trial, recording samples/median or only the exception class name."""
    try:
        samples, median = _clean(trial(configs[index], stage))
    except (
        ValueError,
        OverflowError,
        RuntimeError,
        OSError,
        subprocess.TimeoutExpired,
    ) as exc:
        history.append({"index": index, "stage": stage, "error": type(exc).__name__})
        return None
    history.append(
        {"index": index, "stage": stage, "samples": samples, "median": median}
    )
    return samples, median


def race(configs, trial, *, min_gain=0.03, finalists=2):
    """Screen all configs, confirm at most finalists challengers twice, and choose winner."""
    if not configs:
        raise ValueError("configs must be nonempty")
    if isinstance(finalists, bool) or not isinstance(finalists, int) or finalists < 0:
        raise ValueError("finalists must be a non-negative integer")
    if (
        isinstance(min_gain, bool)
        or not isinstance(min_gain, (int, float))
        or min_gain < 0
        or not math.isfinite(min_gain)
    ):
        raise ValueError("min_gain must be finite")
    history = []
    screen = {}
    for index in range(len(configs)):
        measured = _measure(configs, index, "screen", trial, history)
        if measured is not None:
            screen[index] = measured[1]
    if 0 not in screen:
        return {"history": history, "winner": None, "scores": []}
    challengers = sorted((i for i in screen if i != 0), key=lambda i: (-screen[i], i))
    order = [0] + challengers[:finalists]
    rounds = {}
    for stage, sequence in (("forward", order), ("reverse", order[::-1])):
        for index in sequence:
            measured = _measure(configs, index, stage, trial, history)
            if measured is not None:
                rounds[index, stage] = measured
    if not all((0, stage) in rounds for stage in ("forward", "reverse")):
        return {"history": history, "winner": None, "scores": []}
    base = {stage: rounds[0, stage][1] for stage in ("forward", "reverse")}
    scores = []
    qualified = []
    for index in order:
        if index != 0 and not all((index, s) in rounds for s in ("forward", "reverse")):
            continue
        if index == 0:
            ratios = [1.0, 1.0]
        else:
            ratios = [rounds[index, s][1] / base[s] for s in ("forward", "reverse")]
        pooled = rounds[index, "forward"][0] + rounds[index, "reverse"][0]
        scores.append({"index": index, "median": _median(pooled), "ratios": ratios})
        if index != 0 and all(ratio > 1.0 + min_gain for ratio in ratios):
            qualified.append((index, min(ratios)))
    if not qualified:
        winner = 0
    else:
        winner = min(qualified, key=lambda item: (-item[1], item[0]))[0]
    return {"history": history, "winner": winner, "scores": scores}
