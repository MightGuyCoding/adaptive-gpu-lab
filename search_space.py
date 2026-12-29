"""Deterministic search-space generation for a local llama.cpp optimizer."""

import math
import re

__all__ = ["parse_devices", "candidates"]

_MAX_CANDIDATES = 32
_PARTIAL_LAYERS = (8, 16, 24, 32, 48)
_FULL_LAYERS = 99
_SPLIT_MODES = ("layer", "tensor")

_DEVICE_RE = re.compile(
    r"^[ \t]*([A-Za-z][A-Za-z0-9_.-]*)[ \t]*:[ \t]*(.+?)[ \t]*"
    r"\([ \t]*([0-9][0-9,]*)[ \t]*MiB[ \t]*,[ \t]*"
    r"([0-9][0-9,]*)[ \t]*MiB[ \t]+free[ \t]*\)",
    re.MULTILINE | re.IGNORECASE,
)


def parse_devices(text):
    """Parse GPU device log lines, keeping the first occurrence of each id."""
    if not text:
        return []
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    devices = []
    seen = set()
    for match in _DEVICE_RE.finditer(text):
        device_id = match.group(1)
        if device_id.upper().startswith("CPU"):
            continue
        if device_id in seen:
            continue
        seen.add(device_id)
        devices.append(
            {
                "id": device_id,
                "name": match.group(2).strip(),
                "total_mib": int(match.group(3).replace(",", "")),
                "free_mib": int(match.group(4).replace(",", "")),
            }
        )
    return devices


def _nonneg_number(value):
    """Return a finite non-negative number, preserving ints where possible."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if value >= 0 else 0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(number) or number < 0:
        return 0
    return number


def _is_positive_number(value):
    """Return True for finite positive real numbers, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return value > 0 and math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _prepare_devices(devices):
    """Normalize device records and remove duplicate ids, preserving order."""
    records = []
    seen = set()
    if not devices:
        return records
    for device in devices:
        if not hasattr(device, "get"):
            continue
        device_id = device.get("id")
        if device_id is None or device_id == "":
            continue
        try:
            if device_id in seen:
                continue
        except TypeError:
            continue
        seen.add(device_id)
        records.append(
            {
                "id": device_id,
                "total": _nonneg_number(device.get("total_mib", 0)),
                "free": _nonneg_number(device.get("free_mib", 0)),
            }
        )
    return records


def _make_candidate(device_ids, layers, mode, split, flash, threads):
    """Construct a candidate with exactly the required fields."""
    return {
        "devices": list(device_ids),
        "layers": int(layers),
        "mode": mode,
        "split": [int(value) for value in split],
        "flash": int(flash),
        "threads": threads,
    }


def _reduce_split(values):
    """Reduce positive integer shares by their greatest common divisor."""
    integers = [max(1, int(value)) for value in values]
    if not integers:
        return []
    divisor = 0
    for value in integers:
        divisor = math.gcd(divisor, value)
    return [value // divisor for value in integers]


def _shares_from_weights(weights):
    # Round measured speeds to hundredths using one scale for ints and floats.
    return _reduce_split([max(1, round(w * 100)) for w in weights])


def _memory_weight(record):
    """Choose the positive memory weight used for a device."""
    free_memory = record["free"]
    total_memory = record["total"]
    if _is_positive_number(free_memory):
        return free_memory
    if _is_positive_number(total_memory):
        return total_memory
    return 1


def _to_total(shares, total):
    """Scale shares into positive integers summing to at least total."""
    count = len(shares)
    if count == 0:
        return []
    total = max(int(total), count)
    total_weight = sum(float(value) for value in shares)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raw = [total / count] * count
    else:
        raw = [float(value) / total_weight * total for value in shares]

    values = [max(1, int(math.floor(value))) for value in raw]
    difference = total - sum(values)

    if difference > 0:
        fractions = [raw[index] - math.floor(raw[index]) for index in range(count)]
        order = sorted(range(count), key=lambda index: (-fractions[index], index))
        position = 0
        while difference > 0:
            values[order[position % count]] += 1
            position += 1
            difference -= 1
    elif difference < 0:
        needed = -difference
        while needed > 0:
            order = sorted(range(count), key=lambda index: (-values[index], index))
            progressed = False
            for index in order:
                if needed == 0:
                    break
                if values[index] > 1:
                    values[index] -= 1
                    needed -= 1
                    progressed = True
            if not progressed:
                break
    return values


def _neighbor_splits(base):
    """Produce nearby positive splits by shifting five percent between devices."""
    count = len(base)
    if count < 2:
        return []
    total = max(100, count)
    working = _to_total(base, total)
    step = max(1, total // 20)
    order = sorted(range(count), key=lambda index: (-working[index], index))
    first, second = order[0], order[1]

    neighbors = []
    for donor, receiver in ((first, second), (second, first)):
        amount = min(step, working[donor] - 1)
        if amount < 1:
            continue
        changed = working.copy()
        changed[donor] -= amount
        changed[receiver] += amount
        neighbors.append(_reduce_split(changed))
    return neighbors


def _multi_split_family(devices, solo_rates):
    """Build base and neighboring split families for all devices."""
    count = len(devices)
    bases = []
    seen = set()

    def add_base(values):
        split = _reduce_split(values)
        key = tuple(split)
        if key in seen:
            return False
        seen.add(key)
        bases.append(split)
        return True

    add_base([1] * count)
    add_base(_shares_from_weights([_memory_weight(record) for record in devices]))

    if solo_rates:
        rates = [solo_rates.get(record["id"]) for record in devices]
        if all(_is_positive_number(rate) for rate in rates):
            add_base(_shares_from_weights(rates))

    neighbors = []
    neighbor_seen = set(seen)
    for base in bases:
        for neighbor in _neighbor_splits(base):
            key = tuple(neighbor)
            if key not in neighbor_seen:
                neighbor_seen.add(key)
                neighbors.append(neighbor)
    return bases, neighbors


def _ordered_partial_layers(record, model_mib):
    """Order fallback layer counts, putting likely-fitting counts first."""
    free_memory = record["free"]
    if not _is_positive_number(free_memory):
        free_memory = 0
    fitting = []
    overflowing = []
    for layers in _PARTIAL_LAYERS:
        if model_mib * layers <= float(free_memory) * _FULL_LAYERS:
            fitting.append(layers)
        else:
            overflowing.append(layers)
    return sorted(fitting, reverse=True) + sorted(overflowing)


def candidates(devices, model_mib, threads, solo_rates=None):
    """Return deterministic, unique llama.cpp candidate configurations."""
    records = _prepare_devices(devices)[:_MAX_CANDIDATES - 1]
    result = [_make_candidate([], 0, "none", [], 0, threads)]
    for record in records:
        result.append(_make_candidate([record["id"]], _FULL_LAYERS, "none", [], 1, threads))

    def add_splits(splits):
        for split in splits:
            for mode in _SPLIT_MODES:
                result.append(_make_candidate(ids, _FULL_LAYERS, mode, split, 1, threads))

    ids = [r["id"] for r in records]
    neighbors = []
    if len(records) > 1:
        bases, neighbors = _multi_split_family(records, solo_rates)
        add_splits(bases)
    for record in records:
        result.append(_make_candidate([record["id"]], _FULL_LAYERS, "none", [], 0, threads))

    # Test partial placement even when the file fits: KV and scratch space also use VRAM.
    groups = []
    for record in records:
        layers = (_ordered_partial_layers(record, model_mib)
                  if model_mib + 512 > record["free"] else [8, 16])
        groups.append([_make_candidate([record["id"]], n, "none", [], 1, threads) for n in layers])
    if groups:
        from itertools import zip_longest
        rounds = list(zip_longest(*groups))
        result.extend(rounds[0])
        add_splits(neighbors)
        result.extend(c for group in rounds[1:] for c in group if c)
    return result[:_MAX_CANDIDATES]
