"""Function shapes, variant grids, output paths and timing constants for wgpu_gemv."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import kernel_evo  # noqa: E402  (packing, reference, variant grid, roofline)

DEVICE_ID = "ARC130V"
SHAPES = ((4096, 4096), (11008, 4096), (4096, 11008))
DEFAULT_OUT = ROOT / "benchmarks" / "local" / "kernels" / "wgpu_gemv_q4_0.csv"
QUICK_OUT = ROOT / ".local_bench" / "quick" / "wgpu_gemv_q4_0.csv"
DEFAULT_OUT_Q4_K = ROOT / "benchmarks" / "local" / "kernels" / "wgpu_gemv_q4_k.csv"
QUICK_OUT_Q4_K = ROOT / ".local_bench" / "quick" / "wgpu_gemv_q4_k.csv"
SHARDS_DEFAULT_OUT = ROOT / "benchmarks" / "local" / "kernels" / "wgpu_gemv_shards_q4_0.csv"
SHARDS_QUICK_OUT = ROOT / ".local_bench" / "quick" / "wgpu_gemv_shards_q4_0.csv"
SHARDS_DEFAULT_OUT_Q4_K = ROOT / "benchmarks" / "local" / "kernels" / "wgpu_gemv_shards_q4_k.csv"
SHARDS_QUICK_OUT_Q4_K = ROOT / ".local_bench" / "quick" / "wgpu_gemv_shards_q4_k.csv"
SHARD_DIVISORS = (1, 2, 3, 6)
ROTATE_MIN_BYTES = 64 * 1024 * 1024  # rotate across K weight copies with K * bytes >= 64 MB
SPLIT_K_VALUES = (1, 2, 4, 8)
FUSED_DIVISORS = (1, 2, 3, 6)
FUSED_DEFAULT_OUT = ROOT / "benchmarks" / "local" / "kernels" / "wgpu_gemv_fused_q4_0.csv"
FUSED_QUICK_OUT = ROOT / ".local_bench" / "quick" / "wgpu_gemv_fused_q4_0.csv"
FUSED_DEFAULT_OUT_Q4_K = ROOT / "benchmarks" / "local" / "kernels" / "wgpu_gemv_fused_q4_k.csv"
FUSED_QUICK_OUT_Q4_K = ROOT / ".local_bench" / "quick" / "wgpu_gemv_fused_q4_k.csv"

# wgpu-native on this Intel Arc 130V returns raw 19.2 MHz GPU timestamp ticks rather than the
# nanosecond values the WebGPU spec promises; 1 / 19.2 MHz = 52.0833 ns per tick. Verified against
# wall clock with a long compute loop (16,671,323 ticks took ~870.0 ms).
TIMESTAMP_PERIOD_NS = 52.0833
TIMESTAMP_PERIOD_NOTE = "wgpu-native raw 19.2 MHz GPU ticks (52.0833 ns/tick), checked against wall clock"

N_WARMUP = 20
N_TIMED = 100
ERROR_TOL = 2e-2
QUICK_VARIANTS = (
    {"rows_per_block": 1, "block_size": 256, "split_k": 1, "load_bytes": 16,
     "subgroups": False, "f16_math": False},
    {"rows_per_block": 4, "block_size": 128, "split_k": 2, "load_bytes": 8,
     "subgroups": False, "f16_math": True},
)
QUICK_SHAPES = ((4096, 4096),)
QUICK_Q4_K_VARIANTS = (
    {"rows_per_block": 8, "block_size": 128, "split_k": 1, "load_bytes": 16,
     "subgroups": False, "f16_math": False, "stage_x": True},
    {"rows_per_block": 4, "block_size": 128, "split_k": 2, "load_bytes": 16,
     "subgroups": False, "f16_math": True, "stage_x": False},
)
# Q4_K_M grid: tuned Q4_0 knobs (rows/workgroup 4/8/16, workgroup 128/256, stage_x on/off,
# fp32/f16, split_k 1/2), 16-byte x loads.  stage_x requires split_k == 1 -> 36 variants.
Q4_K_ROWS = (4, 8, 16)
Q4_K_WORKGROUPS = (128, 256)
Q4_K_SPLITS = (1, 2)
Q4_K_F16 = (False, True)


def shard_shapes():
    """Return (base_rows, base_cols, shard, rows, cols) for the 12 --shards shapes."""
    out = []
    for base_rows, base_cols in SHAPES:
        for shard in SHARD_DIVISORS:
            rows = (base_rows + shard - 1) // shard
            out.append((base_rows, base_cols, shard, rows, base_cols))
    return out


def fused_shard_shape(rows, n):
    """--fused row layout: shard_rows r = ceil(rows/n) and the last shard's row count."""
    rows, n = int(rows), int(n)
    assert rows >= 1 and n >= 1
    r = (rows + n - 1) // n
    last = rows - (n - 1) * r
    assert 1 <= last <= r
    return r, last


def fused_shard_offset(shard, shard_rows):
    """Global starting row of shard s when shard s starts at row s * shard_rows."""
    return int(shard) * int(shard_rows)


def fused_shapes():
    """Return the --fused (base_rows, base_cols, n) tasks: n=1 full plus n in 2,3,6."""
    out = []
    for base_rows, base_cols in SHAPES:
        for n in FUSED_DIVISORS:
            out.append((base_rows, base_cols, n))
    return out


def copies_for(weight_bytes, min_bytes=ROTATE_MIN_BYTES):
    """Number of rotated weight copies: K * weight_bytes >= 64 MB and K >= 2."""
    weight_bytes = int(weight_bytes)
    assert weight_bytes > 0
    return max(2, (min_bytes + weight_bytes - 1) // weight_bytes)


# ---------------------------------------------------------------------------------------------
# Variant mapping (reuses kernel_evo.variants())
# ---------------------------------------------------------------------------------------------
def wgsl_variants():
    """Expand kernel_evo's Q4_0 fp32 variants with subgroup and f16 knobs.

    Returns (runnable_candidates, skipped_summary).  Q4_0 dp4a variants and all Q4_K_M variants
    from kernel_evo's grid are skipped (no int8 dot in WGSL; Q4_K_M not in this harness).
    """
    base = []
    skipped_dp4a = 0
    skipped_q4k = 0
    for v in kernel_evo.variants():
        if v["format"] != "Q4_0":
            skipped_q4k += 1
            continue
        if v["vec_dot"] != "fp32":
            skipped_dp4a += 1
            continue
        base.append(v)
    out = []
    for v in base:
        for subgroups in (False, True):
            for f16_math in (False, True):
                out.append({
                    "format": v["format"],
                    "rows_per_block": v["rows_per_block"],
                    "block_size": v["block_size"],
                    "split_k": v["split_k"],
                    "load_bytes": v["load_bytes"],
                    "vec_dot": v["vec_dot"],
                    "subgroups": subgroups,
                    "f16_math": f16_math,
                    "stage_x": False,
                })
    # Tuning grid for the short-row 11008x4096 shape: stage the x tile once per workgroup
    # (split_k=1, load_bytes=16, fp32-workgroup tile shared across all rows).  rows_per_block 16
    # with 256 threads (8 warps, two row slots per warp) measured fastest on all three shapes.
    for rows_per_block in (8, 16):
        for block_size in (128, 256):
            for f16_math in (False, True):
                out.append({
                    "format": "Q4_0",
                    "rows_per_block": rows_per_block,
                    "block_size": block_size,
                    "split_k": 1,
                    "load_bytes": 16,
                    "vec_dot": "fp32",
                    "subgroups": False,
                    "f16_math": f16_math,
                    "stage_x": True,
                })
    return out, {"dp4a_no_wgsl_int8_dot": skipped_dp4a, "q4_k_m_not_in_wgsl_harness": skipped_q4k}


def wgsl_q4_k_variants():
    """Q4_K_M variant grid started from the tuned Q4_0 knobs (36 mapped variants, <= 48)."""
    out = []
    for stage_x in (False, True):
        splits = (1,) if stage_x else Q4_K_SPLITS
        for rows_per_block in Q4_K_ROWS:
            for block_size in Q4_K_WORKGROUPS:
                for split_k in splits:
                    for f16_math in Q4_K_F16:
                        out.append({
                            "format": "Q4_K_M",
                            "rows_per_block": rows_per_block,
                            "block_size": block_size,
                            "split_k": split_k,
                            "load_bytes": 16,
                            "vec_dot": "fp32",
                            "subgroups": False,
                            "f16_math": f16_math,
                            "stage_x": stage_x,
                        })
    return out


def wgsl_shard_variants(fmt="Q4_0"):
    """Small shard-penalty grid: non-staged fp32 split-K 1/2/4/8 plus split-1 stage_x."""
    out = []

    def add(rows_per_block, block_size, split_k, stage_x):
        out.append({
            "format": fmt,
            "rows_per_block": rows_per_block,
            "block_size": block_size,
            "split_k": split_k,
            "load_bytes": 16,
            "vec_dot": "fp32",
            "subgroups": False,
            "f16_math": False,
            "stage_x": stage_x,
        })

    for rows_per_block in (4, 8, 16):
        for block_size in (128, 256):
            for split_k in (1, 2, 4, 8):
                add(rows_per_block, block_size, split_k, False)
    for rows_per_block in (8, 16):
        for block_size in (128, 256):
            add(rows_per_block, block_size, 1, True)
    return out


QUICK_SHARD_VARIANTS = (
    {"rows_per_block": 8, "block_size": 128, "split_k": 1, "load_bytes": 16,
     "subgroups": False, "f16_math": False, "stage_x": False},
    {"rows_per_block": 8, "block_size": 128, "split_k": 4, "load_bytes": 16,
     "subgroups": False, "f16_math": False, "stage_x": False},
)

FUSED_ROWS = (4, 8, 16)
FUSED_WORKGROUPS = (128, 256)


def wgsl_fused_variants(fmt="Q4_0"):
    """Small --fused grid: fp32, 16-byte loads, subsets off, split_k 1, stage_x on/off."""
    out = []
    for rows_per_block in FUSED_ROWS:
        for block_size in FUSED_WORKGROUPS:
            for stage_x in (False, True):
                out.append({
                    "format": fmt,
                    "rows_per_block": rows_per_block,
                    "block_size": block_size,
                    "split_k": 1,
                    "load_bytes": 16,
                    "vec_dot": "fp32",
                    "subgroups": False,
                    "f16_math": False,
                    "stage_x": stage_x,
                })
    return out


QUICK_FUSED_VARIANTS = (
    {"rows_per_block": 8, "block_size": 128, "stage_x": False},
    {"rows_per_block": 8, "block_size": 128, "stage_x": True},
)


def _variant_key(v):
    return (v["rows_per_block"], v["block_size"], v["split_k"], v["load_bytes"], v["subgroups"], v["f16_math"],
            bool(v.get("stage_x", False)))


def _shape_name(rows, cols):
    return f"{rows}x{cols}"


def resolve_out_path(quick, out=None, fmt="Q4_0", shards=False, fused=False):
    if out:
        return Path(out)
    if fused:
        if fmt == "Q4_K_M":
            return FUSED_QUICK_OUT_Q4_K if quick else FUSED_DEFAULT_OUT_Q4_K
        return FUSED_QUICK_OUT if quick else FUSED_DEFAULT_OUT
    if shards:
        if fmt == "Q4_K_M":
            return SHARDS_QUICK_OUT_Q4_K if quick else SHARDS_DEFAULT_OUT_Q4_K
        return SHARDS_QUICK_OUT if quick else SHARDS_DEFAULT_OUT
    if fmt == "Q4_K_M":
        return QUICK_OUT_Q4_K if quick else DEFAULT_OUT_Q4_K
    return QUICK_OUT if quick else DEFAULT_OUT
