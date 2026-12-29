"""Offline kernel-evolution loop for quantised matrix-vector decode (Phase 4).

What runs here (CPU only, no GPU):
  1. Generate matrix-vector kernel schedule variants (rows per block, block size, split-K,
     vector load width, fp32 vs dp4a dot) over Q4_0 / Q4_K_M block layouts.
  2. Check the Q4_0 tiled / split-K algorithm numerically against a float64 reference in NumPy
     (dequantisation + accumulation; not byte-exact ggml layout, but the same block arithmetic).
  3. Predict a roofline lower bound per variant/workload/GPU from profiles.csv and calibration.json
     (weight bytes / fitted bandwidth vs FLOPs / fitted TFLOPS). This is a simulation, NOT a
     measured kernel time; schedule variants share the same lower bound unless their partial-output
     traffic differs, which is the honest limit of a roofline without a GPU.
  4. Store variant definitions and roofline predictions in research.sqlite (tables kernel_variants
     and kernel_roofline) for later comparison with real timings from a rented GPU (Session C).

Real compiled/timed CUDA/Vulkan/ROCm kernels remain blocked on GPU access; see kernels/README.md.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import html
import itertools
import json
import math
import sqlite3
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
QUANT_FORMATS = {
    # format -> (weights per block, bytes per block); both are 4.5 bits/weight on disk.
    "Q4_0": (32, 18),      # fp16 scale + 16 packed nibbles
    "Q4_K_M": (256, 144),  # fp16 d, fp16 dmin, 12 scale bytes, 128 packed nibbles
}
# Representative square projections from the planner model dimensions (hidden x hidden).
SHAPES = {"7B": (3584, 3584), "32B": (5120, 5120), "70B": (8192, 8192)}
VARIANT_GRID = {
    "format": ("Q4_0", "Q4_K_M"),
    "rows_per_block": (1, 2, 4, 8),
    "block_size": (128, 256, 512),
    "split_k": (1, 2, 4),
    "load_bytes": (8, 16),
    "vec_dot": ("fp32", "dp4a"),
}


def variants():
    """All schedule variants as dictionaries; deterministic order."""
    keys = list(VARIANT_GRID)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(VARIANT_GRID[k] for k in keys))]


def quantize_q4_0(w):
    """Simulate symmetric Q4_0 quantisation: 32-weight blocks, 4-bit values, one scale per block.

    Returns integer q (rows, cols) in [-8, 7] and float32 scales (rows, cols // 32). This is a
    simplified arithmetic stand-in for ggml Q4_0 (which stores unsigned nibbles + fp16 scale).
    """
    rows, cols = w.shape
    assert cols % 32 == 0, "Q4_0 needs cols divisible by 32"
    blocks = w.reshape(rows, cols // 32, 32)
    scale = np.max(np.abs(blocks), axis=2) / 7.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    q = np.clip(np.rint(blocks / scale[..., None]), -8, 7).astype(np.int8)
    return q.reshape(rows, cols), scale


def dequant_q4_0(q, scale):
    rows, cols = q.shape
    return (q.reshape(rows, cols // 32, 32).astype(np.float32) * scale[:, :, None]).reshape(rows, cols)


def q4_0_gemv(q, scale, x, rows_per_block=1, split_k=1):
    """Tiled / split-K Q4_0 GEMV in float32; mirrors the block structure of a GPU kernel."""
    rows, cols = q.shape
    nblocks = cols // 32
    assert rows % 1 == 0 and rows_per_block >= 1 and nblocks >= split_k
    # Split the column blocks across split_k partial accumulators.
    bounds = [round(i * nblocks / split_k) * 32 for i in range(split_k + 1)]
    partial = np.zeros((rows, split_k), dtype=np.float32)
    for k in range(split_k):
        c0, c1 = bounds[k], bounds[k + 1]
        for r0 in range(0, rows, rows_per_block):
            r1 = min(rows, r0 + rows_per_block)
            w = dequant_q4_0(q[r0:r1, c0:c1], scale[r0:r1, c0 // 32:c1 // 32])
            partial[r0:r1, k] = w @ x[c0:c1].astype(np.float32)
    return partial.sum(axis=1)


def quantize_q4_k(w):
    """Quantise float32 weights into the ggml block_q4_K layout (256 weights / 144 bytes).

    block_q4_K = half d (2) + half dmin (2) + uint8 scales[12] + uint8 qs[128]. Per 256-weight
    block there are eight 32-weight sub-blocks; each has a 6-bit scale sc and 6-bit min m packed
    into scales[] (get_scale_min_k4), and a weight is d*sc*q - dmin*m with q in 0..15. The 128 qs
    bytes hold four groups of 64 weights: low nibble = first 32 weights, high nibble = next 32.
    Returns dict with d/dmin float16 arrays (rows, blocks), scales uint8 (rows, blocks, 12) and
    qs uint8 (rows, blocks, 128). Quantisation is a simple affine fit per 32-weight sub-block, not
    ggml's optimiser, but it uses the exact byte layout and dequantisation formula.
    """
    rows, cols = w.shape
    assert cols % 256 == 0, "Q4_K needs cols divisible by 256"
    nb = cols // 256
    wb = w.reshape(rows, nb, 8, 32).astype(np.float32)
    mn = wb.min(axis=-1)
    mx = wb.max(axis=-1)
    scale = np.maximum((mx - mn) / 15.0, 0.0)
    # Constant positive sub-blocks need q=15 with m=0 to be representable; constant negative use m.
    scale = np.where(((mx - mn) <= 0) & (mn > 0), mn / 15.0, scale)
    minv = np.maximum(-mn, 0.0)
    max_scale = scale.max(axis=-1, keepdims=True)   # (rows, nb, 1)
    max_min = minv.max(axis=-1, keepdims=True)
    d16 = np.where(max_scale[..., 0] > 0, max_scale[..., 0] / 63.0, 0.0).astype(np.float16)
    dmin16 = np.where(max_min[..., 0] > 0, max_min[..., 0] / 63.0, 0.0).astype(np.float16)
    d = d16.astype(np.float32)
    dmin = dmin16.astype(np.float32)
    sc = np.zeros((rows, nb, 8), dtype=np.int64)
    mm = np.zeros((rows, nb, 8), dtype=np.int64)
    nz = d[..., None] > 0
    sc = np.where(nz, np.clip(np.rint(scale / np.where(nz, d[..., None], 1.0)), 0, 63), 0).astype(np.int64)
    nz_min = dmin[..., None] > 0
    mm = np.where(nz_min, np.clip(np.rint(minv / np.where(nz_min, dmin[..., None], 1.0)), 0, 63), 0).astype(np.int64)
    d1 = d[..., None] * sc.astype(np.float32)          # (rows, nb, 8)
    m1 = dmin[..., None] * mm.astype(np.float32)
    q = np.zeros((rows, nb, 8, 32), dtype=np.int64)
    safe = d1 > 0
    q = np.where(safe[..., None],
                 np.clip(np.rint((wb + m1[..., None]) / np.where(safe, d1, 1.0)[..., None]), 0, 15), 0).astype(np.uint8)
    # Pack the 12 scale/min bytes exactly like ggml's quantize_row_q4_K_ref.
    scales = np.zeros((rows, nb, 12), dtype=np.uint8)
    for j in range(4):
        scales[..., j] = sc[..., j].astype(np.uint8)
        scales[..., j + 4] = mm[..., j].astype(np.uint8)
    for j in range(4, 8):
        ls = sc[..., j].astype(np.uint8)
        lm = mm[..., j].astype(np.uint8)
        scales[..., j + 4] = (ls & 0x0F) | ((lm & 0x0F) << 4)
        scales[..., j - 4] |= ((ls >> 4) << 6)
        scales[..., j] |= ((lm >> 4) << 6)
    # Pack nibbles: four groups of 64 weights; low nibble = first 32, high nibble = next 32.
    qg = q.reshape(rows, nb, 4, 2, 32)
    qs = (qg[:, :, :, 0, :] | (qg[:, :, :, 1, :] << 4)).astype(np.uint8).reshape(rows, nb, 128)
    return {"d": d16, "dmin": dmin16, "scales": scales, "qs": qs}


def get_scale_min_k4(scales, j):
    """Vectorised get_scale_min_k4 from ggml-quants.c for sub-block index j (0..7)."""
    if j < 4:
        d = scales[..., j] & 63
        m = scales[..., j + 4] & 63
    else:
        d = (scales[..., j + 4] & 0x0F) | ((scales[..., j - 4] >> 6) << 4)
        m = (scales[..., j + 4] >> 4) | ((scales[..., j] >> 6) << 4)
    return d.astype(np.float32), m.astype(np.float32)


def dequant_q4_k(blocks):
    """Dequantise block_q4_K arrays to float32 weights (rows, blocks*256) using the ggml formula."""
    d = blocks["d"].astype(np.float32)        # (rows, nb)
    dmin = blocks["dmin"].astype(np.float32)
    scales = blocks["scales"]
    qs = blocks["qs"]
    rows, nb = d.shape
    out = np.empty((rows, nb, 4, 64), dtype=np.float32)
    for g in range(4):
        q = qs[:, :, g * 32:(g + 1) * 32]
        sc0, m0 = get_scale_min_k4(scales, 2 * g)
        sc1, m1 = get_scale_min_k4(scales, 2 * g + 1)
        d1, m1v = d * sc0, dmin * m0
        d2, m2v = d * sc1, dmin * m1
        out[:, :, g, :32] = d1[..., None] * (q & 0x0F) - m1v[..., None]
        out[:, :, g, 32:] = d2[..., None] * (q >> 4) - m2v[..., None]
    return out.reshape(rows, nb * 256)


def q4_k_gemv(W32, x, rows_per_block=1, split_k=1, block=256):
    """Tiled / split-K float32 GEMV over a dequantised Q4_K matrix (column splits align to blocks)."""
    rows, cols = W32.shape
    nblocks = cols // block
    bounds = [round(i * nblocks / split_k) * block for i in range(split_k + 1)]
    partial = np.zeros((rows, split_k), dtype=np.float32)
    for k in range(split_k):
        c0, c1 = bounds[k], bounds[k + 1]
        for r0 in range(0, rows, rows_per_block):
            r1 = min(rows, r0 + rows_per_block)
            partial[r0:r1, k] = W32[r0:r1, c0:c1] @ x[c0:c1].astype(np.float32)
    return partial.sum(axis=1)


def check_q4_k_algorithm(rows=64, cols=512, seed=2026):
    """Quantise to block_q4_K, dequantise, then compare tiled/split-K GEMV with a float64 reference."""
    rng = np.random.default_rng(seed + 1)
    w = rng.standard_normal((rows, cols), dtype=np.float32)
    x = rng.standard_normal(cols, dtype=np.float32)
    blocks = quantize_q4_k(w)
    W32 = dequant_q4_k(blocks)
    ref = W32.astype(np.float64) @ x.astype(np.float64)
    results = []
    for rpb in VARIANT_GRID["rows_per_block"]:
        for sk in VARIANT_GRID["split_k"]:
            y = q4_k_gemv(W32, x, rows_per_block=rpb, split_k=sk)
            err = float(np.max(np.abs(y.astype(np.float64) - ref)))
            results.append({"rows_per_block": rpb, "split_k": sk, "max_abs_err": err,
                            "ok": bool(err < 1e-2)})
    return results


def check_q4_0_algorithm(rows=96, cols=512, seed=2026):
    """Compare tiled/split-K Q4_0 GEMV with a float64 reference for a grid of variants."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((rows, cols), dtype=np.float32)
    x = rng.standard_normal(cols, dtype=np.float32)
    q, scale = quantize_q4_0(w)
    w64 = dequant_q4_0(q, scale).astype(np.float64)
    ref = w64 @ x.astype(np.float64)
    results = []
    for rpb in VARIANT_GRID["rows_per_block"]:
        for sk in VARIANT_GRID["split_k"]:
            y = q4_0_gemv(q, scale, x, rows_per_block=rpb, split_k=sk)
            err = float(np.max(np.abs(y.astype(np.float64) - ref)))
            results.append({"rows_per_block": rpb, "split_k": sk, "max_abs_err": err,
                            "ok": bool(err < 1e-2)})
    return results


def load_profiles():
    out = {}
    with (ROOT / "profiles.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[row["id"]] = {"memory_gbps": float(row["memory_gbps"]), "tflops": float(row["tflops"])}
    return out


def device_fit(device, profiles, calibration):
    """(effective fraction of nominal bandwidth, effective TFLOPS, source) for one profile."""
    params = calibration["params"]
    name = device if device in params["devices"] else params.get("aliases", {}).get(device)
    r = params["devices"][name]["r"] if name in params["devices"] else 0.55
    prefill = params.get("prefill", {}).get("devices", {})
    if name in prefill:
        tflops, tfl_src = prefill[name]["tflops_eff"], "calibrated prefill TFLOPS at 7B reference"
    else:
        tflops, tfl_src = profiles[device]["tflops"], "nominal profile TFLOPS"
    return r, tflops, tfl_src


def bytes_and_flops(shape, fmt, split_k=1):
    rows, cols = shape
    weights_per_block, bytes_per_block = QUANT_FORMATS[fmt]
    assert cols % weights_per_block == 0, f"cols {cols} not divisible by {weights_per_block} for {fmt}"
    weight_bytes = rows * cols * bytes_per_block / weights_per_block
    # x is read for each K split, partial outputs are written per split (then reduced).
    activation_bytes = split_k * cols * 4
    output_bytes = (rows * split_k if split_k > 1 else rows) * 4
    total_bytes = weight_bytes + activation_bytes + output_bytes
    flops = 2 * rows * cols
    return {"weight_bytes": weight_bytes, "activation_bytes": activation_bytes,
            "output_bytes": output_bytes, "total_bytes": total_bytes, "flops": flops,
            "arithmetic_intensity": flops / total_bytes}


def roofline(shape, fmt, device, profiles, calibration, split_k=1):
    r, tflops, tfl_src = device_fit(device, profiles, calibration)
    bw_gbs = profiles[device]["memory_gbps"] * r
    work = bytes_and_flops(shape, fmt, split_k)
    t_mem_ms = work["total_bytes"] / (bw_gbs * 1e9) * 1000.0
    t_comp_ms = work["flops"] / (tflops * 1e12) * 1000.0
    return {**work, "device": device, "bw_eff_gbs": bw_gbs, "tflops_eff": tflops, "tflops_source": tfl_src,
            "t_mem_ms": t_mem_ms, "t_comp_ms": t_comp_ms, "roofline_ms": max(t_mem_ms, t_comp_ms),
            "memory_bound": t_mem_ms >= t_comp_ms, "machine_balance_flop_per_byte": tflops * 1000.0 / bw_gbs}


def store_results(db_path, variant_rows, roofline_rows):
    db = sqlite3.connect(db_path)
    try:
        db.execute("""create table if not exists kernel_variants(
            variant integer, format text, rows_per_block integer,
            block_size integer, split_k integer, load_bytes integer, vec_dot text, q4_check_ok integer,
            q4_max_abs_err real, q4_k_check_ok integer, q4_k_max_abs_err real)""")
        db.execute("""create table if not exists kernel_roofline(
            shape text, format text, device text,
            bw_eff_gbs real, tflops_eff real, total_bytes real, flops real, arithmetic_intensity real,
            t_mem_ms real, t_comp_ms real, roofline_ms real, memory_bound integer)""")
        v_cols = ["variant", "format", "rows_per_block", "block_size", "split_k", "load_bytes", "vec_dot",
                  "q4_check_ok", "q4_max_abs_err", "q4_k_check_ok", "q4_k_max_abs_err"]
        r_cols = ["shape", "format", "device", "bw_eff_gbs", "tflops_eff", "total_bytes", "flops",
                  "arithmetic_intensity", "t_mem_ms", "t_comp_ms", "roofline_ms", "memory_bound"]
        have_v = [tuple(r) for r in db.execute(f"select {','.join(v_cols)} from kernel_variants order by rowid")]
        want_v = [tuple(row[c] for c in v_cols) for row in variant_rows]
        have_r = [tuple(r) for r in db.execute(f"select {','.join(r_cols)} from kernel_roofline order by rowid")]
        want_r = [tuple(row[c] for c in r_cols) for row in roofline_rows]
        if have_v != want_v or have_r != want_r:
            db.execute("delete from kernel_variants")
            db.execute("delete from kernel_roofline")
            db.executemany("""insert into kernel_variants(variant,format,rows_per_block,block_size,split_k,
                load_bytes,vec_dot,q4_check_ok,q4_max_abs_err,q4_k_check_ok,q4_k_max_abs_err)
                values(:variant,:format,:rows_per_block,:block_size,:split_k,:load_bytes,:vec_dot,
                :q4_check_ok,:q4_max_abs_err,:q4_k_check_ok,:q4_k_max_abs_err)""", variant_rows)
            db.executemany("""insert into kernel_roofline(shape,format,device,bw_eff_gbs,tflops_eff,
                total_bytes,flops,arithmetic_intensity,t_mem_ms,t_comp_ms,roofline_ms,memory_bound)
                values(:shape,:format,:device,:bw_eff_gbs,:tflops_eff,:total_bytes,:flops,
                :arithmetic_intensity,:t_mem_ms,:t_comp_ms,:roofline_ms,:memory_bound)""", roofline_rows)
            db.commit()
            db.execute("vacuum")
    finally:
        db.close()


CUDA_TEMPLATE = r'''// Generated by kernel_evo.py --emit-cuda for Session C (real GPU timing).
// Q4_0 matrix-vector GEMV (ggml 18-byte block layout: half scale + 16 packed nibble bytes).
// NOT YET COMPILED/TESTED here (no nvcc/GPU on the development laptop).
// Build on a CUDA host: nvcc -O3 -arch=sm_86 -o gemv_q4_0 gemv_q4_0.cu
// Run: ./gemv_q4_0 > kernel_results.csv
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <utility>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); std::exit(1); } } while (0)

struct block_q4_0 { __half d; uint8_t qs[16]; };

__device__ inline float block_dot_q4_0(const block_q4_0* b, const float* x) {
    const float d = __half2float(b->d);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int v0 = (int)(b->qs[j] & 0x0F) - 8;
        const int v1 = (int)(b->qs[j] >> 4) - 8;
        sum += (v0 * x[j] + v1 * x[j + 16]) * d;
    }
    return sum;
}

template<int ROWS_PER_BLOCK, int BLOCK_SIZE, int SPLIT_K>
__global__ void gemv_q4_0_kernel(const block_q4_0* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int rows, int cols) {
    const int blocks_per_row = cols / 32;
    const int row_base = blockIdx.y * ROWS_PER_BLOCK;
    const int per_split = (blocks_per_row + SPLIT_K - 1) / SPLIT_K;
    const int k_start = blockIdx.x * per_split;
    const int k_end_raw = k_start + per_split;
    const int k_end = k_end_raw < blocks_per_row ? k_end_raw : blocks_per_row;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int warps = BLOCK_SIZE / 32;
    for (int r = warp; r < ROWS_PER_BLOCK; r += warps) {
        const int row = row_base + r;
        if (row >= rows) continue;
        float acc = 0.0f;
        for (int kb = k_start + lane; kb < k_end; kb += 32) {
            acc += block_dot_q4_0(&W[row * blocks_per_row + kb], x + kb * 32);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, offset);
        if (lane == 0) {
            if (SPLIT_K == 1) y[row] = acc;
            else atomicAdd(&y[row], acc);
        }
    }
}

static uint32_t rng_state = 20261217u;
static uint32_t next_u32() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state; }

static void fill_inputs(int rows, int cols, std::vector<block_q4_0>& W, std::vector<float>& x,
                        std::vector<float>& ref) {
    const int blocks_per_row = cols / 32;
    W.resize((size_t)rows * blocks_per_row);
    x.resize((size_t)cols);
    ref.assign((size_t)rows, 0.0f);
    for (int c = 0; c < cols; ++c) x[c] = 0.01f * (float)((int)(c % 7) - 3);
    for (size_t i = 0; i < W.size(); ++i) {
        const float scale = 0.01f + 0.05f * (float)(next_u32() % 1000u) / 1000.0f;
        W[i].d = __float2half(scale);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = (uint8_t)(next_u32() & 0x0Fu);
            const uint8_t hi = (uint8_t)(next_u32() & 0x0Fu);
            W[i].qs[j] = (uint8_t)(lo | (hi << 4));
        }
    }
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int kb = 0; kb < blocks_per_row; ++kb) {
            const block_q4_0& b = W[(size_t)r * blocks_per_row + kb];
            const double d = (double)__half2float(b.d);
            for (int j = 0; j < 16; ++j) {
                const int v0 = (int)(b.qs[j] & 0x0F) - 8;
                const int v1 = (int)(b.qs[j] >> 4) - 8;
                acc += (double)v0 * x[kb * 32 + j] * d + (double)v1 * x[kb * 32 + j + 16] * d;
            }
        }
        ref[r] = (float)acc;
    }
}

template<int ROWS_PER_BLOCK, int BLOCK_SIZE, int SPLIT_K>
static void run_one(int rows, int cols, const std::vector<block_q4_0>& hW, const std::vector<float>& hx,
                    const std::vector<float>& ref, const char* device_name, int reps) {
    const int blocks_per_row = cols / 32;
    block_q4_0* dW = nullptr; float* dx = nullptr; float* dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dW, hW.size() * sizeof(block_q4_0)));
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(block_q4_0), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    const dim3 grid(SPLIT_K, (rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
    // correctness pass
    CUDA_CHECK(cudaMemset(dy, 0, ref.size() * sizeof(float)));
    gemv_q4_0_kernel<ROWS_PER_BLOCK, BLOCK_SIZE, SPLIT_K><<<grid, BLOCK_SIZE>>>(dW, dx, dy, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hy(ref.size());
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::fmax(max_err, std::fabs((double)hy[i] - (double)ref[i]));
    // timing pass: event timing per iteration; split-K needs the output zeroed each time.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    double total_ms = 0.0;
    for (int i = 0; i < 5; ++i) {
        if (SPLIT_K > 1) CUDA_CHECK(cudaMemset(dy, 0, ref.size() * sizeof(float)));
        gemv_q4_0_kernel<ROWS_PER_BLOCK, BLOCK_SIZE, SPLIT_K><<<grid, BLOCK_SIZE>>>(dW, dx, dy, rows, cols);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < reps; ++i) {
        if (SPLIT_K > 1) CUDA_CHECK(cudaMemset(dy, 0, ref.size() * sizeof(float)));
        CUDA_CHECK(cudaEventRecord(start));
        gemv_q4_0_kernel<ROWS_PER_BLOCK, BLOCK_SIZE, SPLIT_K><<<grid, BLOCK_SIZE>>>(dW, dx, dy, rows, cols);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_ms += (double)ms;
    }
    const double avg_ms = total_ms / reps;
    const double weight_bytes = (double)rows * cols * 0.5625;
    const double gbps = weight_bytes / (avg_ms * 1e-3) / 1e9;
    std::printf("Q4_0,%dx%d,%d,%d,%d,%s,%.4f,%.1f,%.5f,%d\n", rows, cols, ROWS_PER_BLOCK, BLOCK_SIZE, SPLIT_K,
                device_name, avg_ms, gbps, max_err, max_err < 2e-2 ? 1 : 0);
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dy));
}

int main(int argc, char** argv) {
    int dev = 0; cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const char* device_id = (argc > 1 && argv[1][0] != '\0') ? argv[1] : prop.name;
    std::printf("format,shape,rows_per_block,block_size,split_k,device,ms,gbps,max_abs_err,ok\n");
    const std::pair<int, int> shapes[] = {{3584, 3584}, {5120, 5120}, {8192, 8192}};
    for (const auto& sh : shapes) {
        std::vector<block_q4_0> hW; std::vector<float> hx, ref;
        fill_inputs(sh.first, sh.second, hW, hx, ref);
        const int reps = sh.first <= 5120 ? 200 : 80;
        (void)reps; (void)hW; (void)hx; (void)ref;
__INSTANTIATIONS__
    }
    return 0;
}
'''


CUDA_Q4K_TEMPLATE = r'''// Generated by kernel_evo.py --emit-cuda for Session C (real GPU timing).
// Q4_K_M matrix-vector GEMV in the ggml block_q4_K layout (256 weights / 144 bytes: fp16 d, fp16 dmin,
// uint8 scales[12] with 8 packed 6-bit scale/min pairs via get_scale_min_k4, uint8 qs[128] nibbles).
// NOT YET COMPILED/TESTED here (no nvcc/GPU on the development laptop).
// Build on a CUDA host: nvcc -O3 -arch=sm_86 -o gemv_q4_k gemv_q4_k.cu
// Run: ./gemv_q4_k [profiles.csv_id] > kernel_results_q4_k.csv
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <utility>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); std::exit(1); } } while (0)

struct block_q4_K { __half d; __half dmin; uint8_t scales[12]; uint8_t qs[128]; };

static __host__ __device__ inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ inline float block_dot_q4_k(const block_q4_K* b, const float* x) {
    const float d = __half2float(b->d);
    const float dmin = __half2float(b->dmin);
    float sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * g, b->scales, sc0, m0);
        get_scale_min_k4(2 * g + 1, b->scales, sc1, m1);
        const float d1 = d * (float)sc0, m1f = dmin * (float)m0;
        const float d2 = d * (float)sc1, m2f = dmin * (float)m1;
        const uint8_t* q = b->qs + g * 32;
        const float* xg = x + g * 64;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float w0 = d1 * (float)(q[l] & 0x0F) - m1f;
            const float w1 = d2 * (float)(q[l] >> 4) - m2f;
            sum += w0 * xg[l] + w1 * xg[l + 32];
        }
    }
    return sum;
}

template<int ROWS_PER_BLOCK, int BLOCK_SIZE, int SPLIT_K>
__global__ void gemv_q4_k_kernel(const block_q4_K* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int rows, int cols) {
    const int blocks_per_row = cols / 256;
    const int row_base = blockIdx.y * ROWS_PER_BLOCK;
    const int per_split = (blocks_per_row + SPLIT_K - 1) / SPLIT_K;
    const int k_start = blockIdx.x * per_split;
    const int k_end_raw = k_start + per_split;
    const int k_end = k_end_raw < blocks_per_row ? k_end_raw : blocks_per_row;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int warps = BLOCK_SIZE / 32;
    for (int r = warp; r < ROWS_PER_BLOCK; r += warps) {
        const int row = row_base + r;
        if (row >= rows) continue;
        float acc = 0.0f;
        for (int kb = k_start + lane; kb < k_end; kb += 32) {
            acc += block_dot_q4_k(&W[row * blocks_per_row + kb], x + kb * 256);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, offset);
        if (lane == 0) {
            if (SPLIT_K == 1) y[row] = acc;
            else atomicAdd(&y[row], acc);
        }
    }
}

static uint32_t rng_state = 20261217u;
static uint32_t next_u32() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state; }

static float block_dot_q4_k_host(const block_q4_K& b, const float* x) {
    const double d = (double)__half2float(b.d);
    const double dmin = (double)__half2float(b.dmin);
    double sum = 0.0;
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * g, b.scales, sc0, m0);
        get_scale_min_k4(2 * g + 1, b.scales, sc1, m1);
        const double d1 = d * (double)sc0, m1f = dmin * (double)m0;
        const double d2 = d * (double)sc1, m2f = dmin * (double)m1;
        const uint8_t* q = b.qs + g * 32;
        const float* xg = x + g * 64;
        for (int l = 0; l < 32; ++l) {
            const double w0 = d1 * (double)(q[l] & 0x0F) - m1f;
            const double w1 = d2 * (double)(q[l] >> 4) - m2f;
            sum += w0 * (double)xg[l] + w1 * (double)xg[l + 32];
        }
    }
    return (float)sum;
}

static void fill_inputs(int rows, int cols, std::vector<block_q4_K>& W, std::vector<float>& x,
                        std::vector<float>& ref) {
    const int blocks_per_row = cols / 256;
    W.resize((size_t)rows * blocks_per_row);
    x.resize((size_t)cols);
    ref.assign((size_t)rows, 0.0f);
    for (int c = 0; c < cols; ++c) x[c] = 0.01f * (float)((int)(c % 7) - 3);
    for (size_t i = 0; i < W.size(); ++i) {
        W[i].d = __float2half(0.005f + 0.02f * (float)(next_u32() % 1000u) / 1000.0f);
        W[i].dmin = __float2half(0.001f + 0.005f * (float)(next_u32() % 1000u) / 1000.0f);
        for (int j = 0; j < 12; ++j) W[i].scales[j] = (uint8_t)(next_u32() & 0xFFu);
        for (int j = 0; j < 128; ++j) W[i].qs[j] = (uint8_t)(next_u32() & 0xFFu);
    }
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int kb = 0; kb < blocks_per_row; ++kb) {
            acc += (double)block_dot_q4_k_host(W[(size_t)r * blocks_per_row + kb], x.data() + kb * 256);
        }
        ref[r] = (float)acc;
    }
}

template<int ROWS_PER_BLOCK, int BLOCK_SIZE, int SPLIT_K>
static void run_one(int rows, int cols, const std::vector<block_q4_K>& hW, const std::vector<float>& hx,
                    const std::vector<float>& ref, const char* device_name, int reps) {
    block_q4_K* dW = nullptr; float* dx = nullptr; float* dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dW, hW.size() * sizeof(block_q4_K)));
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(block_q4_K), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    const dim3 grid(SPLIT_K, (rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
    CUDA_CHECK(cudaMemset(dy, 0, ref.size() * sizeof(float)));
    gemv_q4_k_kernel<ROWS_PER_BLOCK, BLOCK_SIZE, SPLIT_K><<<grid, BLOCK_SIZE>>>(dW, dx, dy, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hy(ref.size());
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::fmax(max_err, std::fabs((double)hy[i] - (double)ref[i]));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    double total_ms = 0.0;
    for (int i = 0; i < 5; ++i) {
        if (SPLIT_K > 1) CUDA_CHECK(cudaMemset(dy, 0, ref.size() * sizeof(float)));
        gemv_q4_k_kernel<ROWS_PER_BLOCK, BLOCK_SIZE, SPLIT_K><<<grid, BLOCK_SIZE>>>(dW, dx, dy, rows, cols);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < reps; ++i) {
        if (SPLIT_K > 1) CUDA_CHECK(cudaMemset(dy, 0, ref.size() * sizeof(float)));
        CUDA_CHECK(cudaEventRecord(start));
        gemv_q4_k_kernel<ROWS_PER_BLOCK, BLOCK_SIZE, SPLIT_K><<<grid, BLOCK_SIZE>>>(dW, dx, dy, rows, cols);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_ms += (double)ms;
    }
    const double avg_ms = total_ms / reps;
    const double weight_bytes = (double)rows * cols * 0.5625;
    const double gbps = weight_bytes / (avg_ms * 1e-3) / 1e9;
    std::printf("Q4_K_M,%dx%d,%d,%d,%d,%s,%.4f,%.1f,%.5f,%d\n", rows, cols, ROWS_PER_BLOCK, BLOCK_SIZE, SPLIT_K,
                device_name, avg_ms, gbps, max_err, max_err < 2e-2 ? 1 : 0);
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dy));
}

int main(int argc, char** argv) {
    int dev = 0; cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const char* device_id = (argc > 1 && argv[1][0] != '\0') ? argv[1] : prop.name;
    std::printf("format,shape,rows_per_block,block_size,split_k,device,ms,gbps,max_abs_err,ok\n");
    const std::pair<int, int> shapes[] = {{3584, 3584}, {5120, 5120}, {8192, 8192}};
    for (const auto& sh : shapes) {
        std::vector<block_q4_K> hW; std::vector<float> hx, ref;
        fill_inputs(sh.first, sh.second, hW, hx, ref);
        const int reps = sh.first <= 5120 ? 200 : 80;
        (void)reps; (void)hW; (void)hx; (void)ref;
__INSTANTIATIONS__
    }
    return 0;
}
'''


TRITON_Q4_0_SOURCE = r'''# Generated by kernel_evo.py --emit-triton for a Triton (GPU) comparison. Q4_0 GEMV only.
# NOT YET RUN here (no triton package or GPU on the development laptop). Requires a CUDA/ROCm host
# with PyTorch and Triton installed:
#   python gemv_q4_0_triton.py > kernel_results_q4_0_triton.csv
# Prints the same CSV columns as the CUDA harness so kernel_evo.py --import-results can read it.
import sys
import torch
import triton
import triton.language as tl


@triton.jit
def gemv_q4_0_triton_kernel(d_ptr, qs_ptr, x_ptr, y_ptr, nblocks, BLOCK_NB: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1) * BLOCK_NB + tl.arange(0, BLOCK_NB)
    mask = kb < nblocks
    d = tl.load(d_ptr + row * nblocks + kb, mask=mask, other=0.0).to(tl.float32)
    j = tl.arange(0, 16)
    q_offs = (row * nblocks + kb[:, None]) * 16 + j[None, :]
    q = tl.load(qs_ptr + q_offs, mask=mask[:, None], other=0)
    lo = ((q & 0x0F).to(tl.int32) - 8).to(tl.float32)
    hi = ((q >> 4).to(tl.int32) - 8).to(tl.float32)
    xbase = kb[:, None] * 32 + j[None, :]
    x0 = tl.load(x_ptr + xbase, mask=mask[:, None], other=0.0)
    x1 = tl.load(x_ptr + xbase + 16, mask=mask[:, None], other=0.0)
    partial = tl.sum(d * tl.sum(lo * x0 + hi * x1, axis=1), axis=0)
    tl.atomic_add(y_ptr + row, partial)


def reference(d, qs, x):
    nb = d.shape[1]
    q = qs.cpu().to(torch.int16)
    lo = ((q & 0x0F) - 8).to(torch.float32)
    hi = ((q >> 4) - 8).to(torch.float32)
    xb = x.cpu().to(torch.float32).view(nb, 32)
    x0, x1 = xb[:, :16], xb[:, 16:]
    dots = (lo * x0[None, None, :] + hi * x1[None, None, :]).sum(dim=-1)
    return (dots * d.cpu().to(torch.float32)).sum(dim=1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else torch.cuda.get_device_name(0)
    torch.manual_seed(2026)
    print("format,shape,rows_per_block,block_size,split_k,device,ms,gbps,max_abs_err,ok")
    shapes = ((3584, 3584), (5120, 5120), (8192, 8192))
    block_nb = 8
    for rows, cols in shapes:
        nblocks = cols // 32
        d = (0.005 + 0.02 * torch.rand(rows, nblocks, device=device, dtype=torch.float32)).to(torch.float16)
        qs = torch.randint(0, 256, (rows, nblocks, 16), device=device, dtype=torch.uint8)
        x = 0.01 * torch.randn(cols, device=device, dtype=torch.float32)
        ref = reference(d, qs, x)
        y = torch.zeros(rows, device=device, dtype=torch.float32)
        grid = (rows, triton.cdiv(nblocks, block_nb))
        def launch():
            y.zero_()
            gemv_q4_0_triton_kernel[grid](d, qs, x, y, nblocks, BLOCK_NB=block_nb)
        launch()
        torch.cuda.synchronize()
        max_err = float((y.cpu() - ref).abs().max()) if device.type == "cuda" else float("nan")
        for _ in range(5):
            launch()
        torch.cuda.synchronize()
        reps = 100
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        total_ms = 0.0
        for _ in range(reps):
            start.record()
            launch()
            end.record()
            torch.cuda.synchronize()
            total_ms += start.elapsed_time(end)
        avg_ms = total_ms / reps
        gbps = rows * cols * 0.5625 / (avg_ms * 1e-3) / 1e9
        ok = int(max_err < 2e-2) if device.type == "cuda" else 0
        print(f"Q4_0,{rows}x{cols},1,{block_nb},{grid[1]},{device_name},{avg_ms:.4f},{gbps:.1f},{max_err:.5f},{ok}")


if __name__ == "__main__":
    main()
'''


def emit_triton(out_dir):
    """Write the generated Triton Q4_0 GEMV timing harness (syntax-checked only here)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "gemv_q4_0_triton.py"
    path.write_text(TRITON_Q4_0_SOURCE, encoding="utf-8", newline="\n")
    return path


def emit_cuda(out_dir):
    """Write generated CUDA Q4_0 and Q4_K_M GEMV harnesses for the row/block/split grid."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for rpb in VARIANT_GRID["rows_per_block"]:
        for bs in VARIANT_GRID["block_size"]:
            for sk in VARIANT_GRID["split_k"]:
                lines.append(f"        run_one<{rpb}, {bs}, {sk}>(sh.first, sh.second, hW, hx, ref, device_id, reps);")
    paths = []
    for name, template in (("gemv_q4_0.cu", CUDA_TEMPLATE), ("gemv_q4_k.cu", CUDA_Q4K_TEMPLATE)):
        path = out_dir / name
        path.write_text(template.replace("__INSTANTIATIONS__", "\n".join(lines)), encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def import_measured_results(csv_path, profiles, calibration, db_path=None):
    """Join Session C kernel timings (CSV from gemv_q4_0.cu) with roofline predictions and store them.

    Expected CSV columns: format,shape,rows_per_block,block_size,split_k,device,ms,gbps,max_abs_err,ok.
    shape is ROWSxCOLS; device is a profiles.csv id (the harness takes it as argv[1]).
    """
    rows = []
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(raw)
    if not rows:
        return []
    out = []
    for raw in rows:
        device = raw["device"]
        if device not in profiles:
            raise ValueError(f"measured kernel row device '{device}' is not a profiles.csv id")
        shape_name, fmt = raw["shape"], raw["format"]
        try:
            r, c = (int(x) for x in shape_name.lower().split("x", 1))
        except ValueError as exc:
            raise ValueError(f"bad shape '{shape_name}' in kernel results") from exc
        shape = (r, c)
        split_k = int(raw["split_k"])
        pred = roofline(shape, fmt, device, profiles, calibration, split_k)
        measured_ms = float(raw["ms"])
        if measured_ms <= 0:
            raise ValueError("measured ms must be positive")
        error_pct = (measured_ms / pred["roofline_ms"] - 1) * 100
        out.append({"shape": shape_name, "format": fmt, "rows_per_block": int(raw["rows_per_block"]),
                    "block_size": int(raw["block_size"]), "split_k": split_k, "device": device,
                    "measured_ms": measured_ms, "measured_gbps": float(raw["gbps"]),
                    "max_abs_err": float(raw["max_abs_err"]), "check_ok": int(raw["ok"]),
                    "roofline_ms": pred["roofline_ms"], "bw_eff_gbs": pred["bw_eff_gbs"],
                    "error_pct": error_pct})
    if db_path is not None:
        db = sqlite3.connect(db_path)
        try:
            db.execute("""create table if not exists kernel_measured(
                shape text, format text, rows_per_block integer,
                block_size integer, split_k integer, device text, measured_ms real, measured_gbps real,
                max_abs_err real, check_ok integer, roofline_ms real, bw_eff_gbs real, error_pct real)""")
            cols = ["shape", "format", "rows_per_block", "block_size", "split_k", "device", "measured_ms",
                    "measured_gbps", "max_abs_err", "check_ok", "roofline_ms", "bw_eff_gbs", "error_pct"]
            have = [tuple(r) for r in db.execute(f"select {','.join(cols)} from kernel_measured order by rowid")]
            want = [tuple(row[c] for c in cols) for row in out]
            if have != want:
                db.execute("delete from kernel_measured")
                db.executemany("""insert into kernel_measured(shape,format,rows_per_block,block_size,split_k,
                    device,measured_ms,measured_gbps,max_abs_err,check_ok,roofline_ms,bw_eff_gbs,error_pct)
                    values(:shape,:format,:rows_per_block,:block_size,:split_k,:device,:measured_ms,
                    :measured_gbps,:max_abs_err,:check_ok,:roofline_ms,:bw_eff_gbs,:error_pct)""", out)
                db.commit()
                db.execute("vacuum")
        finally:
            db.close()
    return out


def write_report(db_path, out_path):
    """Write a small HTML report of kernel variant checks, roofline bounds and any measured Session C rows."""
    db_path = Path(db_path)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        variants = [dict(r) for r in con.execute("select * from kernel_variants order by variant")] if "kernel_variants" in tables else []
        roof = [dict(r) for r in con.execute("select * from kernel_roofline")] if "kernel_roofline" in tables else []
        measured = ([dict(r) for r in con.execute("select * from kernel_measured order by shape, format, measured_ms")]
                    if "kernel_measured" in tables else [])
    finally:
        con.close()

    def table(head, rows):
        return ("<table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in head) + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")

    by_fmt = {}
    for v in variants:
        fmt = v["format"]
        ok_col = "q4_check_ok" if fmt == "Q4_0" else "q4_k_check_ok"
        err_col = "q4_max_abs_err" if fmt == "Q4_0" else "q4_k_max_abs_err"
        d = by_fmt.setdefault(fmt, {"n": 0, "ok": 0, "max_err": 0.0})
        d["n"] += 1
        d["ok"] += int(v[ok_col] or 0)
        d["max_err"] = max(d["max_err"], float(v[err_col] or 0.0))
    summary_rows = [[fmt, d["n"], f"{d['ok']}/{d['n']}", f"{d['max_err']:.2e}"]
                    for fmt, d in sorted(by_fmt.items())]

    # Representative roofline table: 7B square projection for every emitted format/device.
    r7 = [r for r in roof if r["shape"] == "7B"]
    r7.sort(key=lambda r: (r["format"], r["roofline_ms"]))
    roof_rows = [[r["format"], html.escape(r["device"]), f"{r['bw_eff_gbs']:.1f}", f"{r['total_bytes']/1e6:.2f}",
                  f"{r['t_mem_ms']:.4f}", f"{r['t_comp_ms']:.4f}", f"{r['roofline_ms']:.4f}",
                  "memory-bound" if r["memory_bound"] else "compute-bound"] for r in r7]

    # Best measured variant per (shape, format, device) if Session C rows exist.
    best = {}
    for m in measured:
        key = (m["shape"], m["format"], m["device"])
        if key not in best or m["measured_ms"] < best[key]["measured_ms"]:
            best[key] = m
    measured_rows = [[html.escape(m["shape"]), m["format"], html.escape(m["device"]),
                      f"{m['rows_per_block']}/{m['block_size']}/{m['split_k']}",
                      f"{m['measured_ms']:.4f}", f"{m['measured_gbps']:.1f}", f"{m['roofline_ms']:.4f}",
                      f"{m['error_pct']:+.1f}%", "ok" if m["check_ok"] else "FAIL"]
                     for m in sorted(best.values(), key=lambda m: (m["device"], m["format"], m["shape"]))]
    measured_note = ("" if measured_rows else
                     "<p class=\"muted\">No Session C measured rows yet. Generate with "
                     "<code>python kernel_evo.py --emit-cuda kernels/generated</code>, run "
                     "<code>rental/session_c.sh</code> on a GPU host, then <code>python kernel_evo.py "
                     "--import-results kernel_results.csv</code>.</p>")
    measured_section = (table(["Shape", "Format", "Device", "rows/block/split", "Measured ms", "Measured GB/s",
                               "Roofline ms", "Measured vs roofline", "Correctness"], measured_rows)
                        if measured_rows else measured_note)
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Kernel evolution report</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;margin:28px auto;max-width:1100px;padding:0 16px;color:#1b2330}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}}
th,td{{border-bottom:1px solid #e2e6ea;padding:4px 7px;text-align:left}}th{{background:#f0f3f6}}
.muted{{color:#5d6b7c}}</style></head><body>
<h1>Offline kernel evolution report</h1>
<p class="muted">Generated by <code>kernel_evo.py --report</code> · {datetime.date.today().isoformat()}</p>
<h2>Generated variants and CPU correctness checks</h2>
<p class="muted">Schedule variants: rows per block 1/2/4/8, block size 128/256/512, split-K 1/2/4, load width 8/16 bytes,
fp32/dp4a dot; tiled/split-K algorithms checked against float64 in NumPy. The CUDA harnesses in
<code>kernels/generated/</code> are emitted but not compiled here.</p>
{table(["Format", "Variants", "Passed", "Max abs error"], summary_rows)}
<h2>Roofline lower bounds (simulation, not measured kernel times)</h2>
<p class="muted">7B square projection (3584x3584). Roofline = max(weight/activation traffic over calibrated fitted bandwidth,
FLOPs over calibrated prefill TFLOPS). GEMV is memory-bound on every catalog card; schedule variants share the same
lower bound except partial-output traffic. Never use these as measured timings.</p>
{table(["Format", "Device", "Effective GB/s", "Traffic MB", "Memory ms", "Compute ms", "Roofline ms", "Regime"], roof_rows)}
<h2>Measured kernel timings (Session C)</h2>
{measured_section}
</body></html>
"""
    Path(out_path).write_text(body, encoding="utf-8")
    return Path(out_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Offline kernel-variant generator + roofline simulator")
    ap.add_argument("--no-db", action="store_true", help="do not write research.sqlite")
    ap.add_argument("--emit-cuda", metavar="DIR", help="write generated CUDA GEMV timing harnesses to DIR")
    ap.add_argument("--emit-triton", metavar="DIR", help="write generated Triton Q4_0 GEMV harness to DIR")
    ap.add_argument("--import-results", metavar="CSV", help="join measured Session C kernel CSV with roofline")
    ap.add_argument("--report", nargs="?", const=str(ROOT / "kernel_report.html"), metavar="HTML",
                    help="write an HTML kernel report (default kernel_report.html)")
    args = ap.parse_args(argv)
    if args.report:
        write_report(ROOT / "research.sqlite", args.report)
        print(f"wrote {args.report}")
        if not args.emit_cuda and not args.emit_triton and not args.import_results:
            return
    if args.emit_cuda:
        paths = emit_cuda(args.emit_cuda)
        print(f"wrote {', '.join(str(p) for p in paths)} ({len(VARIANT_GRID['rows_per_block']) * len(VARIANT_GRID['block_size']) * len(VARIANT_GRID['split_k'])} instantiations each; "
              "build with nvcc on a GPU host, not compiled/tested here)")
    if args.emit_triton:
        path = emit_triton(args.emit_triton)
        print(f"wrote {path} (Triton Q4_0 GEMV; requires torch+triton on a GPU host; syntax-checked here only)")
    if args.import_results:
        profiles = load_profiles()
        calibration = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))
        measured = import_measured_results(args.import_results, profiles, calibration,
                                           None if args.no_db else ROOT / "research.sqlite")
        ok = sum(1 for m in measured if m["check_ok"])
        worst = max((abs(m["error_pct"]) for m in measured), default=0.0)
        print(f"imported {len(measured)} measured kernel rows, {ok} correctness ok; "
              f"median |measured vs roofline| {statistics.median(abs(m['error_pct']) for m in measured):.1f}%, "
              f"max {worst:.1f}%")
        return
    profiles = load_profiles()
    calibration = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))
    checks = check_q4_0_algorithm()
    check_map = {(c["rows_per_block"], c["split_k"]): c for c in checks}
    checks_k = check_q4_k_algorithm()
    check_k_map = {(c["rows_per_block"], c["split_k"]): c for c in checks_k}
    var_rows = []
    for i, v in enumerate(variants()):
        if v["format"] == "Q4_0":
            c = check_map[(v["rows_per_block"], v["split_k"])]
            extra = {"q4_check_ok": int(c["ok"]), "q4_max_abs_err": c["max_abs_err"],
                     "q4_k_check_ok": None, "q4_k_max_abs_err": None}
        else:
            c = check_k_map[(v["rows_per_block"], v["split_k"])]
            extra = {"q4_check_ok": None, "q4_max_abs_err": None,
                     "q4_k_check_ok": int(c["ok"]), "q4_k_max_abs_err": c["max_abs_err"]}
        var_rows.append({"variant": i, **v, **extra})
    roof_rows = []
    for shape_name, shape in SHAPES.items():
        for fmt in QUANT_FORMATS:
            for device in profiles:
                r = roofline(shape, fmt, device, profiles, calibration)
                roof_rows.append({"shape": shape_name, "format": fmt, "device": device,
                                  "bw_eff_gbs": r["bw_eff_gbs"], "tflops_eff": r["tflops_eff"],
                                  "total_bytes": r["total_bytes"], "flops": r["flops"],
                                  "arithmetic_intensity": r["arithmetic_intensity"],
                                  "t_mem_ms": r["t_mem_ms"], "t_comp_ms": r["t_comp_ms"],
                                  "roofline_ms": r["roofline_ms"], "memory_bound": int(r["memory_bound"])})
    if not args.no_db:
        store_results(ROOT / "research.sqlite", var_rows, roof_rows)
    q40 = [v for v in var_rows if v["format"] == "Q4_0"]
    q4k = [v for v in var_rows if v["format"] == "Q4_K_M"]
    print(f"variants {len(var_rows)}; Q4_0 tiled/split-K check passed "
          f"{sum(v['q4_check_ok'] for v in q40)}/{len(q40)} "
          f"(max abs err {max(v['q4_max_abs_err'] for v in q40):.2e} vs float64)")
    print(f"Q4_K_M block_q4_K tiled/split-K check passed {sum(v['q4_k_check_ok'] for v in q4k)}/{len(q4k)} "
          f"(max abs err {max(v['q4_k_max_abs_err'] for v in q4k):.2e} vs float64)")
    print("Roofline lower bounds (simulation, not measured kernel times), Q4_0 7B square projection 3584x3584:")
    for device in ("V100-32", "V100", "P100", "P40", "3090", "3060", "5060Ti", "RX7900XTX", "A770", "B580"):
        if device not in profiles:
            continue
        r = roofline(SHAPES["7B"], "Q4_0", device, profiles, calibration)
        print(f"  {device:9} bw_eff {r['bw_eff_gbs']:7.1f} GB/s  t_mem {r['t_mem_ms']:6.2f} ms  "
              f"t_comp {r['t_comp_ms']:5.2f} ms  roofline {r['roofline_ms']:6.2f} ms  "
              f"intensity {r['arithmetic_intensity']:.2f} vs machine balance {r['machine_balance_flop_per_byte']:.1f} "
              f"({'memory-bound' if r['memory_bound'] else 'compute-bound'})")
    print("Simulation only: schedule variants (rows/block, block size, split-K, load width, fp32/dp4a) "
          "share the same roofline lower bound unless partial-output bytes differ; real timings need a GPU.")


if __name__ == "__main__":
    main()
