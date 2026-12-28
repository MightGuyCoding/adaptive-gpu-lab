"""Real Q4_0 GEMV kernel variants in WGSL, timed on the local Arc 130V GPU via WebGPU/Vulkan.

Phase 4 real-hardware run for the first time:
  * imports kernel_evo's Q4_0 quantise/dequantise/reference and variant grid (no copy),
  * maps each Q4_0 fp32-dot schedule variant to a WGSL compute shader (plus subgroup and f16
    knobs), repacking the Q4_0 blocks into two 4-byte-aligned planes: f16 scales and u32 nibble
    words.  This layout is NOT ggml's interleaved 18-byte block_q4_0; it has the same 18 bytes
    per 32-weight block (2 + 16) but the scale plane and nibble plane are separate,
  * checks every variant's output on the GPU against kernel_evo's float64 NumPy reference,
  * times 20 warm-up + 100 timed dispatches with GPU timestamp queries (median, p10, p90,
    effective GB/s), plus a plain copy kernel on a 11008x4096 Q4_0 weight-sized buffer,
  * runs the whole sweep twice and reports the best variant's run-to-run difference,
  * writes benchmarks/local/kernels/wgpu_gemv_q4_0.csv in the columns accepted by
    kernel_evo.py --import-results (extra columns are ignored by the importer).

Run GPU code only with the isolated interpreter:
  .local_bench\\wgpu-env\\Scripts\\python.exe -I kernels\\wgpu_gemv.py [--quick]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import kernel_evo  # noqa: E402  (packing, reference, variant grid, roofline)
from gemv_fused import gpu_main_fused  # noqa: E402
from gemv_grid import (  # noqa: E402
    DEFAULT_OUT,
    DEFAULT_OUT_Q4_K,
    DEVICE_ID,
    ERROR_TOL,
    FUSED_DEFAULT_OUT,
    FUSED_DEFAULT_OUT_Q4_K,
    FUSED_DIVISORS,
    FUSED_QUICK_OUT,
    FUSED_QUICK_OUT_Q4_K,
    FUSED_ROWS,
    FUSED_WORKGROUPS,
    N_TIMED,
    N_WARMUP,
    Q4_K_F16,
    Q4_K_ROWS,
    Q4_K_SPLITS,
    Q4_K_WORKGROUPS,
    QUICK_FUSED_VARIANTS,
    QUICK_OUT,
    QUICK_OUT_Q4_K,
    QUICK_Q4_K_VARIANTS,
    QUICK_SHAPES,
    QUICK_SHARD_VARIANTS,
    QUICK_VARIANTS,
    ROTATE_MIN_BYTES,
    SHARDS_DEFAULT_OUT,
    SHARDS_DEFAULT_OUT_Q4_K,
    SHARDS_QUICK_OUT,
    SHARDS_QUICK_OUT_Q4_K,
    SHAPES,
    SHARD_DIVISORS,
    SPLIT_K_VALUES,
    TIMESTAMP_PERIOD_NS,
    TIMESTAMP_PERIOD_NOTE,
    _shape_name,
    _variant_key,
    copies_for,
    fused_shard_offset,
    fused_shard_shape,
    fused_shapes,
    resolve_out_path,
    shard_shapes,
    wgsl_fused_variants,
    wgsl_q4_k_variants,
    wgsl_shard_variants,
    wgsl_variants,
)
from gemv_pack import pack_q4_0, pack_q4_k, unpack_q4_0, unpack_q4_k  # noqa: E402
from gemv_wgsl import (  # noqa: E402
    _block_dot_lines,
    _enable_lines,
    _per_split_blocks,
    _q4k_dot_body,
    generate_copy_wgsl,
    generate_q4_k_wgsl,
    generate_reduce_wgsl,
    generate_wgsl,
)

def gpu_main(args):
    import wgpu  # imported lazily so the CPU-only test can import this module with the main python

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    info = dict(adapter.info)
    available = set(adapter.features)
    need = [f for f in ("timestamp-query", "shader-f16") if f in available]
    if "timestamp-query" not in need:
        raise RuntimeError(f"adapter {info.get('device')} lacks timestamp-query")
    device = adapter.request_device_sync(required_features=need)

    fmt = getattr(args, "fmt", "Q4_0")
    is_q4k = fmt == "Q4_K_M"
    shards_mode = bool(getattr(args, "shards", False))
    shard_info = {}
    if shards_mode:
        shard_list = shard_shapes()
        if args.quick:
            shard_list = [t for t in shard_list
                          if (t[0], t[1], t[2]) in ((4096, 4096, 1), (4096, 4096, 6))]
            candidates = [dict(v, format=fmt, vec_dot="fp32") for v in QUICK_SHARD_VARIANTS]
            subgroup_error_note = "not attempted in --quick (subgroups disabled in quick variants)"
        else:
            candidates = wgsl_shard_variants(fmt)
            subgroup_error_note = None
        shapes = []
        for base_rows, base_cols, shard, rows, cols in shard_list:
            sh = (rows, cols)
            shapes.append(sh)
            shard_info[sh] = {"base_shape": _shape_name(base_rows, base_cols), "shard": shard}
        skipped_summary = {}
    elif args.quick:
        shapes = QUICK_SHAPES
        if is_q4k:
            candidates = [dict(v, format="Q4_K_M", vec_dot="fp32") for v in QUICK_Q4_K_VARIANTS]
            skipped_summary = {}
        else:
            quick_variants = [dict(v, format="Q4_0", vec_dot="fp32") for v in QUICK_VARIANTS]
            candidates = quick_variants
            skipped_summary = {"dp4a_no_wgsl_int8_dot": 72, "q4_k_m_not_in_wgsl_harness": 144}
        subgroup_error_note = "not attempted in --quick (subgroups disabled in quick variants)"
    else:
        shapes = SHAPES
        if is_q4k:
            candidates = wgsl_q4_k_variants()
            skipped_summary = {}
            subgroup_error_note = None
        else:
            candidates, skipped_summary = wgsl_variants()
            subgroup_error_note = None

    # ---- per-shape host data + GPU buffers ----
    rng = np.random.default_rng(2026)
    shape_data = {}
    for rows, cols in shapes:
        w = rng.standard_normal((rows, cols), dtype=np.float32)
        if is_q4k:
            assert cols % 256 == 0, f"Q4_K_M requires cols divisible by 256, got {cols}"
            nblocks = cols // 256
            blocks = kernel_evo.quantize_q4_k(w)
            meta, words = pack_q4_k(blocks)
            # float64 reference from kernel_evo's ggml-layout dequantisation of the exact bytes
            w64 = kernel_evo.dequant_q4_k(blocks).astype(np.float64)
            scales_key, words_key = meta, words
        else:
            nblocks = cols // 32
            q, scale = kernel_evo.quantize_q4_0(w)
            scales_f16, words = pack_q4_0(q, scale)
            scales_key, words_key = scales_f16, words
            scales_f32 = scales_f16.astype(np.float32)
            # float64 reference from kernel_evo's dequantisation, using the f16-rounded stored scales
            w64 = kernel_evo.dequant_q4_0(q, scales_f32).astype(np.float64)
        x = (0.01 * rng.standard_normal(cols)).astype(np.float32)
        ref = w64 @ x.astype(np.float64)
        shape_data[(rows, cols)] = {
            "rows": rows, "cols": cols, "nblocks": nblocks,
            "scales": scales_key, "words": words_key, "x": x, "ref": ref,
        }
        del w, w64

    S = wgpu.ShaderStage.COMPUTE
    bgl_primary = device.create_bind_group_layout(entries=[
        {"binding": 0, "visibility": S, "buffer": {"type": "read-only-storage"}},
        {"binding": 1, "visibility": S, "buffer": {"type": "read-only-storage"}},
        {"binding": 2, "visibility": S, "buffer": {"type": "read-only-storage"}},
        {"binding": 3, "visibility": S, "buffer": {"type": "storage"}},
        {"binding": 4, "visibility": S, "buffer": {"type": "storage"}},
        {"binding": 5, "visibility": S, "buffer": {"type": "uniform"}},
    ])
    pl_primary = device.create_pipeline_layout(bind_group_layouts=[bgl_primary])
    bgl_reduce = device.create_bind_group_layout(entries=[
        {"binding": 0, "visibility": S, "buffer": {"type": "read-only-storage"}},
        {"binding": 1, "visibility": S, "buffer": {"type": "storage"}},
        {"binding": 2, "visibility": S, "buffer": {"type": "uniform"}},
    ])
    pl_reduce = device.create_pipeline_layout(bind_group_layouts=[bgl_reduce])

    def make_storage(data, extra_flags=0):
        raw = np.ascontiguousarray(data)
        buf = device.create_buffer(size=raw.nbytes,
                                   usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | extra_flags)
        device.queue.write_buffer(buf, 0, raw)
        return buf, raw.nbytes

    gpu_shapes = {}
    for sh, sd in shape_data.items():
        rows, cols, nblocks = sd["rows"], sd["cols"], sd["nblocks"]
        weight_bytes = int(kernel_evo.bytes_and_flops(sh, fmt)["weight_bytes"])
        copies = copies_for(weight_bytes) if shards_mode else 1
        scales_bufs, scales_sizes = [], []
        words_bufs, words_sizes = [], []
        for _ in range(copies):
            sb, ss = make_storage(sd["scales"])
            wb, ws = make_storage(sd["words"])
            scales_bufs.append(sb)
            scales_sizes.append(ss)
            words_bufs.append(wb)
            words_sizes.append(ws)
        x_buf, x_size = make_storage(sd["x"])
        partial_buf = device.create_buffer(size=max(rows * 8, 16) * 4,
                                           usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
                                                 | wgpu.BufferUsage.COPY_SRC)
        y_buf = device.create_buffer(size=rows * 4,
                                     usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
                                           | wgpu.BufferUsage.COPY_DST)
        params_bufs = {}
        primary_bgs = {}
        reduce_bgs = {}
        for split_k in SPLIT_K_VALUES:
            per_split = _per_split_blocks(nblocks, split_k)
            params = np.array([rows, cols, nblocks, per_split, split_k, 0, 0, 0], dtype=np.uint32)
            pbuf = device.create_buffer(size=params.nbytes,
                                        usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
            device.queue.write_buffer(pbuf, 0, params)
            params_bufs[split_k] = pbuf
            copy_bgs = []
            for c in range(copies):
                copy_bgs.append(device.create_bind_group(layout=bgl_primary, entries=[
                    {"binding": 0, "resource": {"buffer": scales_bufs[c], "offset": 0,
                                                "size": scales_sizes[c]}},
                    {"binding": 1, "resource": {"buffer": words_bufs[c], "offset": 0,
                                                "size": words_sizes[c]}},
                    {"binding": 2, "resource": {"buffer": x_buf, "offset": 0, "size": x_size}},
                    {"binding": 3, "resource": {"buffer": partial_buf, "offset": 0, "size": partial_buf.size}},
                    {"binding": 4, "resource": {"buffer": y_buf, "offset": 0, "size": y_buf.size}},
                    {"binding": 5, "resource": {"buffer": pbuf, "offset": 0, "size": pbuf.size}},
                ]))
            primary_bgs[split_k] = copy_bgs
            reduce_bgs[split_k] = device.create_bind_group(layout=bgl_reduce, entries=[
                {"binding": 0, "resource": {"buffer": partial_buf, "offset": 0, "size": partial_buf.size}},
                {"binding": 1, "resource": {"buffer": y_buf, "offset": 0, "size": y_buf.size}},
                {"binding": 2, "resource": {"buffer": pbuf, "offset": 0, "size": pbuf.size}},
            ])
        gpu_shapes[sh] = {
            "scales_bufs": scales_bufs, "words_bufs": words_bufs, "x_buf": x_buf,
            "partial_buf": partial_buf, "y_buf": y_buf, "params_bufs": params_bufs,
            "primary_bgs": primary_bgs, "reduce_bgs": reduce_bgs, "copies": copies,
        }

    # Reduction pipeline shared by all split_k > 1 variants.
    reduce_mod = device.create_shader_module(label="reduce", code=generate_reduce_wgsl())
    reduce_pipe = device.create_compute_pipeline(
        label="splitk_reduce", layout=pl_reduce,
        compute={"module": reduce_mod, "entry_point": "main"})

    # Timing query set + resolve buffer reused across all timings (warm-up + timed passes).
    n_total = N_WARMUP + N_TIMED
    query_set = device.create_query_set(type="timestamp", count=2 * n_total)
    resolve_buf = device.create_buffer(size=2 * n_total * 8,
                                       usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC)

    def dispatch_passes(encoder, pipeline, bg, split_k, rows, grid_x, ts_begin=None, ts_end=None):
        if split_k == 1:
            tw = None
            if ts_begin is not None or ts_end is not None:
                tw = {"query_set": query_set}
                if ts_begin is not None:
                    tw["beginning_of_pass_write_index"] = ts_begin
                if ts_end is not None:
                    tw["end_of_pass_write_index"] = ts_end
            p = encoder.begin_compute_pass(timestamp_writes=tw)
            p.set_pipeline(pipeline)
            p.set_bind_group(0, bg)
            p.dispatch_workgroups(grid_x, split_k, 1)
            p.end()
        else:
            tw1 = None
            if ts_begin is not None:
                tw1 = {"query_set": query_set, "beginning_of_pass_write_index": ts_begin}
            p = encoder.begin_compute_pass(timestamp_writes=tw1)
            p.set_pipeline(pipeline)
            p.set_bind_group(0, bg)
            p.dispatch_workgroups(grid_x, split_k, 1)
            p.end()
            tw2 = None
            if ts_end is not None:
                tw2 = {"query_set": query_set, "end_of_pass_write_index": ts_end}
            p = encoder.begin_compute_pass(timestamp_writes=tw2)
            p.set_pipeline(reduce_pipe)
            p.set_bind_group(0, gpu_shape["reduce_bgs"][split_k])
            p.dispatch_workgroups((rows + 255) // 256, 1, 1)
            p.end()

    gpu_shape = None  # set per shape around loops

    def time_variant(pipeline, v, sh):
        nonlocal gpu_shape
        rows, cols = sh
        gpu_shape = gpu_shapes[sh]
        bgs = gpu_shape["primary_bgs"][v["split_k"]]
        copies = gpu_shape["copies"]
        grid_x = (rows + v["rows_per_block"] - 1) // v["rows_per_block"]
        enc = device.create_command_encoder()
        for i in range(n_total):
            q0, q1 = 2 * i, 2 * i + 1
            bg = bgs[i % copies]
            dispatch_passes(enc, pipeline, bg, v["split_k"], rows, grid_x,
                            ts_begin=q0, ts_end=q1)
        enc.resolve_query_set(query_set, 0, 2 * n_total, resolve_buf, 0)
        device.queue.submit([enc.finish()])
        raw = np.frombuffer(device.queue.read_buffer(resolve_buf), dtype=np.uint64)
        ts = raw.reshape(n_total, 2)
        deltas_ms = (ts[:, 1].astype(np.float64) - ts[:, 0].astype(np.float64)) * (TIMESTAMP_PERIOD_NS / 1e6)
        timed = deltas_ms[N_WARMUP:]
        ms = float(np.median(timed))
        p10 = float(np.percentile(timed, 10))
        p90 = float(np.percentile(timed, 90))
        total_bytes = kernel_evo.bytes_and_flops((rows, cols), fmt, v["split_k"])["total_bytes"]
        gbps = total_bytes / (ms * 1e-3) / 1e9
        return {"ms": ms, "p10_ms": p10, "p90_ms": p90, "gbps": gbps}

    def check_variant(pipeline, v, sh):
        nonlocal gpu_shape
        rows, cols = sh
        gpu_shape = gpu_shapes[sh]
        bgs = gpu_shape["primary_bgs"][v["split_k"]]
        copies = gpu_shape["copies"]
        copy_ids = [0] if copies == 1 else [0, copies - 1]
        grid_x = (rows + v["rows_per_block"] - 1) // v["rows_per_block"]
        ref = shape_data[sh]["ref"]
        max_err = 0.0
        ok = True
        for ci in copy_ids:
            enc = device.create_command_encoder()
            dispatch_passes(enc, pipeline, bgs[ci], v["split_k"], rows, grid_x)
            device.queue.submit([enc.finish()])
            out = np.frombuffer(device.queue.read_buffer(gpu_shape["y_buf"]), dtype=np.float32)[:rows]
            err = float(np.max(np.abs(out.astype(np.float64) - ref)))
            ok = ok and bool(np.all(np.isfinite(out)) and err < ERROR_TOL)
            max_err = max(max_err, err)
        return max_err, ok

    # ---- build pipelines for every candidate variant ----
    pipelines = {}
    skipped = dict(skipped_summary)
    skipped["subgroups_naga_unsupported"] = 0
    subgroup_error = subgroup_error_note
    first_subgroup_fail = None
    for v in candidates:
        key = _variant_key(v)
        if v["subgroups"] and first_subgroup_fail is not None:
            skipped["subgroups_naga_unsupported"] += 1
            continue
        try:
            if is_q4k:
                code = generate_q4_k_wgsl(v["rows_per_block"], v["block_size"], v["split_k"],
                                          load_bytes=v["load_bytes"], f16_math=v["f16_math"],
                                          stage_x=bool(v.get("stage_x", False)))
            else:
                code = generate_wgsl(v["rows_per_block"], v["block_size"], v["split_k"],
                                     v["load_bytes"], subgroups=v["subgroups"], f16_math=v["f16_math"],
                                     stage_x=bool(v.get("stage_x", False)))
            mod = device.create_shader_module(label=f"gemv_{key}", code=code)
            pipe = device.create_compute_pipeline(
                label=f"gemv_{key}", layout=pl_primary,
                compute={"module": mod, "entry_point": "main"})
            pipelines[key] = pipe
        except Exception as exc:  # e.g. Naga rejects `enable subgroups;`
            if v["subgroups"]:
                skipped["subgroups_naga_unsupported"] += 1
                if first_subgroup_fail is None:
                    first_subgroup_fail = str(exc)
                    subgroup_error = first_subgroup_fail.splitlines()[0][:200] if first_subgroup_fail else "compile error"
            else:
                skipped.setdefault("compile_failed", 0)
                skipped["compile_failed"] += 1
                print(f"FAILED compile {key}: {str(exc)[:300].encode('ascii', 'replace').decode()}")

    runnable = [v for v in candidates if _variant_key(v) in pipelines]
    print(f"adapter: {info.get('device')} backend={info.get('backend_type')} "
          f"type={info.get('adapter_type')}")
    print(f"variants: mapped={len(candidates)} runnable={len(runnable)} skipped={skipped}")

    # ---- sweep (run 1: correctness + timing; run 2: timing only) ----
    def run_timing_sweep():
        res = {}
        for v in runnable:
            key = _variant_key(v)
            pipe = pipelines[key]
            for sh in shapes:
                if (key, sh) not in correctness:
                    continue
                res[(key, sh)] = time_variant(pipe, v, sh)
        return res

    # Brief untimed GPU warm-up so clocks are already near steady state for the first sweep
    # (otherwise the first variants in run 1 read 15-20% slow vs the identical run-2 re-run).
    if runnable:
        v0 = runnable[0]
        sh0 = shapes[0]
        gpu_shape = gpu_shapes[sh0]
        bgs0 = gpu_shape["primary_bgs"][v0["split_k"]]
        copies0 = gpu_shape["copies"]
        grid0 = (sh0[0] + v0["rows_per_block"] - 1) // v0["rows_per_block"]
        enc = device.create_command_encoder()
        for i in range(500):
            dispatch_passes(enc, pipelines[_variant_key(v0)], bgs0[i % copies0], v0["split_k"],
                            sh0[0], grid0)
        device.queue.submit([enc.finish()])
        device.queue.read_buffer(gpu_shape["y_buf"])  # wait for the warm-up submissions

    correctness = {}
    failures = []
    skipped_pairs = []
    for v in runnable:
        key = _variant_key(v)
        for sh in shapes:
            if _per_split_blocks(shape_data[sh]["nblocks"], v["split_k"]) < 1:
                skipped_pairs.append({"variant": v, "shape": _shape_name(*sh),
                                      "reason": "per_split_blocks_lt_1"})
                continue
            err, ok = check_variant(pipelines[key], v, sh)
            correctness[(key, sh)] = (err, ok)
            if not ok:
                failures.append({"variant": v, "shape": _shape_name(*sh), "max_abs_err": err})
                print(f"FAILED correctness {key} {_shape_name(*sh)} max_abs_err={err:.4g}")
    if shards_mode:
        skipped["per_split_blocks_lt_1"] = len(skipped_pairs)
    print(f"correctness: {sum(1 for e, ok in correctness.values() if ok)}/{len(correctness)} passed, "
          f"failed={len(failures)}")
    run1 = run_timing_sweep()
    print("run 1 done; running second full sweep ...")
    run2 = run_timing_sweep()

    # ---- copy-kernel ceiling on a buffer the size of 11008x4096 Q4_0 weights ----
    copy_bytes = 11008 * 4096 * 18 // 32
    copy_bytes = (copy_bytes + 15) // 16 * 16
    nvec = copy_bytes // 16
    copy_mod = device.create_shader_module(label="copy", code=generate_copy_wgsl())
    copy_pipe = device.create_compute_pipeline(
        label="copy", layout="auto", compute={"module": copy_mod, "entry_point": "main"})
    copy_src = device.create_buffer(size=copy_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
    copy_dst = device.create_buffer(size=copy_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    # Fill with incompressible random bytes: zero-initialised pages can be compressed/cached by the
    # iGPU memory path and would overstate the real copy bandwidth ceiling.
    fill = np.random.default_rng(12345).integers(0, 256, size=copy_bytes, dtype=np.uint8)
    device.queue.write_buffer(copy_src, 0, fill)
    del fill
    copy_bg = device.create_bind_group(layout=copy_pipe.get_bind_group_layout(0), entries=[
        {"binding": 0, "resource": {"buffer": copy_src, "offset": 0, "size": copy_bytes}},
        {"binding": 1, "resource": {"buffer": copy_dst, "offset": 0, "size": copy_bytes}},
    ])
    enc = device.create_command_encoder()
    for i in range(n_total):
        tw = {"query_set": query_set, "beginning_of_pass_write_index": 2 * i,
              "end_of_pass_write_index": 2 * i + 1}
        p = enc.begin_compute_pass(timestamp_writes=tw)
        p.set_pipeline(copy_pipe)
        p.set_bind_group(0, copy_bg)
        p.dispatch_workgroups((nvec + 255) // 256, 1, 1)
        p.end()
    enc.resolve_query_set(query_set, 0, 2 * n_total, resolve_buf, 0)
    device.queue.submit([enc.finish()])
    raw = np.frombuffer(device.queue.read_buffer(resolve_buf), dtype=np.uint64)
    ts = raw.reshape(n_total, 2)
    deltas_ms = (ts[:, 1].astype(np.float64) - ts[:, 0].astype(np.float64)) * (TIMESTAMP_PERIOD_NS / 1e6)
    timed = deltas_ms[N_WARMUP:]
    copy_ms = float(np.median(timed))
    copy_p10 = float(np.percentile(timed, 10))
    copy_p90 = float(np.percentile(timed, 90))
    # copy reads and writes the same size: 2 * bytes per dispatch is the standard copy ceiling.
    copy_gbps = 2.0 * copy_bytes / (copy_ms * 1e-3) / 1e9
    print(f"copy ceiling: {copy_bytes/1e6:.2f} MB, median {copy_ms:.4f} ms -> {copy_gbps:.1f} GB/s (read+write)")

    # ---- CSV output ----
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["format", "shape", "rows_per_block", "block_size", "split_k", "device",
                  "ms", "gbps", "max_abs_err", "ok",
                  "subgroups", "f16_math", "load_bytes", "p10_ms", "p90_ms",
                  "ms_run2", "gbps_run2", "p10_ms_run2", "p90_ms_run2", "run_diff_pct",
                  "stage_x"]
    if shards_mode:
        fieldnames[2:2] = ["base_shape", "shard"]
        fieldnames.append("copies")
    rows_out = []
    for v in runnable:
        key = _variant_key(v)
        for sh in shapes:
            if (key, sh) not in correctness:
                continue
            s1 = run1[(key, sh)]
            s2 = run2[(key, sh)]
            err, ok = correctness[(key, sh)]
            diff_pct = (s2["ms"] - s1["ms"]) / s1["ms"] * 100.0
            row = {
                "format": fmt, "shape": _shape_name(*sh),
                "rows_per_block": v["rows_per_block"], "block_size": v["block_size"],
                "split_k": v["split_k"], "device": DEVICE_ID,
                "ms": f"{s1['ms']:.6f}", "gbps": f"{s1['gbps']:.2f}",
                "max_abs_err": f"{err:.6g}", "ok": int(ok),
                "subgroups": int(v["subgroups"]), "f16_math": int(v["f16_math"]),
                "load_bytes": v["load_bytes"],
                "p10_ms": f"{s1['p10_ms']:.6f}", "p90_ms": f"{s1['p90_ms']:.6f}",
                "ms_run2": f"{s2['ms']:.6f}", "gbps_run2": f"{s2['gbps']:.2f}",
                "p10_ms_run2": f"{s2['p10_ms']:.6f}", "p90_ms_run2": f"{s2['p90_ms']:.6f}",
                "run_diff_pct": f"{diff_pct:+.2f}",
                "stage_x": int(bool(v.get("stage_x", False))),
            }
            if shards_mode:
                row["base_shape"] = shard_info[sh]["base_shape"]
                row["shard"] = shard_info[sh]["shard"]
                row["copies"] = gpu_shapes[sh]["copies"]
            rows_out.append(row)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)
    print(f"wrote {out_path} ({len(rows_out)} rows)")

    # ---- best per shape, roofline comparison, run-to-run diff ----
    profiles = kernel_evo.load_profiles()
    calibration = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))
    best = []
    for sh in shapes:
        candidates_best = [(v, run1[(_variant_key(v), sh)], run2[(_variant_key(v), sh)])
                           for v in runnable
                           if (_variant_key(v), sh) in correctness
                           and correctness[(_variant_key(v), sh)][1]]
        if not candidates_best:
            continue
        v, s1, s2 = min(candidates_best, key=lambda t: t[1]["ms"])
        pred = kernel_evo.roofline(sh, fmt, DEVICE_ID, profiles, calibration, v["split_k"])
        err_pct = (s1["ms"] / pred["roofline_ms"] - 1.0) * 100.0
        diff_pct = (s2["ms"] - s1["ms"]) / s1["ms"] * 100.0
        best.append({
            "shape": _shape_name(*sh),
            "variant": {k: v[k] for k in ("rows_per_block", "block_size", "split_k",
                                          "load_bytes", "subgroups", "f16_math")} | {
                "stage_x": bool(v.get("stage_x", False))},
            "ms": s1["ms"], "p10_ms": s1["p10_ms"], "p90_ms": s1["p90_ms"],
            "gbps": s1["gbps"], "max_abs_err": correctness[(_variant_key(v), sh)][0],
            "ms_run2": s2["ms"], "gbps_run2": s2["gbps"],
            "run_diff_pct": diff_pct,
            "roofline_ms": pred["roofline_ms"],
            "roofline_bw_eff_gbs": pred["bw_eff_gbs"],
            "error_pct": err_pct,
        })
        print(f"best {_shape_name(*sh)}: {v['rows_per_block']}rpb/{v['block_size']}wg/sk{v['split_k']}"
              f"/ld{v['load_bytes']}/sg{int(v['subgroups'])}/f16{int(v['f16_math'])}"
              f"/sx{int(v.get('stage_x', False))}  "
              f"{s1['ms']:.4f} ms (p10 {s1['p10_ms']:.4f}, p90 {s1['p90_ms']:.4f})  "
              f"{s1['gbps']:.1f} GB/s  run2 {s2['ms']:.4f} ms ({diff_pct:+.2f}%)  "
              f"roofline {pred['roofline_ms']:.4f} ms ({err_pct:+.1f}%)")

    summary = {
        "format": fmt,
        "device": DEVICE_ID,
        "adapter": {k: str(val) for k, val in info.items()},
        "requested_features": need,
        "timestamp_period_ns": TIMESTAMP_PERIOD_NS,
        "timestamp_period_note": TIMESTAMP_PERIOD_NOTE,
        "warmup": N_WARMUP, "timed": N_TIMED,
        "mapped_variants": len(candidates),
        "runnable_variants": len(runnable),
        "skipped": skipped,
        "subgroup_error": subgroup_error,
        "failed_correctness": failures,
        "copy_ceiling": {
            "shape": f"11008x4096 {fmt} weights",
            "buffer_bytes": copy_bytes,
            "ms": copy_ms, "p10_ms": copy_p10, "p90_ms": copy_p90,
            "gbps_read_plus_write": copy_gbps,
            "gbps_one_way": copy_gbps / 2.0,
        },
        "best_per_shape": best,
    }
    if shards_mode:
        def row_entry(v, sh, s1, s2):
            return {
                "variant": {k: v[k] for k in ("rows_per_block", "block_size", "split_k",
                                              "load_bytes", "subgroups", "f16_math")} | {
                    "stage_x": bool(v.get("stage_x", False))},
                "ms": s1["ms"], "p10_ms": s1["p10_ms"], "p90_ms": s1["p90_ms"],
                "gbps": s1["gbps"],
                "max_abs_err": correctness[(_variant_key(v), sh)][0],
                "ms_run2": s2["ms"], "gbps_run2": s2["gbps"],
                "run_diff_pct": (s2["ms"] - s1["ms"]) / s1["ms"] * 100.0,
            }

        best1_per_shape = {}
        bestall_per_shape = {}
        for sh in shapes:
            good = [(v, run1[(_variant_key(v), sh)], run2[(_variant_key(v), sh)])
                    for v in runnable
                    if (_variant_key(v), sh) in correctness
                    and correctness[(_variant_key(v), sh)][1]]
            if not good:
                continue
            good1 = [t for t in good if t[0]["split_k"] == 1]
            if good1:
                v, s1, s2 = min(good1, key=lambda t: t[1]["ms"])
                best1_per_shape[sh] = row_entry(v, sh, s1, s2)
            v, s1, s2 = min(good, key=lambda t: t[1]["ms"])
            bestall_per_shape[sh] = row_entry(v, sh, s1, s2)
        full_split1 = {}
        for sh in shapes:
            info = shard_info[sh]
            if info["shard"] == 1 and sh in best1_per_shape:
                full_split1[info["base_shape"]] = best1_per_shape[sh]["gbps"]
        shard_results = []
        for sh in shapes:
            if sh not in best1_per_shape or sh not in bestall_per_shape:
                continue
            info = shard_info[sh]
            b1 = best1_per_shape[sh]
            ball = bestall_per_shape[sh]
            full_gbps = full_split1[info["base_shape"]]
            shard_results.append({
                "base_shape": info["base_shape"],
                "shard": info["shard"],
                "shape": _shape_name(*sh),
                "rows": sh[0], "cols": sh[1],
                "copies": gpu_shapes[sh]["copies"],
                "best_split1": b1,
                "best_overall": ball,
                "retention_vs_full": b1["gbps"] / full_gbps,
                "splitk_recovery_pct": (ball["gbps"] / b1["gbps"] - 1.0) * 100.0,
            })
            print(f"shard {info['base_shape']} /{info['shard']} ({_shape_name(*sh)}): "
                  f"split1 {b1['gbps']:.1f} GB/s, best {ball['gbps']:.1f} GB/s "
                  f"(sk{ball['variant']['split_k']}), retention {b1['gbps']/full_gbps:.3f}, "
                  f"split-K {((ball['gbps']/b1['gbps']-1)*100):+.1f}%")
        summary["shard_results"] = shard_results
    summary_path = out_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")
    if failures:
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run WGSL Q4_0 / Q4_K_M GEMV variants on the local GPU")
    ap.add_argument("--quick", action="store_true", help="2 variants, 1 shape smoke test")
    ap.add_argument("--shards", action="store_true",
                    help="tensor-parallel shard sweep: 12 row-split shapes, L2 rotation, split-K 1/2/4/8")
    ap.add_argument("--fused", action="store_true",
                    help="fused vs separate shard launches: full / separate n dispatches / fused one dispatch")
    ap.add_argument("--format", choices=("q4_0", "q4_k"), default="q4_0",
                    help="quantised weight format (default q4_0; q4_k runs Q4_K_M)")
    ap.add_argument("--out", default=None, help="output CSV path")
    args = ap.parse_args(argv)
    if args.shards and args.fused:
        ap.error("--shards and --fused are separate modes; choose one")
    fmt = "Q4_K_M" if args.format == "q4_k" else "Q4_0"
    args.fmt = fmt
    args.out = str(resolve_out_path(args.quick, args.out, fmt, shards=args.shards, fused=args.fused))
    if args.fused:
        gpu_main_fused(args)
    else:
        gpu_main(args)


if __name__ == "__main__":
    main()
