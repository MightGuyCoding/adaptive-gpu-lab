"""--fused mode driver: one dispatch for all row shards vs n separate shard dispatches."""
from __future__ import annotations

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

import kernel_evo  # noqa: E402
from gemv_grid import (  # noqa: E402
    DEVICE_ID,
    ERROR_TOL,
    N_TIMED,
    N_WARMUP,
    QUICK_FUSED_VARIANTS,
    SHAPES,
    TIMESTAMP_PERIOD_NS,
    TIMESTAMP_PERIOD_NOTE,
    _shape_name,
    _variant_key,
    copies_for,
    fused_shard_offset,
    fused_shard_shape,
    wgsl_fused_variants,
)
from gemv_pack import pack_q4_0, pack_q4_k  # noqa: E402
from gemv_wgsl import generate_copy_wgsl, generate_q4_k_wgsl, generate_wgsl  # noqa: E402

def gpu_main_fused(args):
    """--fused mode: compare one full dispatch, n separate shard dispatches, and one fused dispatch."""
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
    if args.quick:
        bases = ((4096, 4096),)
        divisors = (6,)
        candidates = []
        for v in QUICK_FUSED_VARIANTS:
            candidates.append({
                "format": fmt, "rows_per_block": v["rows_per_block"],
                "block_size": v["block_size"], "split_k": 1, "load_bytes": 16,
                "vec_dot": "fp32", "subgroups": False, "f16_math": False,
                "stage_x": bool(v["stage_x"]),
            })
    else:
        bases = SHAPES
        divisors = (2, 3, 6)
        candidates = wgsl_fused_variants(fmt)

    tasks = []
    for base in bases:
        tasks.append((base, 1, "full"))
        for n in divisors:
            for mode in ("separate", "fused"):
                tasks.append((base, n, mode))

    # ---- per-base host data + GPU buffers (n shards are contiguous rows of the base matrix) ----
    rng = np.random.default_rng(2026)
    base_data = {}
    for base_rows, base_cols in bases:
        w = rng.standard_normal((base_rows, base_cols), dtype=np.float32)
        if is_q4k:
            assert base_cols % 256 == 0, f"Q4_K_M requires cols divisible by 256, got {base_cols}"
            nblocks = base_cols // 256
            blocks = kernel_evo.quantize_q4_k(w)
            meta, words = pack_q4_k(blocks)
            w64 = kernel_evo.dequant_q4_k(blocks).astype(np.float64)
            plane0, plane1 = meta, words
        else:
            nblocks = base_cols // 32
            q, scale = kernel_evo.quantize_q4_0(w)
            scales_f16, words = pack_q4_0(q, scale)
            plane0, plane1 = scales_f16, words
            w64 = kernel_evo.dequant_q4_0(q, scales_f16.astype(np.float32)).astype(np.float64)
        x = (0.01 * rng.standard_normal(base_cols)).astype(np.float32)
        ref = w64 @ x.astype(np.float64)
        base_data[(base_rows, base_cols)] = {
            "rows": base_rows, "cols": base_cols, "nblocks": nblocks,
            "plane0": plane0, "plane1": plane1, "x": x, "ref": ref,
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

    def make_storage(data, extra_flags=0):
        raw = np.ascontiguousarray(data)
        buf = device.create_buffer(size=raw.nbytes,
                                   usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | extra_flags)
        device.queue.write_buffer(buf, 0, raw)
        return buf, raw.nbytes

    gpu_shapes = {}
    for base in bases:
        base_rows, base_cols = base
        sd = base_data[base]
        nblocks = sd["nblocks"]
        weight_bytes = int(kernel_evo.bytes_and_flops(base, fmt, 1)["weight_bytes"])
        copies = copies_for(weight_bytes)
        plane0_bufs, plane0_sizes = [], []
        plane1_bufs, plane1_sizes = [], []
        for _ in range(copies):
            b0, s0 = make_storage(sd["plane0"])
            b1, s1 = make_storage(sd["plane1"])
            plane0_bufs.append(b0)
            plane0_sizes.append(s0)
            plane1_bufs.append(b1)
            plane1_sizes.append(s1)
        x_buf, x_size = make_storage(sd["x"])
        partial_buf = device.create_buffer(size=max(base_rows * 8, 16) * 4,
                                           usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
                                                 | wgpu.BufferUsage.COPY_SRC)
        y_buf = device.create_buffer(size=base_rows * 4,
                                     usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
                                           | wgpu.BufferUsage.COPY_DST)

        def make_params(rows_v, shard_rows_v, row_offset_v):
            arr = np.array([rows_v, base_cols, nblocks, nblocks, 1,
                            shard_rows_v, row_offset_v, 0], dtype=np.uint32)
            buf = device.create_buffer(size=arr.nbytes,
                                       usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
            device.queue.write_buffer(buf, 0, arr)
            return buf

        def make_bg(c, pbuf):
            return device.create_bind_group(layout=bgl_primary, entries=[
                {"binding": 0, "resource": {"buffer": plane0_bufs[c], "offset": 0,
                                            "size": plane0_sizes[c]}},
                {"binding": 1, "resource": {"buffer": plane1_bufs[c], "offset": 0,
                                            "size": plane1_sizes[c]}},
                {"binding": 2, "resource": {"buffer": x_buf, "offset": 0, "size": x_size}},
                {"binding": 3, "resource": {"buffer": partial_buf, "offset": 0, "size": partial_buf.size}},
                {"binding": 4, "resource": {"buffer": y_buf, "offset": 0, "size": y_buf.size}},
                {"binding": 5, "resource": {"buffer": pbuf, "offset": 0, "size": pbuf.size}},
            ])

        pbuf_full = make_params(base_rows, 0, 0)
        full_bgs = [make_bg(c, pbuf_full) for c in range(copies)]
        fused_bgs = {}
        sep_bgs = {}
        layouts = {}
        for n in divisors:
            r, last = fused_shard_shape(base_rows, n)
            layouts[n] = (r, last)
            pbuf_fused = make_params(base_rows, r, 0)
            fused_bgs[n] = [make_bg(c, pbuf_fused) for c in range(copies)]
            sep_bgs[n] = []
            for c in range(copies):
                shard_bgs = []
                for s in range(n):
                    count = last if s == n - 1 else r
                    pbuf_s = make_params(count, 0, fused_shard_offset(s, r))
                    shard_bgs.append(make_bg(c, pbuf_s))
                sep_bgs[n].append(shard_bgs)
        gpu_shapes[base] = {
            "copies": copies, "layouts": layouts,
            "full_bgs": full_bgs, "fused_bgs": fused_bgs, "sep_bgs": sep_bgs,
            "x_buf": x_buf, "partial_buf": partial_buf, "y_buf": y_buf,
        }

    n_total = N_WARMUP + N_TIMED
    query_set = device.create_query_set(type="timestamp", count=2 * n_total)
    resolve_buf = device.create_buffer(size=2 * n_total * 8,
                                       usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC)

    def dispatch_pass(enc, pipeline, bg, grid_x, grid_y, ts_begin=None, ts_end=None):
        tw = None
        if ts_begin is not None or ts_end is not None:
            tw = {"query_set": query_set}
            if ts_begin is not None:
                tw["beginning_of_pass_write_index"] = ts_begin
            if ts_end is not None:
                tw["end_of_pass_write_index"] = ts_end
        p = enc.begin_compute_pass(timestamp_writes=tw)
        p.set_pipeline(pipeline)
        p.set_bind_group(0, bg)
        p.dispatch_workgroups(grid_x, grid_y, 1)
        p.end()

    # ---- build non-fused (full / separate) and fused pipelines for every candidate variant ----
    pipelines = {}
    skipped = {"generator_rejected": 0, "compile_failed": 0}
    skipped_variants = []
    for v in candidates:
        key = _variant_key(v)
        try:
            if is_q4k:
                code_nf = generate_q4_k_wgsl(v["rows_per_block"], v["block_size"], v["split_k"],
                                             load_bytes=v["load_bytes"], f16_math=v["f16_math"],
                                             stage_x=bool(v.get("stage_x", False)), fused=False)
                code_f = generate_q4_k_wgsl(v["rows_per_block"], v["block_size"], v["split_k"],
                                            load_bytes=v["load_bytes"], f16_math=v["f16_math"],
                                            stage_x=bool(v.get("stage_x", False)), fused=True)
            else:
                code_nf = generate_wgsl(v["rows_per_block"], v["block_size"], v["split_k"],
                                        v["load_bytes"], subgroups=v["subgroups"], f16_math=v["f16_math"],
                                        stage_x=bool(v.get("stage_x", False)), fused=False)
                code_f = generate_wgsl(v["rows_per_block"], v["block_size"], v["split_k"],
                                       v["load_bytes"], subgroups=v["subgroups"], f16_math=v["f16_math"],
                                       stage_x=bool(v.get("stage_x", False)), fused=True)
        except Exception as exc:
            skipped["generator_rejected"] += 1
            skipped_variants.append({"variant": v, "reason": "generator_rejected",
                                     "error": str(exc)[:200]})
            continue
        try:
            mod_nf = device.create_shader_module(label=f"gemv_nf_{key}", code=code_nf)
            pipe_nf = device.create_compute_pipeline(
                label=f"gemv_nf_{key}", layout=pl_primary,
                compute={"module": mod_nf, "entry_point": "main"})
            mod_f = device.create_shader_module(label=f"gemv_f_{key}", code=code_f)
            pipe_f = device.create_compute_pipeline(
                label=f"gemv_f_{key}", layout=pl_primary,
                compute={"module": mod_f, "entry_point": "main"})
            pipelines[key] = (pipe_nf, pipe_f)
        except Exception as exc:
            skipped["compile_failed"] += 1
            skipped_variants.append({"variant": v, "reason": "compile_failed",
                                     "error": str(exc)[:300]})
            print(f"FAILED compile {key}: {str(exc)[:300].encode('ascii', 'replace').decode()}")

    runnable = [v for v in candidates if _variant_key(v) in pipelines]
    print(f"adapter: {info.get('device')} backend={info.get('backend_type')} "
          f"type={info.get('adapter_type')}")
    print(f"fused variants: mapped={len(candidates)} runnable={len(runnable)} skipped={skipped}")

    def task_grid(v, base, n, mode):
        rows, cols = base
        q = v["rows_per_block"]
        if mode == "full":
            return (rows + q - 1) // q, 1
        r, _last = fused_shard_shape(rows, n)
        if mode == "fused":
            return (r + q - 1) // q, n
        raise AssertionError(mode)

    def encode_task(enc, pipes, g, v, task, copy_idx, ts_begin=None, ts_end=None):
        pipe_nf, pipe_f = pipes
        base, n, mode = task
        rows, _cols = base
        q = v["rows_per_block"]
        if mode == "full":
            gx, gy = task_grid(v, base, n, mode)
            dispatch_pass(enc, pipe_nf, g["full_bgs"][copy_idx], gx, gy,
                          ts_begin=ts_begin, ts_end=ts_end)
        elif mode == "fused":
            gx, gy = task_grid(v, base, n, mode)
            dispatch_pass(enc, pipe_f, g["fused_bgs"][n][copy_idx], gx, gy,
                          ts_begin=ts_begin, ts_end=ts_end)
        else:
            r, last = fused_shard_shape(rows, n)
            for s in range(n):
                count = last if s == n - 1 else r
                gx = (count + q - 1) // q
                bg = g["sep_bgs"][n][copy_idx][s]
                dispatch_pass(enc, pipe_nf, bg, gx, 1,
                              ts_begin=ts_begin if s == 0 else None,
                              ts_end=ts_end if s == n - 1 else None)

    # Brief untimed GPU warm-up so clocks are near steady state before the first sweep.
    if runnable:
        v0 = runnable[0]
        base0 = bases[0]
        g0 = gpu_shapes[base0]
        enc = device.create_command_encoder()
        for i in range(500):
            encode_task(enc, pipelines[_variant_key(v0)], g0, v0, (base0, 1, "full"),
                        i % g0["copies"])
        device.queue.submit([enc.finish()])
        device.queue.read_buffer(g0["y_buf"])

    # ---- correctness: every mode/variant/task vs float64 on copy 0 and the last copy ----
    correctness = {}
    failures = []
    for v in runnable:
        key = _variant_key(v)
        pipes = pipelines[key]
        for task in tasks:
            base, n, mode = task
            g = gpu_shapes[base]
            copies = g["copies"]
            copy_ids = [0] if copies == 1 else [0, copies - 1]
            ref = base_data[base]["ref"]
            rows = base[0]
            max_err = 0.0
            ok = True
            for ci in copy_ids:
                enc = device.create_command_encoder()
                encode_task(enc, pipes, g, v, task, ci)
                device.queue.submit([enc.finish()])
                out = np.frombuffer(device.queue.read_buffer(g["y_buf"]), dtype=np.float32)[:rows]
                err = float(np.max(np.abs(out.astype(np.float64) - ref)))
                ok = ok and bool(np.all(np.isfinite(out)) and err < ERROR_TOL)
                max_err = max(max_err, err)
            correctness[(key, task)] = (max_err, ok)
            if not ok:
                failures.append({"variant": v, "task": {"base_shape": _shape_name(*base),
                                                        "n": n, "mode": mode},
                                 "max_abs_err": max_err})
                print(f"FAILED correctness {key} {_shape_name(*base)} n={n} {mode} "
                      f"max_abs_err={max_err:.4g}")
    print(f"correctness: {sum(1 for e, ok in correctness.values() if ok)}/{len(correctness)} passed, "
          f"failed={len(failures)}")

    def time_task(v, task):
        key = _variant_key(v)
        pipes = pipelines[key]
        base, n, mode = task
        g = gpu_shapes[base]
        rows, cols = base
        copies = g["copies"]
        total_bytes = kernel_evo.bytes_and_flops((rows, cols), fmt, 1)["total_bytes"]
        enc = device.create_command_encoder()
        for i in range(n_total):
            q0, q1 = 2 * i, 2 * i + 1
            encode_task(enc, pipes, g, v, task, i % copies, ts_begin=q0, ts_end=q1)
        enc.resolve_query_set(query_set, 0, 2 * n_total, resolve_buf, 0)
        device.queue.submit([enc.finish()])
        raw = np.frombuffer(device.queue.read_buffer(resolve_buf), dtype=np.uint64)
        ts = raw.reshape(n_total, 2)
        deltas_ms = (ts[:, 1].astype(np.float64) - ts[:, 0].astype(np.float64)) * (TIMESTAMP_PERIOD_NS / 1e6)
        timed = deltas_ms[N_WARMUP:]
        ms = float(np.median(timed))
        p10 = float(np.percentile(timed, 10))
        p90 = float(np.percentile(timed, 90))
        gbps = total_bytes / (ms * 1e-3) / 1e9
        return {"ms": ms, "p10_ms": p10, "p90_ms": p90, "gbps": gbps}

    def run_timing_sweep():
        res = {}
        for v in runnable:
            key = _variant_key(v)
            for task in tasks:
                if (key, task) not in correctness:
                    continue
                res[(key, task)] = time_task(v, task)
        return res

    run1 = run_timing_sweep()
    print("run 1 done; running second full sweep ...")
    run2 = run_timing_sweep()

    # ---- copy-kernel ceiling (same buffer and timing rules as the non-fused sweep) ----
    copy_bytes = 11008 * 4096 * 18 // 32
    copy_bytes = (copy_bytes + 15) // 16 * 16
    nvec = copy_bytes // 16
    copy_mod = device.create_shader_module(label="copy", code=generate_copy_wgsl())
    copy_pipe = device.create_compute_pipeline(
        label="copy", layout="auto", compute={"module": copy_mod, "entry_point": "main"})
    copy_src = device.create_buffer(size=copy_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
    copy_dst = device.create_buffer(size=copy_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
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
    copy_gbps = 2.0 * copy_bytes / (copy_ms * 1e-3) / 1e9
    print(f"copy ceiling: {copy_bytes/1e6:.2f} MB, median {copy_ms:.4f} ms -> {copy_gbps:.1f} GB/s (read+write)")

    # ---- CSV output ----
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["format", "shape", "rows_per_block", "block_size", "split_k", "device",
                  "ms", "gbps", "max_abs_err", "ok",
                  "subgroups", "f16_math", "load_bytes", "p10_ms", "p90_ms",
                  "ms_run2", "gbps_run2", "p10_ms_run2", "p90_ms_run2", "run_diff_pct",
                  "stage_x", "base_shape", "n", "mode", "shard_rows", "copies", "per_dispatch_ms"]
    rows_out = []
    for v in runnable:
        key = _variant_key(v)
        for task in tasks:
            if (key, task) not in correctness:
                continue
            base, n, mode = task
            s1 = run1[(key, task)]
            s2 = run2[(key, task)]
            err, ok = correctness[(key, task)]
            diff_pct = (s2["ms"] - s1["ms"]) / s1["ms"] * 100.0
            rows, cols = base
            if mode == "full":
                shard_rows = rows
            else:
                shard_rows, _last = fused_shard_shape(rows, n)
            per_dispatch_ms = s1["ms"] / n if mode == "separate" else s1["ms"]
            rows_out.append({
                "format": fmt, "shape": _shape_name(rows, cols),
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
                "base_shape": _shape_name(rows, cols),
                "n": n, "mode": mode, "shard_rows": shard_rows,
                "copies": gpu_shapes[base]["copies"],
                "per_dispatch_ms": f"{per_dispatch_ms:.6f}",
            })
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)
    print(f"wrote {out_path} ({len(rows_out)} rows)")

    # ---- JSON summary per (base, n): best full / separate / fused rows and ratios ----
    def best_for(task):
        good = [(v, run1[(_variant_key(v), task)], run2[(_variant_key(v), task)])
                for v in runnable
                if (_variant_key(v), task) in correctness and correctness[(_variant_key(v), task)][1]]
        if not good:
            return None
        v, s1, s2 = min(good, key=lambda t: t[1]["ms"])
        base, n, mode = task
        return {
            "mode": mode,
            "variant": {k: v[k] for k in ("rows_per_block", "block_size", "split_k",
                                          "load_bytes", "subgroups", "f16_math")} | {
                "stage_x": bool(v.get("stage_x", False))},
            "ms": s1["ms"], "p10_ms": s1["p10_ms"], "p90_ms": s1["p90_ms"],
            "gbps": s1["gbps"],
            "max_abs_err": correctness[(_variant_key(v), task)][0],
            "ms_run2": s2["ms"], "p10_ms_run2": s2["p10_ms"], "p90_ms_run2": s2["p90_ms"],
            "gbps_run2": s2["gbps"],
            "run_diff_pct": (s2["ms"] - s1["ms"]) / s1["ms"] * 100.0,
            "per_dispatch_ms": s1["ms"] / n if mode == "separate" else s1["ms"],
        }

    fused_results = []
    for base in bases:
        base_full = best_for((base, 1, "full"))
        for n in divisors:
            best_sep = best_for((base, n, "separate"))
            best_fused = best_for((base, n, "fused"))
            if base_full is None or best_sep is None or best_fused is None:
                continue
            r, last = fused_shard_shape(base[0], n)
            sep_ms, fused_ms, full_ms = best_sep["ms"], best_fused["ms"], base_full["ms"]
            recovered = None
            if sep_ms > full_ms:
                recovered = (sep_ms - fused_ms) / (sep_ms - full_ms) * 100.0
            entry = {
                "base_shape": _shape_name(*base),
                "base_rows": base[0], "base_cols": base[1],
                "n": n, "shard_rows": r, "last_shard_rows": last,
                "copies": gpu_shapes[base]["copies"],
                "full": base_full,
                "separate": best_sep,
                "fused": best_fused,
                "fused_vs_separate_pct": (best_fused["gbps"] / best_sep["gbps"] - 1.0) * 100.0,
                "fused_vs_full_pct": (best_fused["gbps"] / base_full["gbps"] - 1.0) * 100.0,
                "launch_cost_recovered_pct": recovered,
            }
            fused_results.append(entry)
            rec_s = f"{recovered:+.1f}%" if recovered is not None else "null"
            print(f"fused {entry['base_shape']} n={n}: full {base_full['gbps']:.1f} GB/s, "
                  f"separate {best_sep['gbps']:.1f} GB/s (per dispatch {sep_ms/n:.4f} ms), "
                  f"fused {best_fused['gbps']:.1f} GB/s, "
                  f"fused-vs-sep {entry['fused_vs_separate_pct']:+.1f}%, "
                  f"fused-vs-full {entry['fused_vs_full_pct']:+.1f}%, "
                  f"launch cost recovered {rec_s}")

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
        "skipped_variants": skipped_variants,
        "failed_correctness": failures,
        "copy_ceiling": {
            "shape": f"11008x4096 {fmt} weights",
            "buffer_bytes": copy_bytes,
            "ms": copy_ms, "p10_ms": copy_p10, "p90_ms": copy_p90,
            "gbps_read_plus_write": copy_gbps,
            "gbps_one_way": copy_gbps / 2.0,
        },
        "fused_results": fused_results,
    }
    summary_path = out_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")
    if failures:
        raise SystemExit(1)
