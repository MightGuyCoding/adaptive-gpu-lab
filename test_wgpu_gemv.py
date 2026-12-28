"""CPU checks for kernels/wgpu_gemv.py: repacking round-trip and WGSL generation (no GPU needed)."""
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import kernel_evo

ROOT = Path(__file__).parent
KERNELS = ROOT / "kernels"
if str(KERNELS) not in sys.path:
    sys.path.insert(0, str(KERNELS))

import wgpu_gemv  # noqa: E402


class WgpuGemvTests(unittest.TestCase):
    def test_pack_unpack_round_trip_matches_kernel_evo_dequant(self):
        rows, cols = 64, 512
        rng = np.random.default_rng(2026)
        w = rng.standard_normal((rows, cols), dtype=np.float32)
        q, scale = kernel_evo.quantize_q4_0(w)
        scales_f16, words = wgpu_gemv.pack_q4_0(q, scale)
        nblocks = cols // 32
        self.assertEqual(scales_f16.dtype, np.float16)
        self.assertEqual(scales_f16.shape, (rows, nblocks))
        self.assertEqual(words.dtype, np.uint32)
        self.assertEqual(words.shape, (rows * nblocks * 4,))
        # Aligned planes still total 18 bytes per 32-weight block, same as ggml Q4_0.
        self.assertEqual(scales_f16.nbytes + words.nbytes, rows * cols * 18 // 32)
        q_back = wgpu_gemv.unpack_q4_0(words, rows, cols)
        self.assertEqual(q_back.dtype, np.int8)
        np.testing.assert_array_equal(q_back, q)
        # Dequantising the round-tripped packed layout matches kernel_evo.dequant_q4_0.
        ref = kernel_evo.dequant_q4_0(q, scales_f16.astype(np.float32))
        got = kernel_evo.dequant_q4_0(q_back, scales_f16.astype(np.float32))
        np.testing.assert_array_equal(got, ref)
        # Byte j low nibble = weight j, high nibble = weight j + 16 (unsigned q + 8).
        first = np.asarray(q[0, :32], dtype=np.int16) + 8
        word0 = int(words[0])
        for j in range(4):
            byte = (word0 >> (8 * j)) & 0xFF
            self.assertEqual(byte & 0x0F, int(first[j]))
            self.assertEqual(byte >> 4, int(first[j + 16]))

    def test_q4_k_pack_unpack_round_trip_bit_for_bit(self):
        rows, cols = 32, 1024  # 256-weight blocks; cols must be divisible by 256
        rng = np.random.default_rng(2026)
        w = rng.standard_normal((rows, cols), dtype=np.float32)
        blocks = kernel_evo.quantize_q4_k(w)
        nb = cols // 256
        meta, words = wgpu_gemv.pack_q4_k(blocks)
        self.assertEqual(meta.dtype, np.uint32)
        self.assertEqual(words.dtype, np.uint32)
        self.assertEqual(meta.shape, (rows, nb, 4))
        self.assertEqual(words.shape, (rows, nb, 32))
        # Aligned planes still total 144 bytes per 256-weight block, same as ggml Q4_K.
        self.assertEqual(meta.nbytes + words.nbytes, rows * nb * 144)
        self.assertEqual(meta.nbytes + words.nbytes, rows * cols * 144 // 256)
        # Word 0 holds fp16 d in the low half, fp16 dmin in the high half.
        self.assertEqual(int(meta[0, 0, 0]) & 0xFFFF,
                         int(np.asarray(blocks["d"][0, 0], dtype=np.float16).view(np.uint16)))
        self.assertEqual(int(meta[0, 0, 0]) >> 16,
                         int(np.asarray(blocks["dmin"][0, 0], dtype=np.float16).view(np.uint16)))
        back = wgpu_gemv.unpack_q4_k(meta, words, rows, nb)
        for key in ("d", "dmin", "scales", "qs"):
            np.testing.assert_array_equal(back[key], blocks[key])
        ref = kernel_evo.dequant_q4_k(blocks)
        got = kernel_evo.dequant_q4_k(back)
        np.testing.assert_array_equal(got, ref)  # bit-for-bit
        self.assertEqual(got.dtype, np.float32)

    def test_q4_k_scale_min_decode_matches_get_scale_min_k4(self):
        # The WGSL decoder uses the same byte masks/shifts as kernel_evo.get_scale_min_k4;
        # check a packed set of 6-bit values round-trips through kernel_evo's packer.
        scales = np.zeros((1, 1, 12), dtype=np.uint8)
        sc = np.array([1, 5, 17, 63, 2, 9, 33, 48], dtype=np.int64)
        mm = np.array([0, 3, 31, 62, 7, 12, 27, 50], dtype=np.int64)
        for j in range(4):
            scales[..., j] = sc[j].astype(np.uint8)
            scales[..., j + 4] = mm[j].astype(np.uint8)
        for j in range(4, 8):
            ls, lm = sc[j].astype(np.uint8), mm[j].astype(np.uint8)
            scales[..., j + 4] = (ls & 0x0F) | ((lm & 0x0F) << 4)
            scales[..., j - 4] |= ((ls >> 4) << 6)
            scales[..., j] |= ((lm >> 4) << 6)
        for j in range(8):
            got_sc, got_m = kernel_evo.get_scale_min_k4(scales, j)
            self.assertEqual(int(got_sc[0, 0]), int(sc[j]))
            self.assertEqual(int(got_m[0, 0]), int(mm[j]))

    def test_q4_k_wgsl_generation(self):
        code = wgpu_gemv.generate_q4_k_wgsl(4, 128, 1, load_bytes=16, f16_math=False,
                                            stage_x=False)
        self.assertIn("Q4_K_M GEMV", code)
        self.assertIn("@workgroup_size(128)", code)
        self.assertIn("var<storage, read> qmeta: array<u32>;", code)
        self.assertIn("var<storage, read> qs: array<u32>;", code)
        self.assertIn("array<vec4<f32>>", code)
        self.assertIn("unpack2x16float", code)
        self.assertIn("fn scale_min_k4(", code)
        self.assertIn("byte12", code)
        self.assertIn("let his = (sub & 1u) * 4u;", code)
        self.assertIn("kb = kb + 4u;", code)
        self.assertIn("let sub = lane & 7u;", code)
        self.assertIn("enable f16;", code)
        self.assertIn("y[row] = total;", code)
        self.assertNotIn("partial[row", code)
        self.assertNotIn("stage_x=True", code)
        self.assertIn("d1 * sumqx - m1 * sumx", code)

        staged = wgpu_gemv.generate_q4_k_wgsl(16, 256, 1, load_bytes=16, f16_math=False,
                                             stage_x=True)
        self.assertIn("stage_x=True", staged)
        self.assertIn("var<workgroup> x_tile: array<f32, 1024>;", staged)
        self.assertIn("block_dot_staged_q4k", staged)
        self.assertIn("x_tile[992u + l]", staged)
        self.assertIn("let kb = tile_base + lane / 8u;", staged)
        self.assertIn("tile_base = tile_base + 4u;", staged)
        self.assertIn("let row1 = row_base + 8u + warp;", staged)
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_q4_k_wgsl(16, 256, 2, stage_x=True)

        f16 = wgpu_gemv.generate_q4_k_wgsl(8, 128, 2, load_bytes=16, f16_math=True,
                                           stage_x=False)
        self.assertIn("f16_math=True", f16)
        self.assertIn("partial[row * 2u + wid.y] = total;", f16)
        self.assertIn("d1h = f16(d) * f16(f32(sm.x));", f16)
        self.assertIn("f16(", f16)

        code8 = wgpu_gemv.generate_q4_k_wgsl(4, 128, 1, load_bytes=8, f16_math=False)
        self.assertIn("array<vec2<f32>>", code8)
        self.assertIn("xw0a", code8)

    def test_q4_k_variant_grid_small_and_unique(self):
        variants = wgpu_gemv.wgsl_q4_k_variants()
        self.assertLessEqual(len(variants), 48)
        self.assertEqual(len(variants), 36)
        self.assertTrue(all(v["format"] == "Q4_K_M" and v["load_bytes"] == 16
                            and not v["subgroups"] for v in variants))
        self.assertEqual({v["rows_per_block"] for v in variants}, {4, 8, 16})
        self.assertEqual({v["block_size"] for v in variants}, {128, 256})
        self.assertEqual({v["split_k"] for v in variants}, {1, 2})
        self.assertEqual({v["f16_math"] for v in variants}, {False, True})
        self.assertEqual(sum(v["stage_x"] for v in variants), 12)
        self.assertTrue(all(v["split_k"] == 1 for v in variants if v["stage_x"]))
        keys = [wgpu_gemv._variant_key(v) for v in variants]
        self.assertEqual(len(set(keys)), len(keys))
        # Every shape the sweep runs has cols divisible by 256 for Q4_K_M.
        for _rows, cols in wgpu_gemv.SHAPES:
            self.assertEqual(cols % 256, 0)
        self.assertEqual(11008 % 256, 0)

    def test_q4_k_output_paths(self):
        self.assertEqual(wgpu_gemv.resolve_out_path(False, None, "Q4_K_M"),
                         wgpu_gemv.DEFAULT_OUT_Q4_K)
        self.assertEqual(wgpu_gemv.resolve_out_path(True, None, "Q4_K_M"),
                         wgpu_gemv.QUICK_OUT_Q4_K)
        self.assertNotEqual(wgpu_gemv.DEFAULT_OUT_Q4_K, wgpu_gemv.DEFAULT_OUT)

    def test_wgsl_generation_variants(self):
        code = wgpu_gemv.generate_wgsl(1, 256, 1, 16, subgroups=False, f16_math=False)
        self.assertIn("@workgroup_size(256)", code)
        self.assertIn("array<vec4<f32>>", code)
        self.assertIn("enable f16;", code)
        self.assertNotIn("enable subgroups;", code)
        self.assertNotIn("subgroupAdd", code)
        self.assertIn("var<workgroup> shmem: array<f32, 256>", code)
        self.assertIn("y[row] = total;", code)
        self.assertNotIn("partial[row", code)

        code2 = wgpu_gemv.generate_wgsl(4, 128, 2, 8, subgroups=True, f16_math=True)
        self.assertIn("@workgroup_size(128)", code2)
        self.assertIn("array<vec2<f32>>", code2)
        self.assertIn("enable subgroups;", code2)
        self.assertIn("subgroupAdd(acc)", code2)
        self.assertIn("partial[row * 2u + wid.y] = total;", code2)
        self.assertNotIn("shmem", code2)
        # f16 math variant multiplies dequantised nibble weights in f16, fp32 variant in f32.
        self.assertIn("f16(f32(", code2)
        self.assertNotIn("f16(f32(", code)

        reduce = wgpu_gemv.generate_reduce_wgsl()
        self.assertIn("fn main(", reduce)
        self.assertIn("params.split_k", reduce)
        copy = wgpu_gemv.generate_copy_wgsl()
        self.assertIn("fn main(", copy)
        self.assertIn("dst[i] = src[i]", copy)

    def test_wgsl_generation_stage_x(self):
        # Winner knob: 16 rows / 256 threads stage the x tile in shared memory, two row slots
        # per warp, bank-conflict-free transposed x_tile layout.
        code = wgpu_gemv.generate_wgsl(16, 256, 1, 16, subgroups=False, f16_math=False, stage_x=True)
        self.assertIn("@workgroup_size(256)", code)
        self.assertIn("stage_x=True", code)
        self.assertIn("var<workgroup> x_tile: array<f32, 1024>;", code)
        self.assertIn("block_dot_staged", code)
        self.assertIn("x_tile[992u + l]", code)  # last weight position, stride 32, transposed
        self.assertIn("var<workgroup> shmem: array<f32, 256>", code)
        self.assertIn("let row1 = row_base + 8u + warp;", code)
        self.assertIn("var a0: f32 = 0.0;", code)
        self.assertIn("var a1: f32 = 0.0;", code)
        self.assertIn("workgroupBarrier();", code)
        self.assertIn("array<vec4<f32>>", code)
        # f16 math staged variant flips the dequant/dot arithmetic to f16.
        code_f16 = wgpu_gemv.generate_wgsl(8, 128, 1, 16, f16_math=True, stage_x=True)
        self.assertIn("f16(f32(", code_f16)
        self.assertIn("let row0 = row_base + 0u + warp;", code_f16)
        # stage_x only makes sense with split_k 1, 16 B x loads and no subgroup path.
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_wgsl(16, 256, 2, 16, stage_x=True)
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_wgsl(16, 256, 1, 8, stage_x=True)
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_wgsl(16, 256, 1, 16, subgroups=True, stage_x=True)

    def test_variant_mapping_skips_dp4a_and_q4_k(self):
        variants, skipped = wgpu_gemv.wgsl_variants()
        self.assertEqual(len(variants), 296)  # 288 existing grid + 8 stage_x tuning variants
        self.assertEqual(skipped["dp4a_no_wgsl_int8_dot"], 72)
        self.assertEqual(skipped["q4_k_m_not_in_wgsl_harness"], 144)
        self.assertTrue(all(v["format"] == "Q4_0" and v["vec_dot"] == "fp32" for v in variants))
        self.assertEqual(sum(v["subgroups"] for v in variants), 144)
        self.assertEqual(sum(v["f16_math"] for v in variants), 148)
        staged = [v for v in variants if v.get("stage_x")]
        self.assertEqual(len(staged), 8)
        self.assertTrue(all(v["split_k"] == 1 and v["load_bytes"] == 16 and not v["subgroups"]
                            and v["rows_per_block"] in (8, 16) and v["block_size"] in (128, 256)
                            for v in staged))
        # Unique keys so every variant maps to its own pipeline/CSV row.
        keys = [wgpu_gemv._variant_key(v) for v in variants]
        self.assertEqual(len(set(keys)), len(keys))

    def test_quick_output_path_is_not_committed_results(self):
        quick = wgpu_gemv.resolve_out_path(True)
        self.assertNotEqual(quick, wgpu_gemv.DEFAULT_OUT)
        self.assertEqual(quick, wgpu_gemv.QUICK_OUT)
        self.assertEqual(wgpu_gemv.resolve_out_path(False), wgpu_gemv.DEFAULT_OUT)
        self.assertEqual(wgpu_gemv.resolve_out_path(True, "x.csv"), Path("x.csv"))

    def test_shard_shapes_are_exactly_the_twelve_row_splits(self):
        expected = [
            (4096, 4096, 1, 4096, 4096),
            (4096, 4096, 2, 2048, 4096),
            (4096, 4096, 3, 1366, 4096),
            (4096, 4096, 6, 683, 4096),
            (11008, 4096, 1, 11008, 4096),
            (11008, 4096, 2, 5504, 4096),
            (11008, 4096, 3, 3670, 4096),
            (11008, 4096, 6, 1835, 4096),
            (4096, 11008, 1, 4096, 11008),
            (4096, 11008, 2, 2048, 11008),
            (4096, 11008, 3, 1366, 11008),
            (4096, 11008, 6, 683, 11008),
        ]
        got = wgpu_gemv.shard_shapes()
        self.assertEqual(got, expected)
        self.assertEqual(len({(t[3], t[4]) for t in got}), 12)
        self.assertEqual({t[2] for t in got}, {1, 2, 3, 6})

    def test_shard_output_paths(self):
        root = wgpu_gemv.ROOT
        for fmt, name in (("Q4_0", "wgpu_gemv_shards_q4_0.csv"),
                          ("Q4_K_M", "wgpu_gemv_shards_q4_k.csv")):
            quick = wgpu_gemv.resolve_out_path(True, None, fmt, shards=True)
            full = wgpu_gemv.resolve_out_path(False, None, fmt, shards=True)
            self.assertEqual(quick, root / ".local_bench" / "quick" / name)
            self.assertEqual(full, root / "benchmarks" / "local" / "kernels" / name)
            self.assertEqual(quick.parent.name, "quick")
            self.assertTrue(full.name.startswith("wgpu_gemv_shards_"))
            # Shard results never reuse or overwrite the non-shard CSV names.
            self.assertNotEqual(quick, wgpu_gemv.resolve_out_path(True, None, fmt))
            self.assertNotEqual(full, wgpu_gemv.resolve_out_path(False, None, fmt))

    def test_split_k_8_wgsl_and_partial_offset(self):
        code = wgpu_gemv.generate_wgsl(4, 128, 8, 16, subgroups=False, f16_math=False)
        self.assertIn("split_k=8", code)
        self.assertIn("partial[row * 8u + wid.y] = total;", code)
        self.assertNotIn("y[row] = total;", code)
        q4k = wgpu_gemv.generate_q4_k_wgsl(4, 128, 8, load_bytes=16, f16_math=False)
        self.assertIn("split_k=8", q4k)
        self.assertIn("partial[row * 8u + wid.y] = total;", q4k)
        self.assertNotIn("y[row] = total;", q4k)
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_wgsl(4, 128, 3, 16)
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_q4_k_wgsl(4, 128, 3, load_bytes=16)

    def test_shard_copy_rotation_rule(self):
        # Every rotated weight copy set holds >= 64 MB so small shards cannot stay in the ~8 MB L2.
        for shape, fmt in (((683, 4096), "Q4_0"), ((11008, 4096), "Q4_K_M")):
            wb = kernel_evo.bytes_and_flops(shape, fmt)["weight_bytes"]
            k = wgpu_gemv.copies_for(wb)
            self.assertGreaterEqual(k, 2)
            self.assertGreaterEqual(k * wb, 64 * 1024 * 1024)
            self.assertGreaterEqual(k * wb, 64_000_000)
        # Bigger matrices still need at least two copies; tiny ones need many.
        self.assertEqual(wgpu_gemv.copies_for(100_000_000), 2)
        self.assertGreaterEqual(wgpu_gemv.copies_for(1_573_632), 2)

    def test_shard_variant_grid_and_quick_subset(self):
        for fmt in ("Q4_0", "Q4_K_M"):
            variants = wgpu_gemv.wgsl_shard_variants(fmt)
            self.assertEqual(len(variants), 28)
            self.assertTrue(all(v["format"] == fmt and v["load_bytes"] == 16
                                and not v["subgroups"] and not v["f16_math"] for v in variants))
            self.assertEqual({v["split_k"] for v in variants}, {1, 2, 4, 8})
            self.assertEqual({v["rows_per_block"] for v in variants}, {4, 8, 16})
            self.assertEqual({v["block_size"] for v in variants}, {128, 256})
            staged = [v for v in variants if v["stage_x"]]
            self.assertEqual(len(staged), 4)
            self.assertTrue(all(v["split_k"] == 1 and v["rows_per_block"] in (8, 16)
                                and v["block_size"] in (128, 256) for v in staged))
            keys = [wgpu_gemv._variant_key(v) for v in variants]
            self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(len(wgpu_gemv.QUICK_SHARD_VARIANTS), 2)
        self.assertEqual({v["split_k"] for v in wgpu_gemv.QUICK_SHARD_VARIANTS}, {1, 4})

    def test_fused_shard_shape_and_offset(self):
        r, last = wgpu_gemv.fused_shard_shape(4096, 6)
        self.assertEqual((r, last), (683, 681))
        r, last = wgpu_gemv.fused_shard_shape(11008, 3)
        self.assertEqual((r, last), (3670, 3668))
        # Shard s starts at row s * r and the last shard is clipped by the row guard.
        self.assertEqual(wgpu_gemv.fused_shard_offset(0, 683), 0)
        self.assertEqual(wgpu_gemv.fused_shard_offset(5, 683), 5 * 683)
        for rows, n in ((4096, 2), (4096, 3), (4096, 6), (11008, 2), (11008, 3), (11008, 6)):
            r, last = wgpu_gemv.fused_shard_shape(rows, n)
            self.assertEqual((n - 1) * r + last, rows)
            self.assertEqual(wgpu_gemv.fused_shard_offset(n - 1, r) + last, rows)

    def test_fused_output_paths(self):
        root = wgpu_gemv.ROOT
        for fmt, name in (("Q4_0", "wgpu_gemv_fused_q4_0.csv"),
                          ("Q4_K_M", "wgpu_gemv_fused_q4_k.csv")):
            quick = wgpu_gemv.resolve_out_path(True, None, fmt, fused=True)
            full = wgpu_gemv.resolve_out_path(False, None, fmt, fused=True)
            self.assertEqual(quick, root / ".local_bench" / "quick" / name)
            self.assertEqual(full, root / "benchmarks" / "local" / "kernels" / name)
            self.assertEqual(quick.parent.name, "quick")
            self.assertTrue(full.name.startswith("wgpu_gemv_fused_"))
            # Fused results never overwrite the non-fused or shard CSV files.
            self.assertNotEqual(quick, wgpu_gemv.resolve_out_path(True, None, fmt))
            self.assertNotEqual(full, wgpu_gemv.resolve_out_path(False, None, fmt))
            self.assertNotEqual(quick, wgpu_gemv.resolve_out_path(True, None, fmt, shards=True))
            self.assertNotEqual(full, wgpu_gemv.resolve_out_path(False, None, fmt, shards=True))

    def test_fused_wgsl_shard_index_and_guard_both_generators(self):
        codes = [
            wgpu_gemv.generate_wgsl(8, 128, 1, 16, subgroups=False, f16_math=False,
                                    stage_x=False, fused=True),
            wgpu_gemv.generate_wgsl(8, 128, 1, 16, subgroups=False, f16_math=False,
                                    stage_x=True, fused=True),
            wgpu_gemv.generate_q4_k_wgsl(8, 128, 1, load_bytes=16, f16_math=False,
                                         stage_x=False, fused=True),
            wgpu_gemv.generate_q4_k_wgsl(8, 128, 1, load_bytes=16, f16_math=False,
                                         stage_x=True, fused=True),
        ]
        for code in codes:
            self.assertIn("wid.y * params.shard_rows", code)
            self.assertIn("params.shard_rows", code)
            self.assertIn("row_offset: u32,", code)  # Params struct present
            self.assertIn("shard_rows: u32,", code)
            self.assertNotIn("partial[row *", code)
        # Stage_x variants guard the local row within the shard and the global row.
        self.assertIn("+ warp < params.shard_rows", codes[1])
        self.assertIn("&& row0 < params.rows", codes[1])
        self.assertIn("+ warp < params.shard_rows", codes[3])
        # Fused takes wid.y for the shard, so split_k must be 1.
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_wgsl(8, 128, 2, 16, fused=True)
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_wgsl(8, 128, 1, 16, subgroups=True, fused=True)
        with self.assertRaises(AssertionError):
            wgpu_gemv.generate_q4_k_wgsl(8, 128, 2, load_bytes=16, fused=True)
        # Non-fused output keeps the existing row mapping (row_offset 0, no shard axis).
        nf = wgpu_gemv.generate_wgsl(8, 128, 1, 16, fused=False)
        self.assertNotIn("wid.y * params.shard_rows", nf)
        self.assertIn("params.row_offset + wid.x", nf)
        nf_k = wgpu_gemv.generate_q4_k_wgsl(8, 128, 1, fused=False)
        self.assertNotIn("wid.y * params.shard_rows", nf_k)
        self.assertIn("params.row_offset + wid.x", nf_k)

    def test_fused_row_mapping_covers_every_output_row_once(self):
        # Numpy simulation of the fused grid: workgroup_id.y = shard, local row within shard
        # = bx * rows_per_block + slot, guarded by local < shard_rows and global row < rows.
        for rows in (4096, 11008):
            for n in (2, 3, 6):
                r, last = wgpu_gemv.fused_shard_shape(rows, n)
                for q in (4, 8, 16):
                    grid_x = (r + q - 1) // q
                    seen = []
                    for shard in range(n):
                        offset = wgpu_gemv.fused_shard_offset(shard, r)
                        for bx in range(grid_x):
                            for slot in range(q):
                                local = bx * q + slot
                                global_row = offset + local
                                if local < r and global_row < rows:
                                    seen.append(global_row)
                    self.assertEqual(len(seen), rows)
                    self.assertEqual(sorted(seen), list(range(rows)))
                    # The last shard holds exactly rows - (n - 1) * r rows.
                    last_rows = [g - (n - 1) * r for g in seen if g >= (n - 1) * r]
                    self.assertEqual(len(last_rows), last)

    def test_fused_variant_grid_and_quick_subset(self):
        for fmt in ("Q4_0", "Q4_K_M"):
            variants = wgpu_gemv.wgsl_fused_variants(fmt)
            self.assertEqual(len(variants), 12)
            self.assertTrue(all(v["format"] == fmt and v["load_bytes"] == 16
                                and not v["subgroups"] and not v["f16_math"]
                                and v["split_k"] == 1 and v["vec_dot"] == "fp32"
                                for v in variants))
            self.assertEqual({v["rows_per_block"] for v in variants}, {4, 8, 16})
            self.assertEqual({v["block_size"] for v in variants}, {128, 256})
            self.assertEqual(sum(v["stage_x"] for v in variants), 6)
            keys = [wgpu_gemv._variant_key(v) for v in variants]
            self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(len(wgpu_gemv.QUICK_FUSED_VARIANTS), 2)
        self.assertEqual({v["stage_x"] for v in wgpu_gemv.QUICK_FUSED_VARIANTS}, {False, True})

    @unittest.skipUnless(importlib.util.find_spec("wgpu"), "wgpu not importable in this python")
    def test_quick_gpu_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "quick.csv"
            res = subprocess.run([sys.executable, "-I", str(KERNELS / "wgpu_gemv.py"),
                                  "--quick", "--out", str(out)],
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
