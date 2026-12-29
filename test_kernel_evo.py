"""Checks for the offline kernel-variant generator, Q4_0 correctness harness and roofline simulator."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

import kernel_evo

ROOT = Path(__file__).parent


class KernelEvoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = kernel_evo.load_profiles()
        cls.calibration = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))

    def test_q4_0_quantize_dequant_and_tiled_gemv(self):
        rows, cols = 64, 512
        rng = np.random.default_rng(7)
        w = rng.standard_normal((rows, cols), dtype=np.float32)
        x = rng.standard_normal(cols, dtype=np.float32)
        q, scale = kernel_evo.quantize_q4_0(w)
        self.assertEqual(q.shape, (rows, cols))
        self.assertEqual(scale.shape, (rows, cols // 32))
        self.assertLessEqual(int(q.max()), 7)
        self.assertGreaterEqual(int(q.min()), -8)
        # Quantisation error is bounded by half a step per weight.
        deq = kernel_evo.dequant_q4_0(q, scale)
        self.assertLess(float(np.max(np.abs(deq - w) / scale.repeat(32, axis=1))), 0.51)
        checks = kernel_evo.check_q4_0_algorithm()
        self.assertTrue(all(c["ok"] for c in checks))
        self.assertLess(max(c["max_abs_err"] for c in checks), 1e-2)
        # Split-K and row tiling change accumulation order only slightly.
        y1 = kernel_evo.q4_0_gemv(q, scale, x, rows_per_block=8, split_k=1)
        y4 = kernel_evo.q4_0_gemv(q, scale, x, rows_per_block=1, split_k=4)
        self.assertLess(float(np.max(np.abs(y1 - y4))), 1e-3)

    def test_q4_k_block_layout_dequant_and_tiled_gemv(self):
        rows, cols = 64, 512
        rng = np.random.default_rng(11)
        w = rng.standard_normal((rows, cols), dtype=np.float32)
        blocks = kernel_evo.quantize_q4_k(w)
        self.assertEqual(blocks["d"].dtype, np.float16)
        self.assertEqual(blocks["d"].shape, (rows, cols // 256))
        self.assertEqual(blocks["scales"].dtype, np.uint8)
        self.assertEqual(blocks["scales"].shape, (rows, cols // 256, 12))
        self.assertEqual(blocks["qs"].dtype, np.uint8)
        self.assertEqual(blocks["qs"].shape, (rows, cols // 256, 128))
        # 2 + 2 + 12 + 128 = 144 bytes per 256 weights = 0.5625 bytes/weight.
        self.assertEqual(blocks["d"].nbytes + blocks["dmin"].nbytes + blocks["scales"].nbytes
                         + blocks["qs"].nbytes, rows * cols * 0.5625)
        W32 = kernel_evo.dequant_q4_k(blocks)
        self.assertEqual(W32.shape, (rows, cols))
        self.assertTrue(np.all(np.isfinite(W32)))
        # Affine 4-bit quantisation should stay in the right ballpark for normal weights.
        self.assertLess(float(np.mean(np.abs(W32 - w))), 0.3)
        # Both scale/min packing paths (sub-blocks 0-3 and 4-7) round-trip.
        sc = blocks["scales"]
        for j in range(8):
            d, m = kernel_evo.get_scale_min_k4(sc, j)
            self.assertEqual(d.shape, (rows, cols // 256))
            self.assertGreaterEqual(float(d.min()), 0.0)
            self.assertLessEqual(float(d.max()), 63.0)
            self.assertGreaterEqual(float(m.min()), 0.0)
            self.assertLessEqual(float(m.max()), 63.0)
        # Constant positive and negative sub-blocks are representable through q=15 or the min term.
        for const in (1.0, -1.0):
            wc = np.full((4, 256), const, dtype=np.float32)
            wc_back = kernel_evo.dequant_q4_k(kernel_evo.quantize_q4_k(wc))
            self.assertLess(float(np.max(np.abs(wc_back - wc))), 0.08)
        checks = kernel_evo.check_q4_k_algorithm()
        self.assertEqual(len(checks), 12)   # 4 rows/block x 3 split-K settings
        self.assertTrue(all(c["ok"] for c in checks))
        self.assertLess(max(c["max_abs_err"] for c in checks), 1e-2)
        # Tiled / split-K accumulation agrees with the float64 reference.
        x = rng.standard_normal(cols, dtype=np.float32)
        y1 = kernel_evo.q4_k_gemv(W32, x, rows_per_block=8, split_k=1)
        y4 = kernel_evo.q4_k_gemv(W32, x, rows_per_block=1, split_k=4)
        self.assertLess(float(np.max(np.abs(y1 - y4))), 1e-3)
        self.assertLess(float(np.max(np.abs(y1.astype(np.float64) - W32.astype(np.float64) @ x.astype(np.float64)))), 1e-3)

    def test_variant_grid_and_byte_accounting(self):
        vs = kernel_evo.variants()
        self.assertEqual(len(vs), 2 * 4 * 3 * 3 * 2 * 2)
        self.assertEqual(len({tuple(v.items()) for v in vs}), len(vs))
        self.assertEqual({v["format"] for v in vs}, {"Q4_0", "Q4_K_M"})
        shape = kernel_evo.SHAPES["7B"]
        w40 = kernel_evo.bytes_and_flops(shape, "Q4_0")
        wkm = kernel_evo.bytes_and_flops(shape, "Q4_K_M")
        # Both formats store 4.5 bits per weight, so weight bytes match.
        self.assertAlmostEqual(w40["weight_bytes"], shape[0] * shape[1] * 0.5625, places=3)
        self.assertEqual(w40["weight_bytes"], wkm["weight_bytes"])
        self.assertAlmostEqual(w40["arithmetic_intensity"], 2 / 0.5625, places=1)
        split = kernel_evo.bytes_and_flops(shape, "Q4_0", split_k=4)
        self.assertGreater(split["total_bytes"], w40["total_bytes"])
        self.assertEqual(split["flops"], w40["flops"])

    def test_roofline_uses_calibrated_fits(self):
        shape = kernel_evo.SHAPES["7B"]
        v100_32 = kernel_evo.roofline(shape, "Q4_0", "V100-32", self.profiles, self.calibration)
        p100 = kernel_evo.roofline(shape, "Q4_0", "P100", self.profiles, self.calibration)
        self.assertLess(v100_32["roofline_ms"], p100["roofline_ms"])   # V100-32 has higher calibrated bandwidth
        # Alias inherits its sibling's fit; uncalibrated keeps 0.55.
        mi50 = kernel_evo.roofline(shape, "Q4_0", "MI50", self.profiles, self.calibration)
        mi50_32 = kernel_evo.roofline(shape, "Q4_0", "MI50-32", self.profiles, self.calibration)
        self.assertEqual(mi50["bw_eff_gbs"], mi50_32["bw_eff_gbs"])
        uncal = kernel_evo.roofline(shape, "Q4_0", "RX7700XT", self.profiles, self.calibration)
        self.assertAlmostEqual(uncal["bw_eff_gbs"], 432 * 0.55, places=6)
        for r in (v100_32, p100, mi50, uncal):
            self.assertAlmostEqual(r["roofline_ms"], max(r["t_mem_ms"], r["t_comp_ms"]), places=9)
            self.assertTrue(r["memory_bound"])   # GEMV is memory-bound on every catalog card
            self.assertGreaterEqual(r["roofline_ms"], r["t_mem_ms"])
            self.assertGreaterEqual(r["roofline_ms"], r["t_comp_ms"])

    def test_emit_cuda_timing_harness(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = kernel_evo.emit_cuda(Path(tmp))
            self.assertEqual([p.name for p in paths], ["gemv_q4_0.cu", "gemv_q4_k.cu"])
            src0 = paths[0].read_text(encoding="utf-8")
            self.assertIn("gemv_q4_0_kernel", src0)
            self.assertIn("struct block_q4_0", src0)
            self.assertEqual(src0.count("run_one<"), 4 * 3 * 3)   # rows/block x block size x split-K grid
            self.assertIn("run_one<8, 512, 4>", src0)
            self.assertIn("__shfl_down_sync", src0)
            srck = paths[1].read_text(encoding="utf-8")
            self.assertIn("gemv_q4_k_kernel", srck)
            self.assertIn("struct block_q4_K", srck)
            self.assertIn("__host__ __device__ inline void get_scale_min_k4", srck)
            self.assertIn("uint8_t scales[12]", srck) and self.assertIn("uint8_t qs[128]", srck)
            self.assertEqual(srck.count("run_one<"), 4 * 3 * 3)
            self.assertIn("Q4_K_M,%dx%d", srck)

    def test_import_measured_kernel_results(self):
        csv_text = ("format,shape,rows_per_block,block_size,split_k,device,ms,gbps,max_abs_err,ok\n"
                    "Q4_0,3584x3584,8,256,1,3090,0.0120,602.1,0.00042,1\n"
                    "Q4_0,3584x3584,1,128,4,3090,0.0150,481.7,0.00051,1\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel_results.csv"
            path.write_text(csv_text, encoding="utf-8")
            db = Path(tmp) / "test.sqlite"
            measured = kernel_evo.import_measured_results(path, self.profiles, self.calibration, db)
            self.assertEqual(len(measured), 2)
            first = measured[0]
            self.assertEqual(first["device"], "3090")
            self.assertEqual(first["split_k"], 1)
            self.assertEqual(first["check_ok"], 1)
            expected = kernel_evo.roofline((3584, 3584), "Q4_0", "3090", self.profiles, self.calibration)
            self.assertAlmostEqual(first["roofline_ms"], expected["roofline_ms"], places=9)
            self.assertAlmostEqual(first["error_pct"], (0.0120 / expected["roofline_ms"] - 1) * 100, places=6)
            # split-K adds a little partial-output traffic, so its roofline differs slightly.
            self.assertGreater(measured[1]["roofline_ms"], first["roofline_ms"])
            con = sqlite3.connect(db)
            try:
                self.assertEqual(con.execute("select count(*) from kernel_measured").fetchone()[0], 2)
                row = con.execute("select device, check_ok from kernel_measured order by split_k").fetchone()
                self.assertEqual(row, ("3090", 1))
            finally:
                con.close()
            # Unknown device ids are rejected rather than silently stored.
            path.write_text(csv_text.replace(",3090,", ",UNKNOWN,"), encoding="utf-8")
            with self.assertRaises(ValueError):
                kernel_evo.import_measured_results(path, self.profiles, self.calibration, None)

    def test_emit_triton_q4_0_harness_is_valid_python(self):
        import ast
        with tempfile.TemporaryDirectory() as tmp:
            path = kernel_evo.emit_triton(Path(tmp))
            src = path.read_text(encoding="utf-8")
            self.assertEqual(path.name, "gemv_q4_0_triton.py")
            ast.parse(src)   # syntax check only; triton/torch are not installed here
            self.assertIn("@triton.jit", src)
            self.assertIn("def gemv_q4_0_triton_kernel", src)
            self.assertIn("tl.atomic_add", src)
            self.assertIn("format,shape,rows_per_block,block_size,split_k,device,ms,gbps,max_abs_err,ok", src)
            self.assertIn("torch.cuda.is_available()", src)   # prints ok=0 without CUDA instead of crashing

    def test_kernel_report_includes_summary_roofline_and_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = tmp / "test.sqlite"
            var_rows = [{"variant": 0, "format": "Q4_0", "rows_per_block": 1, "block_size": 128, "split_k": 1,
                         "load_bytes": 8, "vec_dot": "fp32", "q4_check_ok": 1, "q4_max_abs_err": 0.001,
                         "q4_k_check_ok": None, "q4_k_max_abs_err": None},
                        {"variant": 1, "format": "Q4_K_M", "rows_per_block": 1, "block_size": 128, "split_k": 1,
                         "load_bytes": 8, "vec_dot": "fp32", "q4_check_ok": None, "q4_max_abs_err": None,
                         "q4_k_check_ok": 1, "q4_k_max_abs_err": 0.0005}]
            roof_rows = [{"shape": "7B", "format": "Q4_0", "device": "3090", "bw_eff_gbs": 819.2, "tflops_eff": 84.7,
                          "total_bytes": 7.25e6, "flops": 2.5e7, "arithmetic_intensity": 3.54,
                          "t_mem_ms": 0.0088, "t_comp_ms": 0.0003, "roofline_ms": 0.0088, "memory_bound": 1},
                         {"shape": "7B", "format": "Q4_K_M", "device": "3090", "bw_eff_gbs": 819.2, "tflops_eff": 84.7,
                          "total_bytes": 7.25e6, "flops": 2.5e7, "arithmetic_intensity": 3.54,
                          "t_mem_ms": 0.0088, "t_comp_ms": 0.0003, "roofline_ms": 0.0088, "memory_bound": 1}]
            kernel_evo.store_results(db, var_rows, roof_rows)
            out = tmp / "report.html"
            kernel_evo.write_report(db, out)
            page = out.read_text(encoding="utf-8")
            self.assertIn("Q4_K_M", page)
            self.assertIn("Passed", page)
            self.assertIn("No Session C measured rows yet", page)
            # After importing measured rows the report shows the measured-vs-roofline table.
            csv_text = ("format,shape,rows_per_block,block_size,split_k,device,ms,gbps,max_abs_err,ok\n"
                        "Q4_0,3584x3584,8,256,1,3090,0.0120,602.1,0.00042,1\n")
            csv_path = tmp / "kernel_results.csv"
            csv_path.write_text(csv_text, encoding="utf-8")
            kernel_evo.import_measured_results(csv_path, self.profiles, self.calibration, db)
            kernel_evo.write_report(db, out)
            page = out.read_text(encoding="utf-8")
            self.assertIn("Measured ms", page)
            self.assertNotIn("No Session C measured rows yet", page)
            self.assertIn("3090", page)

    def test_store_results_tables(self):
        var_rows = [{"variant": 0, "format": "Q4_0", "rows_per_block": 1, "block_size": 128, "split_k": 1,
                     "load_bytes": 8, "vec_dot": "fp32", "q4_check_ok": 1, "q4_max_abs_err": 0.001,
                     "q4_k_check_ok": None, "q4_k_max_abs_err": None},
                    {"variant": 1, "format": "Q4_K_M", "rows_per_block": 1, "block_size": 128, "split_k": 1,
                     "load_bytes": 8, "vec_dot": "fp32", "q4_check_ok": None, "q4_max_abs_err": None,
                     "q4_k_check_ok": 1, "q4_k_max_abs_err": 0.0005}]
        roof_rows = [{"shape": "7B", "format": "Q4_0", "device": "P100", "bw_eff_gbs": 226.0, "tflops_eff": 11.159,
                      "total_bytes": 1000.0, "flops": 2000.0, "arithmetic_intensity": 2.0, "t_mem_ms": 1.0,
                      "t_comp_ms": 0.2, "roofline_ms": 1.0, "memory_bound": 1}]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.sqlite"
            kernel_evo.store_results(db, var_rows, roof_rows)
            con = sqlite3.connect(db)
            try:
                self.assertEqual(con.execute("select count(*) from kernel_variants").fetchone()[0], 2)
                self.assertEqual(con.execute("select count(*) from kernel_roofline").fetchone()[0], 1)
                k = con.execute("select format, q4_k_check_ok from kernel_variants where format='Q4_K_M'").fetchone()
                self.assertEqual(k, ("Q4_K_M", 1))
                row = con.execute("select format, roofline_ms, memory_bound from kernel_roofline").fetchone()
                self.assertEqual(row, ("Q4_0", 1.0, 1))
            finally:
                con.close()
            # Re-storing replaces previous results rather than duplicating them.
            kernel_evo.store_results(db, var_rows, roof_rows)
            con = sqlite3.connect(db)
            try:
                self.assertEqual(con.execute("select count(*) from kernel_roofline").fetchone()[0], 1)
            finally:
                con.close()


if __name__ == "__main__":
    unittest.main()
