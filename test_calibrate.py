"""Checks for the public-benchmark hardware calibration."""
import csv
import json
import math
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import calibrate

ROOT = Path(__file__).parent


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = calibrate.load_profiles()
        cls.records, cls.extra = calibrate.build_records()
        cls.reserve, cls.tightest, _ = calibrate.learn_capacity(cls.records, cls.profiles)
        cls.baseline = calibrate.run_simulator(cls.records, cls.extra, reserve=cls.reserve)
        cls.params = calibrate.fit(cls.baseline, cls.records, cls.profiles)
        cls.params["reserve_gb"] = cls.reserve
        cls.efficiency = calibrate.run_simulator(
            cls.records, cls.extra, lambda d: calibrate.device_params(cls.params, d)["r"], reserve=cls.reserve)
        cls.overhead = calibrate.apply_correction(cls.baseline, cls.params, cls.profiles)

    def error_stats(self, split, predictions):
        errs = sorted(abs(v / r["measured"] - 1) * 100
                      for r, v in zip(self.records, predictions) if r["split"] == split and v is not None)
        middle = len(errs) // 2
        median = errs[middle] if len(errs) % 2 else (errs[middle - 1] + errs[middle]) / 2
        return len(errs), median

    def test_rental_import_manifest_and_llama_bench_csv(self):
        header = ("build_commit,gpu_info,backends,model_filename,model_type,model_size,flash_attn,"
                  "split_mode,tensor_split,n_prompt,n_gen,n_depth,avg_ts")
        rows = [
            "abc123,NVIDIA Tesla V100-SXM2-32GB,CUDA,models/Qwen2.5-7B-Instruct-Q4_K_M.gguf,qwen2 7B Q4_K_M,"
            "4677120000,1,row,0.00,512,0,0,7000.5",
            "abc123,NVIDIA Tesla V100-SXM2-32GB,CUDA,models/Qwen2.5-7B-Instruct-Q4_K_M.gguf,qwen2 7B Q4_K_M,"
            "4677120000,1,row,0.00,0,128,0,120.25",
            "abc123,NVIDIA Tesla V100-SXM2-32GB,CUDA,models/Qwen2.5-7B-Instruct-Q4_K_M.gguf,qwen2 7B Q4_K_M,"
            "4677120000,1,row,0.00,0,128,4096,110.5",
            "abc123,NVIDIA Tesla V100-SXM2-32GB,CUDA,models/Qwen2.5-7B-Instruct-Q4_K_M.gguf,qwen2 7B Q4_K_M,"
            "4677120000,1,row,0.00,2048,0,0,5200.0",
            "abc123,NVIDIA Tesla V100-SXM2-32GB,CUDA,models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf,llama 8B Q4_K_M,"
            "4920000000,1,row,0.00,512,0,0,6400.0",
            "abc123,NVIDIA Tesla V100-SXM2-32GB,CUDA,models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf,llama 8B Q4_K_M,"
            "4920000000,1,row,0.00,0,128,0,100.0",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "qwen.csv").write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
            (tmp / "rental-2026-12-20-V100-32-sessionA.json").write_text(json.dumps({
                "date": "2026-12-20", "session": "A", "cards": ["V100-32"], "variant": "single",
                "file": "qwen.csv", "notes": "test host"}), encoding="utf-8")
            archs = calibrate.load_architectures()
            extra = {}
            records = calibrate.load_rental_records(self.profiles, archs, extra, rental_dir=tmp)
            self.assertEqual(len(records), 3)
            self.assertTrue(all(r["split"] == "holdout_rental" for r in records))
            self.assertTrue(all(r["source"] == "rental-2026-12-20-V100-32" for r in records))
            self.assertTrue(all(r["device"] == "V100-32" and r["cards"] == ["V100-32"] for r in records))
            by_depth = {r["depth"]: r for r in records if r["model"] == "Qwen2.5 7B"}
            self.assertEqual(set(by_depth), {0, 4096})
            d0, d4 = by_depth[0], by_depth[4096]
            self.assertEqual(d0["model_key"], "7")
            self.assertIsNone(d0["kv_mb"])
            self.assertAlmostEqual(d0["weights_gb"], 4.67712, places=4)
            self.assertEqual(d0["pp_n"], 512)
            self.assertEqual(d0["pp_tps"], 7000.5)
            self.assertEqual(d0["prefill_samples"], [{"prompt_tokens": 512, "pp_tps": 7000.5},
                                                     {"prompt_tokens": 2048, "pp_tps": 5200.0}])
            self.assertAlmostEqual(d0["measured"], 120.25)
            self.assertEqual(d0["context"], 64)
            self.assertEqual(d0["quant"], "Q4_K_M")
            self.assertEqual(d4["context"], 4160)
            self.assertIsNone(d4["pp_tps"])
            self.assertEqual(d4["prefill_samples"], [])
            llama = next(r for r in records if r["model"] == "Llama 3.1 8B")
            self.assertEqual(llama["model_key"], "cal:rental:Llama 3.1 8B:Q4_K_M")
            self.assertIn("cal:rental:Llama 3.1 8B:Q4_K_M", extra)
            self.assertGreater(llama["kv_mb"], 0)
            self.assertIn("test host", llama["note"])
            # The rows run through the same simulator payload as every other split.
            sim = calibrate.run_simulator(records, extra)
            self.assertEqual(len(sim), 3)
            # Rental prefill rows are validated against the fitted single-card TFLOPS, never fitted.
            _, prefill = calibrate.fit_prefill(self.records + records)
            self.assertEqual(prefill["rental"]["n"], 3)
            self.assertEqual(sorted(r["prompt_tokens"] for r in prefill["rental"]["rows"]), [512, 512, 2048])
            # Pair manifest: device joins the two card ids and the variant is kept in the note.
            (tmp / "pair.csv").write_text(header + "\n" + rows[1].replace(",row,0.00,",",layer,3/2,"), encoding="utf-8")
            (tmp / "rental-2026-12-21-V100+3060-adaptive.json").write_text(json.dumps({
                "date": "2026-12-21", "session": "B", "cards": ["V100", "3060"],
                "variant": "adaptive-split", "file": "pair.csv"}), encoding="utf-8")
            pair = [r for r in calibrate.load_rental_records(self.profiles, archs, extra, rental_dir=tmp)
                    if r["source"] == "rental-2026-12-21-V100+3060"]
            self.assertEqual(len(pair), 1)
            self.assertEqual(pair[0]["cards"], ["V100", "3060"])
            self.assertEqual(pair[0]["device"], "V100+3060")
            self.assertEqual(pair[0]["shares"], [3,2])
            replay = calibrate.run_simulator(pair, extra)[0]
            self.assertEqual([p["n"] for p in replay["parts"]], [17,11])
            self.assertIn("variant adaptive-split", pair[0]["note"])
            # Bad inputs are rejected with a clear error.
            (tmp / "bad.csv").write_text(header + "\n" + rows[1].replace("Qwen2.5-7B", "Mystery-99B") + "\n",
                                         encoding="utf-8")
            (tmp / "rental-2026-12-22-bad.json").write_text(json.dumps({
                "date": "2026-12-22", "cards": ["V100-32"], "file": "bad.csv"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                calibrate.load_rental_records(self.profiles, archs, extra, rental_dir=tmp)
            (tmp / "rental-2026-12-22-bad.json").write_text(json.dumps({
                "date": "2026-12-22", "cards": ["NOT-A-GPU"], "file": "qwen.csv"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                calibrate.load_rental_records(self.profiles, archs, extra, rental_dir=tmp)

    def test_planner_split_weights_for_rental_pair(self):
        result = subprocess.run(["node", "rental/planner_split.js", "V100", "3060"], cwd=ROOT,
                                capture_output=True, text=True, check=True, encoding="utf-8")
        split = json.loads(result.stdout)
        self.assertEqual(split["cards"], ["V100", "3060"])
        for key, total_layers in (("14", 48), ("32", 64)):
            model = split["models"][key]
            adaptive = model["adaptive"]
            self.assertTrue(adaptive["fit"])
            self.assertEqual(adaptive["ts"], ",".join(str(n) for n in adaptive["layers"]))
            # Adaptive fills the faster card (V100, first in the list) up to capacity first.
            self.assertGreater(adaptive["layers"][0], adaptive["layers"][1])
            if adaptive["cpuLayers"] == 0:
                self.assertEqual(sum(adaptive["layers"]), total_layers)
        env = subprocess.run(["node", "rental/planner_split.js", "--env", "V100", "3060"], cwd=ROOT,
                             capture_output=True, text=True, check=True, encoding="utf-8")
        self.assertIn("TS_14='48,0'", env.stdout)
        self.assertIn("TS_32='48,16'", env.stdout)

    def test_sources_and_split_hygiene(self):
        counts = Counter(r["split"] for r in self.records)
        self.assertEqual(counts, {"train": 178, "holdout_depth": 239, "holdout_multigpu": 12,
                                  "holdout_external": 4, "holdout_model": 3, "holdout_backend": 14,
                                  "holdout_p100_dual": 7, "holdout_hetero": 1, "holdout_rental": 2})
        self.assertEqual(len(self.records), 460)
        self.assertEqual(len({r["id"] for r in self.records}), len(self.records))
        sources = Counter(r["source"] for r in self.records)
        self.assertEqual(sources, {"LocalLLMAdvisor single": 341, "LocalLLMAdvisor dual 3090": 12,
                                   "Agile Software blog": 6, "Agile Tesla models": 10, "SpecPicks matrix": 7,
                                   "llama.cpp issue solo": 3, "P100 llm-benchmarks (gavinbrow)": 13,
                                   "V100 32GB llama-bench (brooks guide)": 4, "SYCL scoreboard #23313": 7,
                                   "llama.cpp community tables": 4, "Token Atlas records": 3,
                                   "RigBench dataset (CC BY 4.0)": 1, "llama.cpp #15013 scoreboard": 17,
                                   "llama.cpp hetero pair issue #27137": 1,
                                   "llama.cpp Vulkan/ROCm scoreboard": 29,
                                   "local-2026-12-19-ARC130V": 2})
        local = [r for r in self.records if r["source"] == "local-2026-12-19-ARC130V"]
        self.assertEqual({r["split"] for r in local}, {"holdout_rental"})
        self.assertEqual({r["device"] for r in local}, {"ARC130V"})
        self.assertEqual({r["model"] for r in local}, {"Llama 2 7B"})
        self.assertEqual({r["quant"] for r in local}, {"Q4_0"})
        self.assertEqual(len({r["device"] for r in self.records if r["source"] == "LocalLLMAdvisor single"}), 11)
        for r in self.records:
            if r["split"] == "train":
                self.assertEqual(r["depth"], 0)
                self.assertEqual(len(r["cards"]), 1)
                self.assertIn(r["source"], ("LocalLLMAdvisor single", "Agile Software blog", "Agile Tesla models",
                                            "SpecPicks matrix", "llama.cpp issue solo", "P100 llm-benchmarks (gavinbrow)",
                                            "V100 32GB llama-bench (brooks guide)", "SYCL scoreboard #23313",
                                            "llama.cpp community tables", "Token Atlas records",
                                            "RigBench dataset (CC BY 4.0)", "llama.cpp #15013 scoreboard",
                                            "llama.cpp Vulkan/ROCm scoreboard"))
            if r["split"] == "holdout_p100_dual":
                self.assertEqual(r["cards"], ["P100", "P100"])
        # The diunox SYCL server rows were removed; Arc A770/B570/B580 train on SYCL llama-bench rows and
        # their Vulkan scoreboard rows are held out as the other-backend check.
        self.assertNotIn("Arc A770 SYCL server", sources)
        for device in ("A770", "B570", "B580"):
            self.assertTrue(any(r["device"] == device and r["source"] == "SYCL scoreboard #23313"
                                and r["split"] == "train" for r in self.records), device)
            self.assertTrue(any(r["device"] == device and r["source"] == "llama.cpp Vulkan/ROCm scoreboard"
                                and r["split"] == "holdout_backend" for r in self.records), device)
        # A750 trains on two Token Atlas SYCL rows, 3070 on the Token Atlas CUDA row; their Vulkan rows are held out.
        for device in ("A750", "3070"):
            self.assertTrue(any(r["device"] == device and r["source"] == "Token Atlas records" and r["split"] == "train"
                                for r in self.records), device)
            self.assertTrue(any(r["device"] == device and r["source"] == "llama.cpp Vulkan/ROCm scoreboard"
                                and r["split"] == "holdout_backend" for r in self.records), device)
        self.assertTrue(any(r["device"] == "4080" and r["source"] == "RigBench dataset (CC BY 4.0)"
                            and r["split"] == "train" for r in self.records))
        # Non-CUDA sources cover AMD, Intel and the two older NVIDIA cards without new model definitions.
        noncuda = {r["source"] for r in self.records if r["source"] == "llama.cpp Vulkan/ROCm scoreboard"}
        self.assertEqual(noncuda, {"llama.cpp Vulkan/ROCm scoreboard"})
        self.assertEqual({r["device"] for r in self.records if r["source"] == "llama.cpp Vulkan/ROCm scoreboard"},
                         {"3060Ti", "3070", "A750", "A770", "B570", "B580", "RX6600", "RX6600XT", "RX6650XT",
                          "RX6700XT", "RX6750XT", "RX6800", "RX6800XT", "RX6900XT", "RX7600", "MI210", "MI50-32",
                          "RX7900XTX", "RX7900XT", "RX7800XT", "RX9070", "RX9070XT"})
        # The RTX 4090 rows must not be silently dropped (they were missing from the first HW_MAP).
        self.assertIn("4090", {r["cards"][0] for r in self.records if r["source"] == "LocalLLMAdvisor single"})
        # Mixture-of-experts models are excluded rather than silently fitted by the dense model.
        self.assertNotIn("gpt-oss 20B", {r["model"] for r in self.records})
        self.assertNotIn("Gemma 4 26B-A4B", {r["model"] for r in self.records})

    def test_capacity_calibration(self):
        # Vendor capacity labels are GiB, weights/KV are decimal GB, reserve is the tightest safe quarter-GB.
        self.assertEqual(self.reserve, 1.25)
        self.assertEqual(self.tightest["cards"], ["P100"])
        self.assertEqual([r["id"] for r,b in zip(self.records,self.baseline) if not b["fit"]],["lla-single:126"])
        # A deliberately impossible holdout cannot affect the learned headroom.
        poison=dict(self.records[0],split="holdout_depth",weights_gb=99999)
        self.assertEqual(calibrate.learn_capacity(self.records+[poison],self.profiles)[0], self.reserve)

    def test_replay_keeps_all_cards_and_rescores_adaptive(self):
        fixed=calibrate.run_simulator(self.records,self.extra,params=self.params,reserve=self.reserve)
        adaptive=calibrate.run_simulator(self.records,self.extra,params=self.params,reserve=self.reserve,adaptive=True)
        for rec,base,x,y,z in zip(self.records,self.baseline,fixed,adaptive,self.overhead):
            if not base['fit']:
                continue
            self.assertEqual([p['id'] for p in x['parts']],rec['cards'])
            self.assertAlmostEqual(x['rate'],z,places=7)
            if rec['split']=='holdout_hetero':
                self.assertEqual([p['n'] for p in x['parts']],[27,37])
                self.assertEqual([p['n'] for p in y['parts']],[42,22])

    def test_gemma_kv_uses_global_head_dimensions(self):
        # Gemma 4 12B: 8 full layers at head_dim 512 / 1 KV head, 40 sliding layers capped at 1024 tokens.
        rec = next(r for r in self.records if r["model"] == "Gemma 4 12B" and r["depth"] == 131072)
        sliding_gb = 40 * 8192 * 1024 / 1e9  # 40 sliding layers x 8 KB/token x 1024-token window
        self.assertAlmostEqual(rec["kv_mb"], 0.016384 + sliding_gb * 1000 / rec["context"], places=5)
        kv_gb = rec["kv_mb"] * rec["context"] / 1000
        self.assertLess(kv_gb, 3.0)  # the old uniform-head_dim formula gave about 9 GB
        # Gemma 4 31B: 10 full layers at head_dim 512 / 4 KV heads, 50 sliding layers at 16 KB per token capped.
        rec31 = next(r for r in self.records if r["model"] == "Gemma 4 31B" and r["depth"] == 4096)
        sliding31_gb = 50 * 16384 * 1024 / 1e9
        self.assertAlmostEqual(rec31["kv_mb"], 0.08192 + sliding31_gb * 1000 / rec31["context"], places=5)

    def test_fitted_parameters_are_physical(self):
        for device, p in self.params["devices"].items():
            self.assertIn(device, self.profiles)
            self.assertGreater(p["r"], 0.05, device)
            self.assertLessEqual(p["r"], 1.0, device)
            self.assertGreaterEqual(p["overhead_ms"], 0.0, device)
            self.assertGreaterEqual(p["train_rows"], 1, device)
        self.assertEqual(self.params["train_rows"], 178)
        self.assertEqual(len(self.params["devices"]), 44)
        # GTX 1660 SUPER: one Vulkan FA-off Llama 3.1 8B Q4_K_S row from issue #34640.
        self.assertEqual(self.params["devices"]["1660S"]["train_rows"], 1)
        self.assertGreater(self.params["devices"]["1660S"]["r"], 0.50)
        self.assertLess(self.params["devices"]["1660S"]["r"], 0.62)
        # RTX 3080 Ti now has one clean CUDA scoreboard comment row (Llama 2 7B Q4_0, FA=1).
        self.assertEqual(self.params["devices"]["3080Ti"]["train_rows"], 1)
        self.assertGreater(self.params["devices"]["3080Ti"]["r"], 0.65)
        self.assertLess(self.params["devices"]["3080Ti"]["r"], 0.78)
        # Multi-card configurations are never trained directly; only single-card rows are.
        self.assertNotIn("3090+3090", self.params["devices"])
        self.assertNotIn("P40+P40", self.params["devices"])
        # P40 now has five training rows (Qwen 32B, Llama 2 7B, Bielik 11B, PLLuM 12B, Llama 3.1 8B) and is measured.
        self.assertEqual(self.params["devices"]["P40"]["train_rows"], 5)
        self.assertEqual(self.params["devices"]["V100-32"]["train_rows"], 7)
        self.assertEqual(self.params["devices"]["P100"]["train_rows"], 8)
        self.assertGreater(self.params["devices"]["P100"]["r"], 0.28)
        self.assertLess(self.params["devices"]["P100"]["r"], 0.35)
        self.assertGreater(self.params["devices"]["V100-32"]["r"], 0.7)
        self.assertLess(self.params["devices"]["V100-32"]["r"], 0.8)
        # V100-16 is now fitted directly from Bielik/PLLuM rows; only close-sized rows give no overhead term.
        self.assertEqual(self.params["devices"]["V100"]["train_rows"], 2)
        self.assertEqual(self.params["devices"]["V100"]["overhead_ms"], 0.0)
        self.assertGreater(self.params["devices"]["V100"]["r"], 0.6)
        self.assertLess(self.params["devices"]["V100"]["r"], 0.7)
        self.assertEqual(self.params["devices"]["P100"]["r"] < 0.5, True)
        self.assertEqual(self.params["devices"]["4080"]["train_rows"], 4)   # 3 SpecPicks + 1 RigBench CUDA row
        self.assertEqual(self.params["devices"]["A750"]["train_rows"], 2)   # two SYCL rows
        self.assertGreater(self.params["devices"]["A750"]["r"], 0.25)
        self.assertLess(self.params["devices"]["A750"]["r"], 0.3)
        self.assertEqual(self.params["devices"]["3070"]["train_rows"], 1)   # CUDA row; Vulkan held out
        # Intel Arc, AMD Radeon/Instinct and the two older NVIDIA cards are now fitted directly.
        for device in ("RX6600", "RX9070", "MI210", "MI50-32", "3070", "B570"):
            self.assertEqual(self.params["devices"][device]["train_rows"], 1, device)
            self.assertEqual(self.params["devices"][device]["overhead_ms"], 0.0, device)
        # B580 has three SYCL rows; 3060 Ti has four.
        self.assertEqual(self.params["devices"]["B580"]["train_rows"], 3)
        self.assertGreater(self.params["devices"]["B580"]["r"], 0.6)
        self.assertEqual(self.params["devices"]["3060Ti"]["train_rows"], 4)
        # RX 7900 XTX has three ROCm rows; RX 7900 XT and RX 9070 XT now have two rows each.
        self.assertEqual(self.params["devices"]["RX7900XTX"]["train_rows"], 3)
        self.assertGreater(self.params["devices"]["RX7900XTX"]["r"], 0.6)
        self.assertAlmostEqual(self.params["devices"]["RX7900XTX"]["r"], 0.73376,places=4)
        q8 = next(i for i,r in enumerate(self.records) if r["id"]=="issue:1")
        self.assertEqual(self.baseline[q8]["w"]["weights"],8.096)
        self.assertEqual(self.params["devices"]["RX7900XT"]["train_rows"], 2)
        self.assertGreater(self.params["devices"]["RX7900XT"]["overhead_ms"], 1)
        self.assertEqual(self.params["devices"]["RX9070XT"]["train_rows"], 2)
        # Arc A770 trains on four SYCL llama-bench rows from one host (diunox server rows removed).
        self.assertEqual(self.params["devices"]["A770"]["train_rows"], 4)
        self.assertGreater(self.params["devices"]["A770"]["overhead_ms"], 2)
        self.assertLess(self.params["devices"]["A770"]["overhead_ms"], 4)
        self.assertGreater(self.params["devices"]["A770"]["r"], 0.25)
        self.assertLess(self.params["devices"]["A770"]["r"], 0.35)
        self.assertGreater(self.params["devices"]["RX6600"]["r"], 0.8)   # Vulkan measurement, high efficiency
        self.assertLess(self.params["devices"]["RX9070XT"]["r"], 0.7)    # ROCm measurement, lower efficiency
        self.assertLess(self.params["devices"]["MI210"]["r"], 0.4)
        # Cards sharing vendor, architecture and nominal bandwidth inherit a fitted sibling.
        self.assertEqual(self.params["aliases"], {"2060": "1660S", "2070": "2060S", "2080": "2060S",
                                                  "4070S": "4070", "5060": "5060Ti", "MI50": "MI50-32"})
        for alias, source in self.params["aliases"].items():
            self.assertNotIn(alias, self.params["devices"])
            self.assertEqual(calibrate.device_params(self.params, alias), self.params["devices"][source])
        # RTX 2060 (same Turing 336 GB/s class) now aliases the 1660 SUPER fit; RX 7700 XT keeps 55%.
        self.assertEqual(calibrate.device_params(self.params, "2060"), self.params["devices"]["1660S"])
        self.assertEqual(calibrate.device_params(self.params, "RX7700XT"), {"r": 0.55, "overhead_ms": 0.0})

    def test_dual_p40_70b_holdout(self):
        index = next(i for i, r in enumerate(self.records)
                     if r["split"] == "holdout_external" and r["cards"] == ["P40", "P40"]
                     and r["model_key"] == "70")
        measured = self.records[index]["measured"]
        self.assertEqual(measured, 4.8)
        base, fitted = self.baseline[index]["rate"], self.overhead[index]
        self.assertLess(abs(base / measured - 1), 0.10)
        self.assertLess(abs(fitted / measured - 1), 0.05)
        self.assertLess(abs(fitted - measured), abs(base - measured))

    def test_learned_correction_improves_held_out_accuracy(self):
        n, base_depth = self.error_stats("holdout_depth", [r["rate"] if r["fit"] else None for r in self.baseline])
        self.assertEqual(n, 238)
        _, fit_depth = self.error_stats("holdout_depth", self.overhead)
        self.assertLess(base_depth, 40)
        self.assertLess(fit_depth, 10)
        self.assertLess(fit_depth, base_depth / 3)
        n, base_multi = self.error_stats("holdout_multigpu", [r["rate"] if r["fit"] else None for r in self.baseline])
        self.assertEqual(n, 12)
        _, fit_multi = self.error_stats("holdout_multigpu", self.overhead)
        self.assertLess(fit_multi, base_multi / 3)
        _, base_ext = self.error_stats("holdout_external", [r["rate"] if r["fit"] else None for r in self.baseline])
        _, fit_ext = self.error_stats("holdout_external", self.overhead)
        self.assertLess(fit_ext, 3)
        self.assertLess(fit_ext, base_ext)
        # Cards absent from training keep the planner default; the report quantifies that cost.
        unseen = calibrate.unseen_device_error(self.records, self.baseline, self.params, self.profiles)
        self.assertGreater(unseen["median_mdape_pct"], 10)
        self.assertGreater(unseen["per_device"]["P100"]["default_mdape_pct"], 50)
        self.assertGreater(unseen["per_device"]["MI210"]["default_mdape_pct"], 50)
        # Only RX 7700 XT has no row on any source; 3080 Ti and 1660 SUPER are fitted, RTX 2060 aliases 1660 SUPER.
        self.assertEqual(unseen["uncovered_profiles"], ["ARC130V", "RX7700XT", "T4"])
        # Held-out other-model / other-quant rows improve with the fitted correction.
        n, base_model = self.error_stats("holdout_model", [r["rate"] if r["fit"] else None for r in self.baseline])
        self.assertEqual(n, 3)
        _, fit_model = self.error_stats("holdout_model", self.overhead)
        self.assertLess(fit_model, 10)
        self.assertLess(fit_model, base_model)
        # Other-backend rows: fitted efficiency must beat the planner default on the median.
        n, base_backend = self.error_stats("holdout_backend", [r["rate"] if r["fit"] else None for r in self.baseline])
        self.assertEqual(n, 14)
        _, fit_backend = self.error_stats("holdout_backend", self.overhead)
        self.assertLess(fit_backend, base_backend)
        self.assertLess(fit_backend, 25)   # backend differences keep this well above the in-backend holdouts
        # Dual-P100 layer-split rows: the default is wildly optimistic on P100; the single-card fit fixes most of it.
        n, base_p100 = self.error_stats("holdout_p100_dual",
                                        [r["rate"] if r["fit"] else None for r in self.baseline])
        self.assertEqual(n, 7)
        _, fit_p100 = self.error_stats("holdout_p100_dual", self.overhead)
        self.assertGreater(base_p100, 50)
        self.assertLess(fit_p100, 20)
        self.assertLess(fit_p100, base_p100 / 4)

    def test_confidence_classes_and_decision_sensitivity(self):
        conf = calibrate.confidence_classes(self.profiles, self.params)
        self.assertEqual(len(conf), len(self.profiles))
        self.assertEqual(Counter(v["class"] for v in conf.values()),
                         {"measured": 13, "sparse": 31, "alias": 6, "uncalibrated": 3})
        self.assertEqual(conf["P40"], {"class": "measured", "train_rows": 5})
        self.assertEqual(conf["3060"]["class"], "measured")
        self.assertEqual(conf["P100"], {"class": "measured", "train_rows": 8})
        self.assertEqual(conf["V100-32"], {"class": "measured", "train_rows": 7})
        self.assertEqual(conf["V100"], {"class": "sparse", "train_rows": 2})
        self.assertEqual(conf["3070"], {"class": "sparse", "train_rows": 1})
        self.assertEqual(conf["A770"], {"class": "sparse", "train_rows": 4})
        self.assertEqual(conf["RX7900XTX"], {"class": "sparse", "train_rows": 3})
        self.assertEqual(conf["RX7900XT"], {"class": "sparse", "train_rows": 2})
        self.assertEqual(conf["B580"], {"class": "sparse", "train_rows": 3})
        self.assertEqual(conf["4080"], {"class": "sparse", "train_rows": 4})
        self.assertEqual(conf["A750"], {"class": "sparse", "train_rows": 2})
        self.assertEqual(conf["3080Ti"], {"class": "sparse", "train_rows": 1})
        self.assertEqual(conf["1660S"], {"class": "sparse", "train_rows": 1})
        self.assertEqual(conf["2060"], {"class": "alias", "via": "1660S", "train_rows": 1})
        self.assertEqual(conf["MI50"], {"class": "alias", "via": "MI50-32", "train_rows": 1})
        self.assertEqual(conf["RX7700XT"], {"class": "uncalibrated", "train_rows": 0})
        self.assertEqual(conf["ARC130V"], {"class": "uncalibrated", "train_rows": 0})
        self.assertEqual(conf["T4"], {"class": "uncalibrated", "train_rows": 0})
        sens = calibrate.run_sensitivity({**self.params, "confidence": conf})
        self.assertIn("$2,500 budget", sens["question"])
        self.assertIn("$4,000", sens["question"])
        adopted = sens["scenarios"]["adopted"]
        # Fastest inside the default $2,500 cap, and cheapest build reaching 5 tok/s in the $4,000 ladder.
        self.assertEqual(adopted["top"]["cards"], ["V100-32", "V100-32"])
        self.assertAlmostEqual(adopted["top"]["rate"], 14.804, places=2)
        self.assertEqual(adopted["top"]["cost"], 2190)
        # P100 x3 now has 8 training rows and reaches 5.16 tok/s at $1,007 without CPU layers.
        self.assertEqual(adopted["target_hit"]["cards"], ["P100", "P100", "P100"])
        self.assertEqual(adopted["target_hit"]["cost"], 1007)
        self.assertEqual(adopted["target_hit"]["cpuLayers"], 0)
        self.assertGreaterEqual(adopted["target_hit"]["rate"], 5)
        self.assertFalse(adopted["top_changed"]); self.assertFalse(adopted["target_changed"])
        # The top cards (V100-32, P100) are measured now, so perturbing sparse cards leaves the answer unchanged.
        slower = sens["scenarios"]["sparse_slower"]
        self.assertFalse(slower["top_changed"]); self.assertFalse(slower["target_changed"])
        self.assertEqual(slower["top"]["cards"], ["V100-32", "V100-32"])
        self.assertEqual(slower["target_hit"]["cost"], 1007)
        # 15% faster sparse cards: V100 (2 rows) and RTX 3080 Ti (1 row) both get faster, so a four-card
        # V100 x2 + 3080 Ti x2 build at $2,432 overtakes the measured V100-32 x2 top build.
        faster = sens["scenarios"]["sparse_faster"]
        self.assertTrue(faster["top_changed"]); self.assertFalse(faster["target_changed"])
        self.assertEqual(faster["top"]["cards"], ["V100", "V100", "3080Ti", "3080Ti"])
        self.assertEqual(faster["top"]["cost"], 2432)
        self.assertAlmostEqual(faster["top"]["rate"], 16.273, places=2)
        self.assertGreater(faster["top"]["rate"], adopted["top"]["rate"])
        self.assertEqual(faster["target_hit"]["cards"], ["P100", "P100", "P100"])
        # Resetting weak cards to the 55% default no longer changes the top build or the target hit:
        # both rest on measured P100/V100-32/V100-class evidence rather than sparse rows.
        weak = sens["scenarios"]["weak_cards_default"]
        self.assertFalse(weak["top_changed"]); self.assertFalse(weak["target_changed"])
        self.assertEqual(weak["target_hit"]["cost"], 1007)

    def test_prefill_fit(self):
        pp, pm = calibrate.fit_prefill(self.records)
        self.assertEqual(len(pp["devices"]), 44)
        self.assertEqual(pm["train_rows"], 126)
        self.assertIn("3080Ti", pp["devices"])     # one CUDA comment row
        self.assertIn("1660S", pp["devices"])      # one Vulkan Llama 3.1 8B Q4_K_S issue row
        self.assertIn("A770", pp["devices"])       # four SYCL llama-bench pp512 rows
        self.assertIn("A750", pp["devices"])       # two SYCL rows
        self.assertIn("4080", pp["devices"])       # RigBench CUDA row
        self.assertGreater(pp["devices"]["P40"]["tflops_eff"], 13.5)
        self.assertLess(pp["devices"]["P40"]["tflops_eff"], 16.0)
        self.assertEqual(pp["devices"]["P40"]["size_beta"], 0.0)
        self.assertGreater(pp["devices"]["5090"]["tflops_eff"], pp["devices"]["4090"]["tflops_eff"])
        # Size term: only P100 has a strong enough log-log decline across 8 pp512 rows (4+ sizes, 2x span).
        self.assertEqual(set(pm["size_beta_devices"]), {"P100"})
        self.assertAlmostEqual(pp["devices"]["P100"]["size_beta"], 0.271, places=3)
        self.assertAlmostEqual(pp["devices"]["P100"]["tflops_eff"], 11.159, places=2)  # at the 7B reference
        # Length decay fitted on the three Qwen3.8-27B rows, never on the holdout rows.
        self.assertEqual(pm["length_fit_rows"], 3)
        self.assertAlmostEqual(pp["length_alpha"], 0.134, places=3)
        p100fit = pp["devices"]["P100"]
        self.assertAlmostEqual(calibrate.prefill_tflops(p100fit, 7.0, 512, pp["length_alpha"]), 11.159, places=2)
        self.assertLess(calibrate.prefill_tflops(p100fit, 70.0, 512, pp["length_alpha"]), 6.5)
        self.assertLess(calibrate.prefill_tflops(p100fit, 27.78, 2048, pp["length_alpha"]),
                        calibrate.prefill_tflops(p100fit, 27.78, 512, pp["length_alpha"]))
        self.assertAlmostEqual(calibrate.prefill_tflops(pp["devices"]["P40"], 11.17, 512, pp["length_alpha"]),
                               calibrate.prefill_tflops(pp["devices"]["P40"], 11.17, 2048, pp["length_alpha"])
                               / (4 ** (-pp["length_alpha"])), places=6)
        hold = pm["holdout_quant"]
        self.assertEqual(hold["n"], 43)          # non-Q4_K_M (Q8_0/Q6_K) pp512 rows never used for the fit
        self.assertLess(hold["mdape_pct"], 15)
        self.assertLess(hold["mape_pct"], 15)
        # Long-prompt holdout: P40 Bielik 11B at 2048/4096/8192 prompt tokens (never used at those lengths).
        long = pm["long_prompt"]
        self.assertEqual(long["n"], 3)
        self.assertEqual([r["prompt_tokens"] for r in long["rows"]], [2048, 4096, 8192])
        self.assertLess(long["mdape_pct"], 15)
        # With the length term the P40 sweep now under-predicts slightly instead of over-predicting.
        self.assertTrue(all(-20 < r["error_pct"] < 0 for r in long["rows"]))
        # Second-architecture long-prompt holdout: six one-card P100 rows at 2048 tokens (9B to 27B models).
        p100long = pm["long_prompt_p100"]
        self.assertEqual(p100long["n"], 6)
        self.assertLess(p100long["mdape_pct"], 5)     # size + length terms: was 17.3% with a single flat TFLOPS
        self.assertLess(p100long["min_error_pct"], 0)  # small models (Qwen3.5 9B) are now under-predicted
        self.assertLess(p100long["max_error_pct"], 10)
        by_model = {r["model"]: r["error_pct"] for r in p100long["rows"]}
        self.assertLess(abs(by_model["Qwen3.6 27B"]), 10)   # 27B large-model row was +58.5% before the size/length terms
        self.assertLess(abs(by_model["Mistral Small 3.2 24B"]), 10)
        self.assertLess(abs(by_model["Qwen3.5 9B"]), 20)
        # Agile two-card P40 Llama 3.3 70B measured 101.3 tok/s; the fitted P40 TFLOPS predicts within 10%.
        self.assertLess(abs(pm["p40_two_card_70b_pp512_predicted"] / 101.3 - 1), 0.10)

    def test_planner_formulas_stay_in_sync(self):
        self.assertEqual(calibrate.EFF, 55.0)
        # The reserve is adjustable (o.reserve, training-only default); synthetic models keep their workspace.
        planner = (ROOT / "planner.js").read_text(encoding="utf-8")
        self.assertIn("prompt:512,reserve:1.25", planner)
        self.assertIn("reserve:m.workspace||(o.reserve??defaults.reserve)", planner)
        self.assertIn("tflops:0.5", planner)   # CPU-layer prefill estimate shares the 0.5 TFLOPS assumption
        self.assertIn("beta:d.cal_tflops_beta??0,alpha:d.cal_length_alpha??0", planner)
        self.assertIn("sizeScale", planner) and self.assertIn("lengthScale", planner)
        self.assertIn("d.vram_gb*GIB-w.reserve", planner)
        self.assertIn("d.cal_r??o.eff/100", planner)
        self.assertIn("d.cal_overhead_ms??0", planner)
        self.assertIn("d.cal_tflops??d.tflops", planner)
        self.assertIn("budget:2500,frontier:4000,prompt:512", planner)
        self.assertIn("function curve(", planner)
        self.assertIn("Cheapest to reach", (ROOT / "planner-ui.js").read_text(encoding="utf-8"))
        # Models without kvMb/params keep the original workload formulas.
        row = next(r for r in self.records if r["model_key"] == "32")
        res = calibrate.run_simulator([row], self.extra, reserve=self.reserve)[0]
        self.assertTrue(res["fit"])
        self.assertAlmostEqual(res["w"]["weights"], 19.85)
        self.assertAlmostEqual(res["w"]["cache"], 2 * 2 * 128 * 8 * 64 * row["context"] / 1e9)
        self.assertEqual(res["w"]["reserve"], 1.25)


class OutputTests(unittest.TestCase):
    def test_calibrate_script_writes_artifacts(self):
        subprocess.run(["python", "build_lab.py"], cwd=ROOT, check=True)
        result = subprocess.run(["python", "calibrate.py"], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertIn("holdout_depth", result.stdout)
        self.assertIn("Unseen-device default error", result.stdout)
        subprocess.run(["python", "build_lab.py"], cwd=ROOT, check=True)
        with (ROOT / "calibration.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 460)
        self.assertEqual([r["id"] for r in rows if r["sim_fit"] != "True"],["lla-single:126"])
        fitted = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))
        hetero = fitted["metrics"]["by_split"]["holdout_hetero"]["overhead"]
        self.assertEqual(hetero["n"], 1)
        self.assertAlmostEqual(hetero["mdape_pct"],46.01,places=2)  # proxy split, not the adaptive proposal
        self.assertEqual(fitted["metrics"]["by_split"]["holdout_hetero"]["baseline"]["n"], 1)
        self.assertEqual(fitted["params"]["train_rows"], 178)
        self.assertEqual(fitted["params"]["reserve_gb"], 1.25)
        self.assertEqual(fitted["metrics"]["by_split"]["holdout_depth"]["overhead"]["n"], 238)
        self.assertEqual(fitted["metrics"]["by_split"]["holdout_backend"]["overhead"]["n"], 14)
        self.assertEqual(fitted["metrics"]["by_split"]["holdout_model"]["overhead"]["n"], 3)
        self.assertEqual(fitted["metrics"]["by_split"]["holdout_p100_dual"]["overhead"]["n"], 7)
        self.assertEqual(fitted["metrics"]["unseen_device"]["uncovered_profiles"], ["ARC130V", "RX7700XT", "T4"])
        self.assertEqual(fitted["params"]["confidence"]["P40"]["class"], "measured")
        self.assertEqual(fitted["params"]["confidence"]["A770"]["class"], "sparse")
        self.assertEqual(fitted["params"]["confidence"]["P100"]["class"], "measured")
        self.assertEqual(fitted["params"]["confidence"]["3070"]["class"], "sparse")
        self.assertEqual(fitted["params"]["confidence"]["1660S"]["class"], "sparse")
        self.assertEqual(fitted["params"]["confidence"]["RX7700XT"]["class"], "uncalibrated")
        self.assertEqual(set(fitted["metrics"]["sensitivity"]["scenarios"]),
                         {"adopted", "sparse_slower", "sparse_faster", "weak_cards_default"})
        self.assertEqual(sum(fitted["metrics"]["not_fitting"].values()),1)
        for key in ("mdape_pct", "mape_pct", "p90_ape_pct", "bias_pct"):
            self.assertTrue(math.isfinite(fitted["metrics"]["by_split"]["holdout_depth"]["overhead"][key]))
        page = (ROOT / "calibration.html").read_text(encoding="utf-8")
        self.assertIn("Hardware calibration", page)
        self.assertIn("Capacity calibration", page)
        self.assertIn("Evidence behind each card", page)
        self.assertIn("Decision sensitivity", page)
        self.assertIn("Backend matters", page)
        self.assertIn("Vulkan (#10879)", page)
        self.assertIn("Prompt processing (prefill, time to first token)", page)
        self.assertIn("Train median abs error", page)
        self.assertIn("A second-architecture long-prompt holdout", page)
        self.assertIn("Held-out deeper-context error by quantisation", page)
        self.assertEqual(fitted["params"]["prefill"]["devices"]["P40"]["train_rows"], 5)
        self.assertLess(fitted["metrics"]["prefill"]["holdout_quant"]["mdape_pct"], 15)
        self.assertEqual(fitted["metrics"]["prefill"]["long_prompt"]["n"], 3)
        self.assertEqual(fitted["metrics"]["prefill"]["long_prompt_p100"]["n"], 6)
        self.assertLess(fitted["metrics"]["prefill"]["long_prompt_p100"]["mdape_pct"], 5)
        self.assertEqual(fitted["metrics"]["prefill"]["length_fit_rows"], 3)
        self.assertAlmostEqual(fitted["params"]["prefill"]["length_alpha"], 0.134, places=3)
        self.assertEqual(fitted["params"]["prefill"]["devices"]["P100"]["size_beta"], 0.271)
        self.assertEqual(fitted["metrics"]["quant_check"]["Q4_K_M"]["n"], 149)
        self.assertEqual(fitted["metrics"]["quant_check"]["Q8_0"]["n"], 83)
        self.assertLess(abs(fitted["metrics"]["quant_check"]["Q4_K_M"]["mdape_pct"]
                            - fitted["metrics"]["quant_check"]["Q8_0"]["mdape_pct"]), 2.0)
        self.assertRegex(fitted["generated"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertIn("Local LLM Advisor", page)
        self.assertIn("ARC130V", page)
        self.assertIn("T4", page)
        # build_lab.py must have injected the fitted parameters (and the V100 alias) into the bundle.
        bundle = (ROOT / "GPU Lab.html").read_text(encoding="utf-8")
        self.assertIn('"cal_r"', bundle)
        self.assertIn('"cal_overhead_ms"', bundle)
        self.assertIn('"cal_tflops"', bundle)
        self.assertIn('"cal_tflops_beta"', bundle)
        self.assertIn('"cal_length_alpha"', bundle)
        self.assertIn('"cal_class": "sparse"', bundle)
        self.assertIn('"cal_class": "uncalibrated"', bundle)
        self.assertIn("calibration.json", (ROOT / "build_lab.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
