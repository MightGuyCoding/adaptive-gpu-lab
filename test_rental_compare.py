"""Checks for rental/compare_pair.py (Session B default vs adaptive split comparison)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rental import compare_pair

ROOT = Path(__file__).parent
HEADER = "model_filename,n_prompt,n_gen,n_depth,avg_ts,tensor_split"
ROWS = [
    # prefill rows must be ignored
    "Qwen2.5-14B-Instruct-Q4_K_M.gguf,512,0,0,7000.0,0.00",
    # default (proportional-ish) split
    "Qwen2.5-14B-Instruct-Q4_K_M.gguf,0,128,0,41.5,0.00",
    "Qwen2.5-14B-Instruct-Q4_K_M.gguf,0,128,4096,39.0,0.00",
    "Qwen2.5-32B-Instruct-Q4_K_M.gguf,0,128,0,20.0,0.00",
    "Qwen2.5-32B-Instruct-Q4_K_M.gguf,0,128,4096,18.0,0.00",
]
ADAPTIVE = [
    'Qwen2.5-14B-Instruct-Q4_K_M.gguf,0,128,0,59.9,"48,0"',
    'Qwen2.5-14B-Instruct-Q4_K_M.gguf,0,128,4096,55.0,"48,0"',
    'Qwen2.5-32B-Instruct-Q4_K_M.gguf,0,128,0,22.8,"49,15"',
    'Qwen2.5-32B-Instruct-Q4_K_M.gguf,0,128,4096,20.0,"49,15"',
]
PLANNER = {
    "cards": ["V100", "3060"],
    "models": {
        "14": {"adaptive": {"fit": True, "rate": 59.885}, "proportional": {"fit": True, "rate": 41.53}},
        "32": {"adaptive": {"fit": True, "rate": 22.762}, "proportional": {"fit": True, "rate": 20.771}},
    },
}


class ComparePairTests(unittest.TestCase):
    def test_model_key_and_decode_row_filtering(self):
        self.assertEqual(compare_pair.model_key("models/Qwen2.5-14B-Instruct-Q4_K_M.gguf"), "14")
        self.assertEqual(compare_pair.model_key("Qwen2.5-32B-Instruct-Q4_K_M.gguf"), "32")
        self.assertIsNone(compare_pair.model_key("Llama-3.1-8B-Instruct-Q4_K_M.gguf"))

    def test_compare_default_vs_adaptive_and_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            default = tmp / "default.csv"
            adaptive = tmp / "adaptive.csv"
            planner = tmp / "planner.json"
            default.write_text(HEADER + "\n" + "\n".join(ROWS) + "\n", encoding="utf-8")
            adaptive.write_text(HEADER + "\n" + "\n".join(ADAPTIVE) + "\n", encoding="utf-8")
            planner.write_text(json.dumps(PLANNER), encoding="utf-8")
            rows = compare_pair.compare(default, adaptive, planner)
            self.assertEqual(len(rows), 4)   # 2 models x depths 0 and 4096
            r14_0 = next(r for r in rows if r["model_key"] == "14" and r["depth"] == 0)
            self.assertEqual((r14_0["default_tps"], r14_0["adaptive_tps"]), (41.5, 59.9))
            self.assertAlmostEqual(r14_0["adaptive_gain_pct"], (59.9 / 41.5 - 1) * 100, places=1)
            self.assertIsNone(r14_0["planner_gain_pct"])          # planner simulation is at context 4096
            self.assertEqual(r14_0["adaptive_tensor_split"], "48,0")
            r14_4 = next(r for r in rows if r["model_key"] == "14" and r["depth"] == 4096)
            self.assertAlmostEqual(r14_4["planner_gain_pct"], (59.885 / 41.53 - 1) * 100, places=1)
            r32_4 = next(r for r in rows if r["model_key"] == "32" and r["depth"] == 4096)
            self.assertAlmostEqual(r32_4["adaptive_gain_pct"], (20.0 / 18.0 - 1) * 100, places=1)
            md = compare_pair.markdown(rows)
            self.assertIn("| Qwen2.5 14B | 4096 |", md)
            self.assertIn("+44.3%", md)   # measured gain for 14B at depth 0
            self.assertIn("49,15", md)
            # CLI writes JSON and prints the markdown table.
            out_json = tmp / "out.json"
            result = subprocess.run([sys.executable, "rental/compare_pair.py", "--default", str(default),
                                     "--adaptive", str(adaptive), "--planner-json", str(planner),
                                     "--json", str(out_json)], cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertIn("Adaptive gain", result.stdout)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))[0]["model_key"], "14")

    def test_missing_one_side_reports_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            default = tmp / "default.csv"
            adaptive = tmp / "adaptive.csv"
            default.write_text(HEADER + "\n" + "\n".join(ROWS) + "\n", encoding="utf-8")
            adaptive.write_text(HEADER + "\n" + ROWS[1] + "\n", encoding="utf-8")   # only 14B depth 0
            rows = compare_pair.compare(default, adaptive)
            r32 = next(r for r in rows if r["model_key"] == "32" and r["depth"] == 0)
            self.assertIsNone(r32["adaptive_tps"])
            self.assertIsNone(r32["adaptive_gain_pct"])


if __name__ == "__main__":
    unittest.main()
