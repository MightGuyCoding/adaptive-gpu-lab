"""Regression checks on saved CPU answers. No model download required."""
import json
from pathlib import Path
import unittest


class QualityResults(unittest.TestCase):
    def test_paired_counts(self):
        data = json.loads(Path(__file__).with_name("precision_quality.json").read_text())
        gold = data["truth"]
        runs = data["runs"]
        self.assertEqual(len(gold), 160)
        self.assertEqual(len(set(data["ids"])), len(gold))
        for name in ("BF16", "Q8", "Q5", "Q4"):
            self.assertEqual(runs[name]["bits"], [int(name.lstrip("QBF"))]*24)
        for run in runs.values():
            answers = run["answers"]
            self.assertLessEqual(set(answers), set("ABCD"))
            pairs = list(zip(answers, runs["Q8"]["answers"], gold, strict=True))
            self.assertEqual(run["correct"], sum(a == t for a,b,t in pairs))
            self.assertEqual(run["changed"], sum(a != b for a,b,t in pairs))
            self.assertEqual(run["lost"], sum(a != t == b for a,b,t in pairs))
            self.assertEqual(run["recovered"], sum(a == t != b for a,b,t in pairs))
            self.assertEqual(run["delta_pp"], 100*(run["recovered"]-run["lost"])/len(gold))

    def test_frozen_snapshots(self):
        root = Path(__file__).parent
        runs = json.loads((root/"precision_quality.json").read_text())["runs"]
        configs = json.loads((root/"precision_candidates.json").read_text())["candidates"]
        self.assertTrue(configs)
        for c in configs:
            bits = c["bits"]
            self.assertEqual(len(bits), 64)
            self.assertLessEqual(set(bits), {4,5,8})
            mapped = [bits[int((i+.5)*64/24)] for i in range(24)]
            if len(set(mapped)) == 1 and bits.count(mapped[0]) == 63:
                j = next(j for j,b in enumerate(bits) if b != mapped[0])
                mapped[j*24//64] = bits[j]
            self.assertEqual(runs["mix_"+c["name"]]["bits"], mapped)
