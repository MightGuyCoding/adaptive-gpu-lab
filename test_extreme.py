import math
import unittest

from extreme_search import race


class RaceTests(unittest.TestCase):
    def run_race(self, t, n=2, **kw):
        calls = []

        def trial(c, s):
            i = c["id"]
            calls.append((s, i))
            v = t[(s, i)]
            if isinstance(v, BaseException):
                raise v
            return v if isinstance(v, dict) else {"samples": list(v)}

        r = race([{"id": i} for i in range(n)], trial, **kw)
        self.assertIsInstance(r["scores"], list)
        self.assertIsInstance(r["history"], list)
        return r, calls

    def assert_err(self, e, cls):
        self.assertEqual(set(e), {"stage", "index", "error"})
        self.assertIn(e["error"], (cls, cls.__name__))

    def test_exact_order_single_finalist(self):
        d = {
            ("screen", 0): [100],
            ("screen", 1): [120],
            ("screen", 2): [140],
            ("forward", 0): [100],
            ("forward", 2): [120],
            ("reverse", 0): [100],
            ("reverse", 2): [120],
        }
        r, c = self.run_race(d, n=3, finalists=1)
        self.assertEqual(
            c,
            [
                ("screen", 0),
                ("screen", 1),
                ("screen", 2),
                ("forward", 0),
                ("forward", 2),
                ("reverse", 2),
                ("reverse", 0),
            ],
        )
        self.assertEqual(r["winner"], 2)
        self.assertEqual(
            r["history"][0],
            {"stage": "screen", "index": 0, "median": 100, "samples": [100]},
        )

    def test_forward_order_and_screen_drop(self):
        d = {
            ("screen", 0): [100],
            ("screen", 1): [110],
            ("screen", 2): [140],
            ("screen", 3): [130],
            ("forward", 0): [100],
            ("forward", 2): [130],
            ("forward", 3): [115],
            ("reverse", 0): [100],
            ("reverse", 2): [130],
            ("reverse", 3): [110],
        }
        r, c = self.run_race(d, n=4, finalists=2)
        self.assertEqual(
            c[:7],
            [
                ("screen", 0),
                ("screen", 1),
                ("screen", 2),
                ("screen", 3),
                ("forward", 0),
                ("forward", 2),
                ("forward", 3),
            ],
        )
        self.assertEqual((len(c), c[-1]), (10, ("reverse", 0)))
        self.assertEqual(
            {x for x in c[7:]}, {("reverse", 0), ("reverse", 2), ("reverse", 3)}
        )
        self.assertNotIn(1, [i for s, i in c[4:]])
        self.assertEqual(r["winner"], 2)

    def test_screening_tie_stable(self):
        d = {
            (s, i): v
            for s in ("forward", "reverse")
            for i, v in ((0, [100]), (1, [120]), (2, [120]), (3, [120]))
        }
        d.update(
            {
                ("screen", 0): [100],
                ("screen", 1): [130],
                ("screen", 2): [130],
                ("screen", 3): [130],
            }
        )
        r, c = self.run_race(d, n=4, finalists=1)
        self.assertEqual(
            c[4:], [("forward", 0), ("forward", 1), ("reverse", 1), ("reverse", 0)]
        )
        self.assertEqual(r["winner"], 1)

    def test_best_worst_case_ratio(self):
        d = {
            ("screen", 0): [100],
            ("screen", 1): [150],
            ("screen", 2): [140],
            ("forward", 0): [100],
            ("forward", 1): [140],
            ("forward", 2): [112],
            ("reverse", 0): [100],
            ("reverse", 1): [108],
            ("reverse", 2): [112],
        }
        r, _ = self.run_race(d, n=3, finalists=2)
        self.assertEqual(r["winner"], 2)

    def test_strict_gain_boundary(self):
        d = {
            ("screen", 0): [100],
            ("screen", 1): [130],
            ("forward", 0): [100],
            ("forward", 1): [125],
            ("reverse", 0): [100],
            ("reverse", 1): [125],
        }
        r, _ = self.run_race(d, n=2, finalists=1, min_gain=0.25)
        self.assertEqual(r["winner"], 0)

    def test_transient_win_matched_baseline(self):
        d = {
            ("screen", 0): [100],
            ("screen", 1): [130],
            ("forward", 0): [100],
            ("forward", 1): [140],
            ("reverse", 0): [105],
            ("reverse", 1): [107],
        }
        r, _ = self.run_race(d, n=2, finalists=1)
        self.assertEqual(r["winner"], 0)

    def test_stage_order_matched_baseline_pass(self):
        d = {
            ("screen", 0): [100],
            ("screen", 1): [130],
            ("forward", 0): [200],
            ("forward", 1): [220],
            ("reverse", 0): [50],
            ("reverse", 1): [70],
        }
        r, _ = self.run_race(d, n=2, finalists=1)
        self.assertEqual(r["winner"], 1)

    def test_invalid_baseline_samples(self):
        for bad in ([], [0.0], [-1.0], [math.nan], [math.inf]):
            with self.subTest(bad=bad):
                d = {
                    ("screen", 0): bad,
                    ("screen", 1): [130],
                    ("forward", 0): [100],
                    ("forward", 1): [120],
                    ("reverse", 0): [100],
                    ("reverse", 1): [120],
                }
                r, _ = self.run_race(d, n=2, finalists=1)
                self.assertIsNone(r["winner"])
                e = next(
                    h
                    for h in r["history"]
                    if h["stage"] == "screen" and h["index"] == 0
                )
                self.assert_err(e, ValueError)

    def test_invalid_challenger_dropped(self):
        d = {
            ("screen", 0): [100],
            ("screen", 1): [-1],
            ("screen", 2): [130],
            ("forward", 0): [100],
            ("forward", 1): [999],
            ("forward", 2): [120],
            ("reverse", 0): [100],
            ("reverse", 1): [999],
            ("reverse", 2): [120],
        }
        r, c = self.run_race(d, n=3, finalists=1)
        self.assertEqual(r["winner"], 2)
        self.assertNotIn(1, [i for s, i in c if s != "screen"])
        e = next(h for h in r["history"] if h["stage"] == "screen" and h["index"] == 1)
        self.assert_err(e, ValueError)

    def test_timeout_class_only_no_path_leak(self):
        err = TimeoutError("private.py secret")
        d = {
            ("screen", 0): [100],
            ("screen", 1): [150],
            ("screen", 2): [130],
            ("forward", 0): [100],
            ("forward", 1): err,
            ("forward", 2): [120],
            ("reverse", 0): [100],
            ("reverse", 1): [120],
            ("reverse", 2): [115],
        }
        r, _ = self.run_race(d, n=3, finalists=2)
        self.assertEqual(r["winner"], 2)
        e = next(h for h in r["history"] if h["stage"] == "forward" and h["index"] == 1)
        self.assert_err(e, TimeoutError)
        self.assertNotIn("secret", repr(r))
        self.assertNotIn("private.py", repr(r))


class IntegrationTests(unittest.TestCase):
    def test_counts(self):
        from extreme_workload import _generated

        self.assertEqual(_generated({"tokens_predicted": 3, "tokens": []}), 3)
        with self.assertRaises(RuntimeError):
            _generated({"tokens_predicted": 2, "tokens": [1]})

    def test_local_probes(self):
        from unittest.mock import patch

        import extreme_workload as w

        def dummy(port, prompt, n_predict, ignore_eos=True):
            answers = dict(w._PROBES)
            return {
                "tokens_predicted": n_predict,
                "content": answers.get(prompt, "test"),
            }

        with patch.object(w, "_post", dummy):
            result = w.evaluate(7777, 32, 3)
            self.assertEqual(result["passed"], 3)
            self.assertEqual(len(result["pair"]), 3)
        with self.assertRaises(ValueError):
            w.evaluate("remote")

    def test_invalid_base_confirmation(self):
        def trial(cfg, stage):
            if cfg == 0 and stage == "reverse":
                return {"samples": [True]}
            return {"samples": [10 + cfg]}

        self.assertIsNone(race([0, 1], trial)["winner"])

    def test_backends_separate_devices(self):
        import subprocess
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import extreme

        def listing(command, **kwargs):
            name = Path(command[0]).parent.name
            desc = (
                "Vulkan0: Arc"
                if name == "llama"
                else "OPENVINO0: CPU (16000 MiB, 0 MiB free)\nOPENVINO1: GGML_OPENVINO_DEVICE=GPU"
            )
            return subprocess.CompletedProcess(
                command, 0, desc + " (8000 MiB, 7000 MiB free)", ""
            )

        with (
            TemporaryDirectory() as tmp,
            patch.object(extreme.subprocess, "run", listing),
        ):
            for name in ["llama", "llama-openvino-test"]:
                folder = Path(tmp) / name
                folder.mkdir()
                (folder / ("llama-bench" + extreme.SUFFIX)).touch()
            pool = extreme.candidates(Path(tmp), 4, 1)
            self.assertEqual(pool[0]["devices"], ["Vulkan0"])
            self.assertEqual(pool[-1]["devices"], ["OPENVINO1"])
            self.assertTrue(all(len(c["devices"]) <= 1 for c in pool))
