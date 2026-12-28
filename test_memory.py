import unittest
from compare import configure
from memory import MemoryLab
from test_fabric import fixture


def setup_case():
    cfg = fixture()
    cfg["host_link"] = dict(gbps=750, latency_us=0)
    return cfg


class MemoryTests(unittest.TestCase):
    def test_cold_pipeline(self):
        lab = MemoryLab(setup_case())
        warm, demand, pred, moved, _ = lab.benchmark()
        self.assertEqual((warm.elapsed, demand.elapsed, pred.elapsed), (7, 9, 8))
        self.assertEqual(moved, 1500)
        self.assertEqual(lab.replay(pred.stages, False)[1], moved)

    def test_streaming(self):
        cfg = setup_case()
        cfg["devices"] = cfg["devices"][:1]
        cfg["devices"][0]["vram_gb"] = 1.7
        cfg["workload"]["groups"][0]["count"] = 3
        cfg["workload"]["groups"][0]["cache_mb"] = 0
        lab = MemoryLab(cfg)
        warm, demand, pred, moved, _ = lab.benchmark()
        self.assertIsNone(warm)
        self.assertEqual((demand.elapsed, pred.elapsed, moved), (18, 13, 4500))
        self.assertEqual(pred.stages[0].allocated, 1700)
        log = []
        lab.replay(pred.stages, True, log)
        for a, b in zip(log, log[2:]):
            self.assertEqual(a[3], b[3])
            self.assertGreaterEqual(b[4], a[7])
        self.assertIsNone(lab.benchmark()[0])

    def test_one_slot_cannot_overlap(self):
        cfg = setup_case()
        cfg["devices"] = cfg["devices"][:1]
        cfg["devices"][0]["vram_gb"] = 1.1
        _, demand, pred, _, _ = MemoryLab(cfg).benchmark()
        self.assertEqual(pred.elapsed, demand.elapsed)
        cfg["devices"][0]["vram_gb"] = 1.04
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            MemoryLab(cfg).benchmark()

    def test_retain_prefix(self):
        cfg = setup_case()
        cfg["devices"] = cfg["devices"][:1]
        cfg["devices"][0]["vram_gb"] = 2.65
        cfg["workload"]["groups"][0]["count"] = 4
        lab = MemoryLab(cfg)
        _, _, pred, moved, _ = lab.benchmark()
        self.assertEqual(lab.layouts[pred.stages[0]].pinned, 1)
        self.assertEqual(moved, 7*750)

    def test_swap_duplicate_and_cap(self):
        cfg = setup_case()
        cfg["overrides"] = [dict(src="A", dst="B", gbps=1, latency_us=0)]
        catalog = dict(host_link=cfg["host_link"], extra_profiles={}, budget_gbps=12)
        trial = configure(cfg, catalog, ["A", "A"])
        self.assertEqual(list(MemoryLab(trial).devices), ["A", "A#2"])
        self.assertEqual(trial["host_link"]["gbps"], 6)
        self.assertEqual(trial["overrides"], [])
        self.assertEqual(cfg["host_link"]["gbps"], 750)
