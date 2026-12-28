import unittest
from fabric import Lab


def fixture(buffers=2):
    return dict(devices=[dict(id=k, vram_gb=1, memory_gbps=10, tflops=2) for k in "AB"],
                reserve_gb=0.1, link=dict(gbps=10, latency_us=0),
                workload=dict(microbatches=2, buffers=buffers, activation_mb=10,
                              groups=[dict(count=2, weights_mb=750, scratch_mb=80,
                                           cache_mb=50, traffic_mb=20, gflops=1)]))


class FabricTests(unittest.TestCase):
    def test_pipeline(self):
        lab = Lab(fixture())
        best, count = lab.search()
        self.assertEqual(count, 2)
        self.assertEqual(best.stages[0].allocated, 1000)
        self.assertEqual(best.first_ms, 5)
        self.assertEqual(best.elapsed, 7)
        self.assertEqual(best.transfer_ms, 2)
        self.assertEqual(len(best.events), 6)
        self.assertEqual(Lab(fixture(1)).equal().elapsed, 8)

    def test_backpressure(self):
        cfg = fixture()
        cfg["devices"][1]["memory_gbps"] = 1
        cfg["workload"]["microbatches"] = 4
        lab = Lab(cfg)
        run = lab.simulate(lab.equal().stages, True)
        self.assertEqual(run.elapsed, 83)
        self.assertIn((1, 2, 23, 24), run.events)

    def test_direction(self):
        cfg = fixture()
        cfg["overrides"] = [dict(src="A", dst="B", gbps=5, latency_us=500)]
        lab = Lab(cfg)
        self.assertEqual(lab.equal().first_ms, 6.5)
        self.assertEqual(lab.search()[0].placement, "B x1 > A x1")

    def test_per_device_limit(self):
        cfg = fixture()
        cfg["devices"][0]["vram_gb"] = .999
        cfg["devices"][1]["vram_gb"] = 1.5
        self.assertEqual(Lab(cfg).search(), (None, 0))

    def test_unused_device_and_compute_bound(self):
        cfg = fixture()
        cfg["devices"][0]["vram_gb"] = 2
        cfg["devices"][0]["tflops"] = 10
        cfg["workload"]["groups"][0]["gflops"] = 30
        best, count = Lab(cfg).search()
        self.assertEqual(count, 3)
        self.assertEqual(best.placement, "A x2")
        self.assertEqual(best.elapsed, 12)
        self.assertEqual(best.stages[0].allocated, 1800)

    def test_invalid(self):
        for bad in [0, -1, 1.5, True, float("nan")]:
            with self.assertRaises(ValueError):
                Lab(fixture(bad))
        with self.assertRaises(ValueError):
            Lab(fixture()).search(1)


if __name__ == "__main__":
    unittest.main()
