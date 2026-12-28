from unittest import TestCase

from mixed_experiment import learn, run


class MixedTransferTests(TestCase):
    def test_held_out_rates_cannot_change_fit(self):
        rows = run()
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r["role"] == "test" for r in rows), 4)
        self.assertEqual(len(learn(rows)), 2)
        changed = [dict(r, tg128=999) if r["role"]=="test" else r for r in rows]
        self.assertEqual(learn(changed), learn(rows))
        for row in rows:
            self.assertTrue(all(int(n)>0 for n in row["layers"].split("/")))
        cuda = next(r for r in rows if r["shares"]=="24/5/5")
        self.assertEqual(cuda["layers"], "45/10/9")
        self.assertAlmostEqual(cuda["corrected"], 15.39, places=2)
        self.assertTrue(any(r["after_pct"] > r["before_pct"] for r in rows if r["role"]=="test"))
