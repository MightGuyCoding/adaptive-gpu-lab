import io
import unittest
from share_benchmark import summary

HEADER = "n_prompt,n_gen,avg_ts,n_gpu_layers,model_filename,extra\n"
ROW = "0,128,15.56,99,secret.gguf,private\n"


class ShareBenchmarkTests(unittest.TestCase):
    def test_only_allowed_numbers(self):
        data = HEADER + "512,0,999,99,secret,extra\n" + ROW
        self.assertEqual(summary(io.StringIO(data)), {
            "n_prompt": 0, "n_gen": 128, "avg_ts": 15.56, "n_gpu_layers": 99})

    def test_selection(self):
        data = HEADER + ROW + ROW.replace("15.56", "8")
        with self.assertRaisesRegex(ValueError, "Multiple"):
            summary(io.StringIO(data))
        self.assertEqual(summary(io.StringIO(data), 2)["avg_ts"], 8)
        with self.assertRaises(ValueError):
            summary(io.StringIO(data), 3)

    def test_invalid(self):
        for row in ("", ROW.replace("0,128", "512,128"), ROW + ",extra",
                    *(ROW.replace("15.56", x) for x in ("nan", "inf", "-1", "0"))):
            with self.subTest(row=row), self.assertRaises(ValueError):
                summary(io.StringIO(HEADER + row))
