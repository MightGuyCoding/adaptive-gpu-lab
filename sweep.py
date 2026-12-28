"""Sweep pipeline depth and buffer count for the sample workload."""
import csv
import json
import sys
from pathlib import Path

from fabric import Lab


def main():
    cfg = json.loads(Path(__file__).with_name("experiment.json").read_text(encoding="utf-8-sig"))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["microbatches", "buffers", "feasible", "placement", "best_ms", "equal_ms"])
    for batches in (1, 2, 4, 8, 16):
        for slots in (1, 2):
            cfg["workload"].update(microbatches=batches, buffers=slots)
            lab = Lab(cfg)
            best, count = lab.search()
            equal = lab.equal()
            out.writerow([batches, slots, count, best.placement if best else "",
                          round(best.elapsed, 3) if best else "",
                          round(equal.elapsed, 3) if equal else ""])


if __name__ == "__main__":
    main()
