"""Local CPU matrix-vector tuning experiment. Requires NumPy."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import platform
import sqlite3
import statistics
import time
from pathlib import Path

import numpy as np


def candidates():
    yield "matmul", lambda a, x: a @ x
    yield "einsum", lambda a, x: np.einsum("ij,j->i", a, x)
    for size in (32, 128, 512):
        def blocked(a, x, tile=size):
            y = np.empty(len(a), dtype=a.dtype)
            for i in range(0, len(a), tile):
                np.matmul(a[i:i+tile], x, out=y[i:i+tile])
            return y
        yield f"rows{size}", blocked


def main():
    rng = np.random.default_rng(2026)
    db = sqlite3.connect(Path(__file__).with_name("research.sqlite"))
    try:
        db.execute("""create table if not exists cpu_trials(
          processor text, numpy text,
          rows integer, columns integer, variant text, max_error real, median_us real)""")
        recorded = []
        for rows, cols in [(257, 513), (1024, 2048), (2048, 4096)]:
            a = rng.standard_normal((rows,cols),dtype=np.float32)
            x = rng.standard_normal(cols,dtype=np.float32)
            ref = a.astype(np.float64) @ x.astype(np.float64)
            variants = list(candidates())
            samples, errors = {}, {}
            for name, fn in variants:
                out = fn(a,x)
                errors[name] = float(np.max(np.abs(out-ref)))
                if np.allclose(out,ref,rtol=1e-5,atol=2e-4):
                    samples[name] = []
            for _ in range(11):
                rng.shuffle(variants)
                for name, fn in variants:
                    if name not in samples:
                        continue
                    start = time.perf_counter_ns()
                    fn(a,x)
                    samples[name].append((time.perf_counter_ns()-start)/1000)
            medians = {k:statistics.median(v) for k,v in samples.items()}
            for k in errors:
                recorded.append((platform.processor(), np.__version__, rows, cols, k, errors[k], medians.get(k)))
            if not medians:
                raise RuntimeError("No numerically valid candidates")
            print(rows,cols,len(medians),"passed",min(medians,key=medians.get),medians)
        for row in recorded:
            db.execute("""delete from cpu_trials where processor=? and numpy=? and rows=? and columns=? and variant=?""",
                       row[:5])
        db.executemany("""insert into cpu_trials(processor,numpy,rows,columns,variant,max_error,median_us)
                          values(?,?,?,?,?,?,?)""", recorded)
        db.commit()
        db.execute("vacuum")
    finally:
        db.close()


if __name__ == "__main__":
    main()
