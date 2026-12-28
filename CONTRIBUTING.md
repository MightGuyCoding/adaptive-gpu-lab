# Share a GPU benchmark

A useful report tells someone else what to run and what speed to expect. One measured result is enough. Reports from mixed cards, integrated GPUs and CPU offload setups are especially useful.

## 1. Measure generation speed

Use a public GGUF model you already have and a local build of llama.cpp. For example, in PowerShell 7.4+ or a POSIX shell, replace the model path and run the following from the repository root.

```sh
llama-bench -m MODEL.gguf -ngl 99 -p 0 -n 128 -r 5 -o csv > my-bench.csv
```

Record the actual device placement, build, backend and settings. If you compare two splits, keep the model, prompt depth and other settings fixed. Let the machine settle between runs. Report slow results too.

## 2. Review the numbers locally

```sh
python share_benchmark.py my-bench.csv
```

The helper uses only the Python standard library. It reads a UTF-8 llama-bench CSV and prints selected numeric fields from one generation-only row. It skips prompt processing. If the file contains multiple generation results, choose one with `--row 2` or another row number. Count from 1 after the header, including prompt rows.

Try it on the included data without installing llama.cpp.

```sh
python share_benchmark.py benchmarks/local/local-2026-12-19-ARC130V.csv --row 2
```

That row is a 128-token run at about 23.24 tokens/s. It is an example only. Share your own measurements.

## 3. Submit on GitHub

Open **Issues → New issue → Share a GPU benchmark**. Add your hardware, public model name, quantization, settings and the reviewed numbers. You can also enter the result by hand. Include average generation speed (`avg_ts`, tokens/s), token count (`n_gen`) and standard deviation (`stddev_ts`) when available.

**Public issues are linked to your GitHub account.** Only paste the reviewed summary. Keep raw CSV files, command logs, private prompts, paths, credentials and serial numbers off GitHub. The helper has no network access and sends nothing. You decide when to submit.

## Reviewing submissions

Check the model and hardware against the run settings. Separate prompt processing from token generation, label CPU offload, check for repeat submissions and ask about unexpected values. Keep the issue link with any accepted data. A new issue does not automatically affect the simulator or its calibration.
