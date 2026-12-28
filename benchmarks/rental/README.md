# First-party rental measurements (held out)

Put raw `llama-bench -o csv` output and its JSON manifest here after a rented-GPU session.
`calibrate.py` reads every `*.json` + CSV pair, keeps all rows in the `holdout_rental` split (never
fitted), prints them in the calibration report, and checks them against the fitted decode and
prefill parameters. Nothing in this folder is used for training.

## Files produced by the rental scripts

- `rental/session_a.sh` (single card) writes `rental-<date>-<profile>-sessionA.csv` and `.json`.
- `rental/session_b.sh` (two-card pair) writes `rental-<date>-<card0>+<card1>-default.csv`/`.json`
  (llama.cpp `-sm layer`, no `-ts`) and `...-adaptive.csv`/`.json` (planner.js speed-first `-ts`).
- Copy those CSV + JSON pairs into this folder unchanged. Host facts, `nvidia-smi topo -m` output,
  directional `copy_bandwidth.csv` and raw error logs stay in the session output directory on the
  rented host and are not needed by `calibrate.py` (mention their key numbers in the manifest
  `notes` or the dev log if they matter).

## Manifest schema

```json
{
  "date": "2026-12-20",
  "session": "A",
  "cards": ["V100-32"],
  "variant": "single",
  "file": "rental-2026-12-20-V100-32-sessionA.csv",
  "notes": "optional host/clocks/topology notes"
}
```

- `cards` are profile ids from `profiles.csv`, in the host's `CUDA_VISIBLE_DEVICES` order; one id
  for session A, two different ids for session B. `source` defaults to `rental-<date>-<cards joined by +>`.
- `file` is the llama-bench CSV in the same folder. `variant` is optional and is copied into each
  row's note.
- The CSV must be the unmodified `llama-bench -o csv` output (columns `model_filename`, `model_size`,
  `n_prompt`, `n_gen`, `n_depth`, `avg_ts`, plus the metadata columns). Recognised model filename
  tokens are Qwen2.5 7B/14B/32B, Llama 3.1 8B, Llama 2 7B, Qwen3 14B and Qwen3 8B; the quantisation
  token (for example `Q4_K_M`, `Q8_0`, `Q4_0`) is parsed from the filename.
- Decode rows (`n_gen > 0`) become calibration rows. Depth-0 `pp512` rows attach as the prefill
  column, and all depth-0 `pp` rows (`512`, `2048`, `4096`) are checked in the prefill holdout.

## Import check

```sh
python calibrate.py
python -m unittest
```

With no manifests here the `holdout_rental` split is empty and the rest of the calibration is
unchanged apart from the bundle hash. If a row does not fit the simulator's capacity model it is
reported under `not_fitting` like any other split; check the manifest card ids first.
