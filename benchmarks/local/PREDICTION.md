# Blind prediction: Llama 2 7B Q4_0 on laptop Arc 130V (Vulkan)

Recorded **before** the first local measurement (2026-12-19). Profile `ARC130V` has spec values only
(`Intel`, `Battlemage`, 9 GB usable shared memory, 136.5 GB/s LPDDR5X-8533, 3.3 FP32 TFLOPS,
Vulkan, price 0 / not buyable) and zero training rows, so `calibrate.py` treats it as an unseen device:
planner default bandwidth efficiency **55%**, zero fitted overhead, no fitted prefill parameters.

## Default simulator prediction (unseen-device path)

Code path: `calibrate.run_simulator` -> `calibrate_predict.js` -> `planner.js` `workstation`
with `eff: 55`, `policy: "experimental"`, `offload: false`, `reserve: 1.25` GB, strategy `capacity`
(one card, so all 32 layers on ARC130V). Decode uses the Llama 2 7B Q4_0 record used by the
scoreboards (`weights_gb = 3.825807040`, 32 layers, hidden 4096, KV 32 heads x 128, context 64
from `tg_n/2 = 64`). Prompt processing is the same planner's `evaluate` prefill term at P = 512
with the uncalibrated profile's 3.3 TFLOPS compute field.

| Metric | Predicted tok/s | How |
| --- | ---: | --- |
| tg128 (decode) | **19.45** | traffic 3.859361472 GB / (136.5 GB/s * 0.55) = 51.41 ms/token -> 19.4527 tok/s |
| pp512 (prefill) | **240.10** | 7037.151 GFLOP / 3.3 TFLOPS = 2.132 s for 512 tokens -> 240.097 tok/s (TTFT 2132 ms) |

## Alias guess using Arc B580's fitted calibration

Labelled as a guess only: `ARC130V` is **not** an alias in `calibration.json` because alias matching
requires the same vendor, architecture and nominal bandwidth, and B580 is 456 GB/s. If ARC130V
inherited B580's fitted values instead:

- B580 decode fit: `r = 0.67725023024` of nominal bandwidth, `overhead_ms = 0.0`
  -> 3.859361472 GB / (136.5 GB/s * 0.67725023024) = 41.75 ms/token -> **23.95 tok/s** tg128.
- B580 prefill fit: `tflops_eff = 23.074` TFLOPS (size_beta 0, P=512 so length term is 1)
  -> **1678.79 tok/s** pp512 (TTFT about 305 ms).

The measured command runs `-fa 0,1`, so the result records both flash-attention states; the
prediction above is the simulator's single unqualified number.
