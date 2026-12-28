# Speculative decoding: Qwen2.5 7B Instruct Q4_K_M + Qwen2.5 0.5B Instruct Q8_0 draft on Arc 130V (Vulkan)

Date: 2026-12-20. Target `.local_bench/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf`
(4.683 GB, plain decode 15.56 tok/s measured in `RESULT_QWEN7B.md`). Draft
`.local_bench/models/qwen2.5-0.5b-instruct-q8_0.gguf` (0.676 GB). Server
`.local_bench/llama/llama-server.exe` (llama.cpp b13523 Vulkan), device Vulkan0 Intel Arc 130V
(9138 MiB). No `llama-speculative.exe` in this build; the draft flags are `-md/--spec-draft-model`,
`--spec-draft-n-max N`, `--spec-draft-n-min N`, `-devd/--spec-draft-device`,
`-ngld/--spec-draft-ngl`.

## Prediction (before measuring)

Recorded **before** any speculative decoding test was run (no server has been started with the
draft model yet). Plain decode of this 7B target was previously measured at 15.56 tok/s (FA off).

### Bandwidth arithmetic

Both models run on the same laptop memory, roughly ~94 GB/s effective shared bandwidth (nominal
LPDDR5X is 136.5 GB/s; the 7B Q4_K_M reaches about 73 GB/s effective, the rest going to Q4_K_M
dequant and Vulkan overhead). Per token:

- target Qwen2.5 7B Q4_K_M reads ~4.7 GB;
- draft Qwen2.5 0.5B Q8_0 reads ~0.68 GB (about 0.145x the target bytes).

Decode is bandwidth-bound, so verifying k drafted tokens together in one target batch costs about
one target token (a single pass over the same 4.7 GB of weights), plus a modest extra compute /
activation cost that grows with k: at 15-20 tokens in a batch the 7B matmuls start to be
compute-limited (~7.7 effective TFLOPS), so verification may be noticeably slower than one token
for n-max 16. The draft tokens are generated one at a time before verification, costing
`k * c` target-equivalents, where `c ≈ 0.15-0.25` with the draft on the GPU (0.68/4.7 ≈ 0.145
bytes ratio, plus small-model launch/occupancy overhead), and `c ≈ 0.4-0.6` with the draft on the
CPU (CPU reads the same shared memory, slower compute for Q8 on ~4-5 P-cores, and no overlap with
the target). Nothing overlaps: draft then verify are serial.

With accepted tokens per verification cycle `A(k, a) = (1 - a^(k+1)) / (1 - a)` for per-token
acceptance probability `a`, an independent-slot approximation, the speed-up is approximately
`A(k, a) / (1 + k*c)`. Taking c = 0.18 on GPU and c = 0.5 on CPU gives the table below.

### Expected acceptance rate per prompt type

Qwen2.5 0.5B is the same family and same tokenizer as the 7B, so token distributions align well
and acceptance should be high but clearly below 1 (the 0.5B is much weaker and occasionally picks
a different continuation): the target's greedy argmax is kept, acceptance is per draft token.

| Prompt type | Expected acceptance `a` | Reasoning |
| --- | ---: | --- |
| code (write a Python function, e.g. merge intervals) | ~0.70-0.80 | boilerplate syntax, indentation and common idioms are very predictable; 0.5B follows the function signature and docstring conventions |
| chat (friendly casual answer) | ~0.50-0.60 | open-ended phrasing, many equally likely next words; small model's style drifts from 7B first, so early rejections are common |
| summarise (~300-word paragraph -> 5 bullets) | ~0.55-0.65 | content words are copied from the source (helps), but bullet wording and ordering are free choices |
| rewrite/extract to JSON | ~0.75-0.85 | mostly copying spans out of the input into fixed keys/quotes; the lowest-entropy task, only key names and punctuation are open |

### Expected speed-up

| Config | Draft cost `c` | Chat `a=0.55` | Summarise `a=0.60` | Code `a=0.75` | JSON `a=0.80` |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpu_n4 | 0.18 | ~1.2x | ~1.3x | ~1.8x | ~1.9x |
| gpu_n8 | 0.18 | ~0.9x | ~1.01x | ~1.5x | ~1.6x |
| gpu_n16 | 0.18 (before verify-compute penalty) | ~0.6x | ~0.65x | ~1.0x | ~1.1x |
| cpu_n8 | 0.50 | ~0.5x | ~0.55x | ~0.7x | ~0.8x |

Expected overall outcome:

- **gpu_n4** should be the best all-round setting: ~1.2-1.9x, clear wins on code and JSON,
  modest win on chat/summarise.
- **gpu_n8** should still win on code/JSON (~1.5-1.6x) and be roughly neutral-to-slightly-slower
  on chat/summarise, because drafts beyond the first rejection are wasted bandwidth.
- **gpu_n16** is likely to be slower than plain on chat/summarise (~0.6x) and at best break-even
  on code/JSON: with `a ~ 0.75` only ~4 of 16 drafts are accepted on average but all 16 are paid
  for (16 * 0.68 GB ≈ 10.9 GB of draft reads versus 4.7 GB verify), and the 17-token verify batch
  adds compute time. It should only win if acceptance is exceptionally high (a > 0.85).
- **cpu_n8** should be **slower than plain everywhere** (0.5-0.8x): CPU draft tokens cost much more
  per token than a bandwidth-only estimate suggests, and the 0.5B Q8 on CPU competes with the
  GPU for the same LPDDR5X bandwidth. Even great acceptance (~0.8) cannot repay 8 CPU draft steps.
- Absolute throughput: plain is ~15.6 tok/s; best case gpu_n4 on JSON/code might reach ~25-30
  tok/s; any config on chat might fall to ~9-15 tok/s.

Per-token acceptance `a` is measured as `draft_n_accepted / draft_n`, where all k drafts are
submitted each cycle, so it should be roughly constant across n-max; the speed-up difference comes
from paying for rejected tail drafts, not from `a` changing much. The expected mean acceptance over
all tasks is around **0.65-0.70**.

## Measured

Measured 2026-12-20 after the prediction commit `ea61dc7`. No other llama process was running
before the run and none was left after it. One server at a time on 127.0.0.1:8099, one discarded
warm-up request (the code prompt) per config, then every prompt 3 times, temperature 0, seed 1,
max_tokens 256, `cache_prompt: false`, via `/v1/chat/completions`. Raw rows are in
`specdec/specdec-2026-12-20-ARC130V.csv` (one row per request, 60 rows) and summaries in
`specdec/specdec-2026-12-20-ARC130V.json`. Per-config server logs are in
`.local_bench/specdec_logs/<config>.log` (not committed).

### Command

From the repo root:

```sh
python benchmarks/local/run_specdec.py
```

(First smoke-tested with `python benchmarks/local/run_specdec.py --quick`, which writes only to
`.local_bench/specdec_logs/specdec-quick.*`.) Each config was started as:

```text
.local_bench\llama\llama-server.exe -m .local_bench\models\Qwen2.5-7B-Instruct-Q4_K_M.gguf -ngl 99 -c 4096 --host 127.0.0.1 --port 8099
```

plus, for draft configs:

```text
-md .local_bench\models\qwen2.5-0.5b-instruct-q8_0.gguf --spec-type draft-simple --spec-draft-n-max <N> --spec-draft-n-min 0 -devd <Vulkan0|none> -ngld <99|0>
```

with `gpu_n4`/`gpu_n8`/`gpu_n16` using `-devd Vulkan0 -ngld 99` and n-max 4/8/16, and `cpu_n8`
using `-devd none -ngld 0` and n-max 8. `--spec-draft-n-min 0` (which is also the build default)
was used for every draft config.

Two build facts found while running this:

- b13523 defaults `--spec-type` to `none`. Passing `-md` alone loads the draft model but does not
  activate speculative decoding (the smoke test showed no `draft_n` in `timings` and no speed-up;
  e.g. 15.36 vs 16.55 tok/s). Adding `--spec-type draft-simple` makes `draft_n` and
  `draft_n_accepted` appear under `timings` and implements the speculation. The script passes it
  for every draft config.
- The `timings` keys returned were `cache_n`, `predicted_ms`, `predicted_n`,
  `predicted_per_second`, `predicted_per_token_ms`, `prompt_ms`, `prompt_n`, `prompt_per_second`,
  `prompt_per_token_ms`, plus `draft_n` and `draft_n_accepted` for draft configs. Acceptance below
  is `draft_n_accepted / draft_n`.

### Results (mean +- std over 3 reps)

| Config | Prompt | Tokens generated | tok/s (mean +- std) | Acceptance | Speed-up vs plain | Same text as plain |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| plain | code | 256 | 14.90 +- 2.99 | — | 1.00x | ref |
| plain | chat | 256 | 13.12 +- 1.05 | — | 1.00x | ref |
| plain | summarise | 178 | 14.26 +- 0.45 | — | 1.00x | ref |
| plain | json | 59 | 15.46 +- 0.61 | — | 1.00x | ref |
| gpu_n4 | code | 256 | 19.81 +- 4.00 | 0.712 | 1.33x | False |
| gpu_n4 | chat | 256 | 11.29 +- 3.62 | 0.413 | 0.86x | False |
| gpu_n4 | summarise | 178 | 14.29 +- 1.01 | 0.410 | 1.00x | False |
| gpu_n4 | json | 59 | 26.90 +- 1.08 | 0.865 | 1.74x | True |
| gpu_n8 | code | 256 | 12.96 +- 3.84 | 0.526 | 0.87x | True |
| gpu_n8 | chat | 256 | 8.41 +- 3.93 | 0.242 | 0.64x | False |
| gpu_n8 | summarise | 178 | 11.53 +- 0.13 | 0.277 | 0.81x | False |
| gpu_n8 | json | 59 | 31.15 +- 0.14 | 0.911 | 2.02x | True |
| gpu_n16 | code | 256 | 15.86 +- 0.03 | 0.342 | 1.06x | True |
| gpu_n16 | chat | 256 | 7.34 +- 0.59 | 0.126 | 0.56x | False |
| gpu_n16 | summarise | 178 | 8.59 +- 0.01 | 0.159 | 0.60x | False |
| gpu_n16 | json | 59 | 29.20 +- 0.14 | 0.675 | 1.89x | True |
| cpu_n8 | code | 256 | 11.52 +- 0.15 | 0.513 | 0.77x | True |
| cpu_n8 | chat | 256 | 6.54 +- 0.17 | 0.234 | 0.50x | False |
| cpu_n8 | summarise | 178 | 6.82 +- 0.29 | 0.277 | 0.48x | False |
| cpu_n8 | json | 59 | 18.88 +- 0.77 | 0.911 | 1.22x | True |

Averages across the four prompts (equal prompt weighting):

| Config | Mean tok/s | Mean acceptance | Mean speed-up vs plain | All texts match plain |
| --- | ---: | ---: | ---: | --- |
| plain | 14.43 | — | 1.00x | ref |
| gpu_n4 | 18.07 | 0.600 | 1.23x | no |
| gpu_n8 | 16.01 | 0.489 | 1.08x | no |
| gpu_n16 | 15.25 | 0.326 | 1.03x | no |
| cpu_n8 | 10.94 | 0.484 | 0.74x | no |

### Prediction vs measured

| Config | Predicted speed-up | Measured mean speed-up | Main gap |
| --- | --- | ---: | --- |
| gpu_n4 | ~1.2-1.9x (chat ~1.2, summarise ~1.3, code ~1.8, JSON ~1.9) | 1.23x (0.86-1.74x) | right shape, but chat lost, summarise flat, code only 1.33x; JSON close (1.74x) |
| gpu_n8 | ~0.9-1.6x (chat ~0.9, summarise ~1.0, code ~1.5, JSON ~1.6) | 1.08x (0.64-2.02x) | chat/summarise/code all slower than predicted; JSON much better than predicted (2.02x) |
| gpu_n16 | ~0.6-1.1x (chat ~0.6, summarise ~0.65, code ~1.0, JSON ~1.1) | 1.03x (0.56-1.89x) | chat/summarise/code in line; JSON far better than predicted (1.89x) |
| cpu_n8 | ~0.5-0.8x everywhere | 0.74x (0.48-1.22x) | right for code/chat/summarise; wrong for JSON, where CPU draft still wins (1.22x) |

Per-prompt acceptance predictions vs measured (measured is the raw `draft_n_accepted/draft_n` at
each n-max):

- **code**: predicted a 0.70-0.80; measured 0.712 at n4, 0.526 at n8, 0.342 at n16.
- **chat**: predicted 0.50-0.60; measured 0.413 at n4, 0.242 at n8, 0.126 at n16 (clearly lower).
- **summarise**: predicted 0.55-0.65; measured 0.410 at n4, 0.277 at n8, 0.159 at n16 (lower).
- **json**: predicted 0.75-0.85; measured 0.865 at n4, 0.911 at n8, 0.675 at n16 (higher).

The raw acceptance falls sharply with n-max for the same prompt because all k drafts are paid for
every cycle and any draft after the first rejection counts as generated but not accepted. The
numbers are not a per-position independent-acceptance curve: JSON in particular has long runs
where the 0.5B matches the 7B for many tokens in a row (n8 acceptance 0.911 despite only ~59
tokens generated). So larger n helps JSON, where a cycle almost always fills, and hurts
chat/summarise, where a cycle usually rejects after 1-2 tokens but still pays for k drafts.

### Plain-words conclusion

- **gpu_n4** is the safest all-round setting: +33% on code, +74% on JSON, flat on summarise,
  -14% on chat. Mean +23%.
- **gpu_n8** is the best JSON setting (+102%, about 31 tok/s vs 15.5) but a net loss on the other
  three prompts (-36% chat, -19% summarise, -13% code), mean +8%.
- **gpu_n16** should not be used by default: it only wins on JSON (+89%, slightly less than n8)
  and is roughly flat on code (+6%, inside the noise), while it is much slower on chat (-44%) and
  summarise (-40%). It drafts 16 tokens (16 x 0.68 GB = ~10.9 GB of draft reads) per cycle, more
  than the 4.7 GB target verify, and most of those drafts are thrown away on low-acceptance text.
- **cpu_n8** is slower than plain on code (-23%), chat (-50%) and summarise (-52%), and only wins
  on JSON (+22%), where the draft acceptance is so high (0.911) that the CPU draft steps are
  cheap relative to a near-deterministic output. Overall it is 26% slower than plain. Running the
  draft on the CPU does not pay on this laptop: it competes for the same LPDDR5X bandwidth and its
  per-token cost is far above the GPU draft's.
- **Why JSON is the exception:** extraction/copying is almost deterministic, so the 7B accepts
  long runs from the 0.5B even though it is 14x smaller. For open chat and summarising, the 0.5B
  diverges early, so every drafted token after the first disagreement is wasted memory traffic and
  the verify batch plus draft cost makes decode slower than plain.
- **Same text check:** every config was deterministic across its 3 reps, but speculative output
  was **not** always identical to plain at temperature 0. It matched for all JSON rows and for
  code on gpu_n8/gpu_n16/cpu_n8, and differed on chat and summarise for every draft config, plus
  code on gpu_n4. Since temp is 0, seed is fixed, draft sampling is greedy by default and the
  output is stable across reps within a config, the likely cause is numerical: verifying k tokens
  in one target batch uses a different batched Vulkan kernel/accumulation order than batch-1 plain
  decode, which can flip an occasional near-tie argmax token (then the continuation diverges).
  The check is recorded honestly as `same_text_as_plain`; notable that gpu_n4 code differs while
  gpu_n8/n16 code match, consistent with batch-size numerics rather than a sampling bug.
- **Variance and thermal drift:** within-request tok/s varied a lot on the long 256-token prompts
  (plain code: 18.35, 13.21, 13.15; gpu_n4 code: 23.07, 21.01, 15.35). The first recorded rep
  after warm-up is often faster, then the laptop appears to throttle or settle; short JSON
  requests were stable. The overall plain mean here (14.43 tok/s) is below the earlier llama-bench
  15.56 tok/s, and differences of a few percent (e.g. gpu_n16 code +6%) are inside this noise.

### Limits

- One laptop, one session, one model pair (Qwen2.5 7B Q4_K_M + Qwen2.5 0.5B Q8_0), one
  llama.cpp b13523 Vulkan build. Other quantisations, draft models, backends or builds can shift
  acceptance and speed-up substantially.
- Only four fixed prompts (one per category), 3 reps each, max 256 tokens; JSON stopped at 59
  tokens and summarise at 178, so the categories are not equal-length and acceptance is sensitive
  to the exact prompt text. No quality/accuracy evaluation beyond the same-text check.
- Configs ran sequentially in a fixed order without interleaving, so thermal drift and
  power-management state over the ~20 minute run are confounded with config. Large standard
  deviations on 256-token prompts mean small differences should not be trusted.
- Acceptance is reported as `draft_n_accepted / draft_n`, which is diluted by n-max; it is not a
  clean per-token acceptance probability. Only greedy temperature 0 with seed 1 was tested;
  sampling behaviour differs.
- The server used default flash-attention (`auto`) and `-c 4096`; prompt prefill speed was
  recorded in the CSV as `prompt_per_second` but not analysed. Results include HTTP/server
  overhead and one discarded warm-up per config, not iterative generation in-process.

## Verification rerun (Claude, 2026-12-20, about 00:55)

`python benchmarks/local/run_specdec.py --only plain` then `--only gpu_n4`, nothing else running,
laptop on battery (36%, Balanced plan). Rows in `specdec/specdec-2026-12-20-ARC130V-rerun.csv`.

| Prompt | plain tok/s | gpu_n4 tok/s | acceptance | speed-up (rerun) | speed-up (first run) |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 19.93 | 30.78 | 0.712 | 1.54x | 1.33x |
| chat | 18.05 | 20.51 | 0.413 | 1.14x | 0.86x |
| summarise | 17.47 | 20.94 | 0.410 | 1.20x | 1.00x |
| json | 17.67 | 35.85 | 0.865 | 2.03x | 1.74x |
| average | 18.28 | 27.02 | 0.600 | **1.48x** | 1.23x |

Acceptance rates are identical to the first run (greedy, deterministic); only speed moved. The
first run's plain decode (14.43 tok/s average, +-3 tok/s on one prompt) was slowed by the same
outside cause seen in the first llama-bench run (`RESULT_QWEN7B.md`, verification rerun), and the
slowdown hit plain and draft configs at different moments, so first-run speed-ups are noisy.
On the quiet rerun, draft-on-GPU with 4 drafted tokens was faster on all four prompts, including
chat. gpu_n8/n16/cpu_n8 were not rerun; their first-run ordering (n4 > n8 > n16 > CPU) follows
the acceptance rates and is likely to hold, but their exact speed-ups are unverified.
