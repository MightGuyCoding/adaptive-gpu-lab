# Blind expectations: GEMV shard-penalty test (written before measuring)

Date: 2026-12-19. Written before any GPU run of the new `--shards` mode. Hardware: laptop Intel
Arc 130V (8 Xe cores, ~8 MB L2, shared LPDDR5X, copy ceiling ~93-103 GB/s read+write). Existing
full-shape measurements (KERNELS_LOCAL.md, measured WITHOUT L2 rotation): Q4_0 tuned best
~93-97 GB/s; Q4_K_M best ~78-86 GB/s. Shard mode rotates across K weight copies with
K * weight_bytes >= 64 MB (K >= 2) so small shards cannot be served from L2 across dispatches.

Shapes are rows x cols with cols unchanged; rows are ceil(full_rows / shard).

## Expected best split_k=1 GB/s

### Q4_0

| Base shape | Full (1) | 1/2 | 1/3 | 1/6 |
| --- | ---: | ---: | ---: | ---: |
| 4096x4096 | 94 | 84 | 75 | 58 |
| 11008x4096 | 92 | 89 | 83 | 72 |
| 4096x11008 | 93 | 90 | 84 | 73 |

### Q4_K_M

| Base shape | Full (1) | 1/2 | 1/3 | 1/6 |
| --- | ---: | ---: | ---: | ---: |
| 4096x4096 | 84 | 76 | 69 | 55 |
| 11008x4096 | 78 | 76 | 72 | 63 |
| 4096x11008 | 85 | 82 | 77 | 67 |

## Expected split-K recovery % at shard 1/6

Defined as (best overall GB/s / best split_k=1 GB/s - 1) * 100.

| Base shape | Q4_0 | Q4_K_M |
| --- | ---: | ---: |
| 4096x4096 | +25% | +22% |
| 11008x4096 | +8% | +8% |
| 4096x11008 | +12% | +10% |

## Reasoning

Full-shape expectations sit near the existing tuned results (Q4_0 ~92-94 GB/s, Q4_K_M ~78-85
GB/s), nudged slightly below the very best prior numbers because the shard grid is narrower (no
f16/subgroups/8-byte-load variants) and rotation removes any partial L2 reuse; the 4096x4096
full shape is ~9.4 MB, just above the ~8 MB L2, while the 11008-row shapes are 25.4 MB. As rows
shrink, the bytes per dispatch fall from ~9.4 MB (4096x4096) or ~25.4 MB (11008-row bases) to
~1.57 MB (683x4096) or ~4.23 MB (1835x4096, 683x11008), while the fixed costs of a dispatch
(workgroup ramp/tail, kernel launch, row reduction) stay roughly constant and the workgroup
count falls with rows (683 rows gives only 43-171 workgroups at 4-16 rows/workgroup on 8 Xe
cores). Modeling time as a fixed overhead of roughly 8-12 us plus bytes at ~90 GB/s (Q4_0) or
~80 GB/s (Q4_K_M) gives retentions near 90% at 1/2, ~80-92% at 1/3, and ~62-81% at 1/6, with
the 25 MB bases and larger 1/6 shards (4.23 MB) losing much less than the 9.4 MB base / 1.57 MB
1/6 shard; Q4_K_M should retain slightly more because its per-dispatch time is longer so fixed
overheads are relatively smaller. Rotation should prevent small shards from looking artificially
fast via L2 reuse; without it a 1.57 MB shard would fit entirely in the 8 MB L2 and could
overstate its bandwidth. Split-K at 1/6 adds workgroups along K (more parallelism on 8 cores) and
is expected to help most where the shard is tiny and workgroup-starved (4096x4096 1/6, ~+22-25%),
but the extra second reduction pass, split activation reads, and partial-output traffic cap the
gain; for the larger 11008-row 1/6 shards (4.23 MB, already enough workgroups) the recovery is
expected to be modest (~+8-12%).
