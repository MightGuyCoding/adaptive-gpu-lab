# Blind expectations: fused vs separate shard launches (written before measuring)

Date: 2026-12-19. Written before any GPU run of the new `--fused` mode. Hardware: laptop Intel
Arc 130V (8 Xe cores, ~8 MB L2, shared LPDDR5X). The mode compares, for each base shape and
shard count n in (2, 3, 6), the whole matrix in one launch (`full`, n = 1), n separate shard
launches in one command encoder timed as one span (`separate`), and one launch whose grid.y
selects the shard (`fused`). All three read the base matrix's bytes with the same L2 rotation
(K copies, K * weight_bytes >= 64 MB, K >= 2) and the same 12-variant small grid (fp32,
load_bytes 16, subgroups off, split_k 1, rows/workgroup {4,8,16} x workgroup {128,256} x
stage_x {False, True}). Separate expects n times the per-launch fixed cost.

Expected best GB/s come from the measured rotated `--shards` table in KERNELS_LOCAL.md (the
full-shape baselines were Q4_0 81.5 / 83.3 / 89.7 GB/s and Q4_K_M 75.9 / 70.5 / 75.7 GB/s for
4096x4096 / 11008x4096 / 4096x11008; the shard results give the separate expectations). Fused
is expected to match the full kernel within a few percent (slightly below full because the
grid has up to n-1 partially clipped workgroup columns per row block and the shard guard adds
one compare). Launch-cost recovered % is
(sep_ms - fused_ms) / (sep_ms - full_ms) * 100 using best medians, times proportional to
1/GB/s for the same total bytes.

## Q4_0 expected best GB/s and launch-cost recovery

| Base shape | n | Full GB/s | Separate GB/s | Fused GB/s | Fused vs separate % | Fused vs full % | Launch cost recovered % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096x4096 | 2 | 81.5 | 70 | 79 | +12.9 | -3.1 | 81 |
| 4096x4096 | 3 | 81.5 | 65 | 79 | +21.5 | -3.1 | 88 |
| 4096x4096 | 6 | 81.5 | 63 | 79 | +25.4 | -3.1 | 89 |
| 11008x4096 | 2 | 83.3 | 77 | 82 | +6.5 | -1.6 | 81 |
| 11008x4096 | 3 | 83.3 | 74 | 82 | +10.8 | -1.6 | 87 |
| 11008x4096 | 6 | 83.3 | 81 | 82 | +1.2 | -1.6 | 44 |
| 4096x11008 | 2 | 89.7 | 85 | 88 | +3.5 | -1.9 | 65 |
| 4096x11008 | 3 | 89.7 | 79 | 88 | +11.4 | -1.9 | 86 |
| 4096x11008 | 6 | 89.7 | 78 | 88 | +12.8 | -1.9 | 87 |

## Q4_K_M expected best GB/s and launch-cost recovery

| Base shape | n | Full GB/s | Separate GB/s | Fused GB/s | Fused vs separate % | Fused vs full % | Launch cost recovered % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096x4096 | 2 | 75.9 | 56 | 74 | +32.1 | -2.5 | 93 |
| 4096x4096 | 3 | 75.9 | 56 | 74 | +32.1 | -2.5 | 93 |
| 4096x4096 | 6 | 75.9 | 61 | 74 | +21.3 | -2.5 | 89 |
| 11008x4096 | 2 | 70.5 | 63 | 70 | +11.1 | -0.7 | 94 |
| 11008x4096 | 3 | 70.5 | 68 | 70 | +2.9 | -0.7 | 81 |
| 11008x4096 | 6 | 70.5 | 69 | 70 | +1.4 | -0.7 | 67 |
| 4096x11008 | 2 | 75.7 | 65 | 75 | +15.4 | -0.9 | 94 |
| 4096x11008 | 3 | 75.7 | 70 | 75 | +7.1 | -0.9 | 89 |
| 4096x11008 | 6 | 75.7 | 71 | 75 | +5.6 | -0.9 | 86 |

## Reasoning

The `--shards` test fitted a roughly fixed ~6-10 us per-launch cost (workgroup ramp/tail,
launch, row reduction) on top of the matrix's bandwidth time: for 4096x4096 Q4_0 the full
matrix is ~19 us at full speed, and 1/6 shards cost ~25 us each. In `separate`, n shard
dispatches are timed as one span, so the fixed cost is paid n times and the expected span
GB/s equals the measured per-shard GB/s from the rotated `--shards` tables (lowest where the
shards are small: ~63 GB/s for Q4_0 4096x4096 at n=6, ~61 GB/s for Q4_K_M 4096x4096 at n=6).
In `fused`, all n shard regions run in one dispatch selected by wid.y, so the fixed cost is
paid once and the workgroups of all shards fill the 8 Xe cores together, like the full
matrix dispatch; bandwidth should therefore return to near the full-shape baseline, with a
small expected penalty (1-3%) for the extra guard/partially clipped workgroup columns. Thus
the single launch is expected to recover roughly 80-95% of the per-launch cost on the small
shards (4096x4096, and 25.4 MB bases at n=2-3), and less (~45-70%) where the measured
separate penalty is already small or within run noise (11008x4096 at n=6, especially Q4_K_M
where the shard table was noisy and run 2 drifted 15-20% slower). Absolute numbers inherit
the rotated-shard baselines, which sit 10-20% below the earlier unrotated tuned sweeps.
