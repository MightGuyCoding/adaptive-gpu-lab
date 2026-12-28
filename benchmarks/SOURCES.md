# Public benchmark sources used for calibration

Fetched 2026-12-16 (local machine). Raw downloads are kept beside this file so a run does not depend on the network.
All rates are single-stream token generation (decode) in tokens/s.

## Local LLM Advisor measured llama.cpp benchmarks (CC BY 4.0)

> Data: Local LLM Advisor (localllmadvisor.com), licensed CC BY 4.0.

- Dataset: <https://huggingface.co/datasets/LocalLLMAdvisor/local-llm-advisor-benchmarks>
- Files: `local_llm_advisor_single.csv` (624 rows, 12 NVIDIA GPUs, llama-bench b11658, CUDA 12.8, flash attention on, `-ngl 99`, 3 repetitions) and `local_llm_advisor_multigpu.csv` (21 rows, dual RTX 3090 layer split).
- `depth` is the number of tokens already in context; `tg_n` generated tokens per measurement; `tg_tps` the reported generation rate.
- Calibration uses only dense models whose architecture is recorded in `models.json`. Mixture-of-experts rows (gpt-oss, Qwen3-Coder 30B-A3B, Qwen3.6 35B-A3B, Gemma 4 26B-A4B, GLM-4.5-Air) are excluded, as is the `rtx-pro-6000` hardware (not in `profiles.csv`) and the ambiguous `rtx-3060` id (2 rows). The `rtx-4090` rows (57 dense rows) were included from 2026-12-17 after a missing hardware-id mapping in `calibrate.py` had skipped them.

## Agile Software benchmark table (14 October 2026)

- Page: <https://store.agilesoftware.pl/en/blog/multi-gpu-llm-split> (vendor blog; the seller discloses it sells these cards).
- Table values transcribed into `agile_store_tg128.csv`: llama-bench build 6ad4ab0, GGUF Q4_K_M, `-ngl 99`, `--split-mode layer`, `-r 3`, driver 580.173.02, full 250 W limit, cards on PCIe Gen3.
- Models Qwen2.5-32B and Llama 3.3 70B match the planner's `32` and `70` definitions. No standard deviations published.

## llama.cpp "Performance of llama.cpp on Nvidia CUDA" #15013 scoreboard

- Discussion: <https://github.com/ggml-org/llama.cpp/discussions/15013> (viewed 2026-12-16; comments fetched 2026-12-17).
- Model Llama 2 7B Q4_0, `-ngl 99 -fa 0,1`, `tg128`. Only the flash-attention-on scoreboard rows that map to cards in `profiles.csv` were transcribed into `llamacpp_cuda_scoreboard.csv`. Since 2026-12-17 these 16 rows are training rows (they cover P100, RTX 2060 Super, 2080 Ti, 3080 and 4070 Ti Super and give P40 and V100-32 a second training row); they are no longer a held-out set.
- Added 2026-12-17: one clean comment row outside the first-post table, comment <https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-15371721> by @DoctorFranky (2025-12-29, Windows, RTX 3080 Ti, `llama-bench -m llama-2-7b.Q4_0.gguf -ngl 99 -fa 0,1`, build b7574 / 5b1248c9a): FA=1 pp512 5928.37 ± 69.81, tg128 169.94 ± 0.71 (the FA=0 row is not used). This gives RTX 3080 Ti its first training row (one-row sparse efficiency-only fit).
- GGUF size 3,825,807,040 bytes for `llama-2-7b.Q4_0.gguf` from <https://huggingface.co/TheBloke/Llama-2-7B-GGUF>. Llama 2 7B architecture (32 layers, hidden 4096, 32 KV heads) is public model metadata.

## Agile Software Tesla model benchmarks (August 2026)

- Pages: <https://store.agilesoftware.pl/en/blog/bielik-pllum-benchmarks-used-tesla> (13 Aug 2026) and <https://store.agilesoftware.pl/en/blog/p40-slow-prompt-fix> (21 Oct 2026). Vendor blog; the seller discloses it sells these cards; one unit per card, standard deviations published only for two V100 rows.
- `agile_tesla_models.csv` transcribes Bielik 11B v2.3, PLLuM 12B instruct and Llama 3.1 8B rows (llama-bench build 6ad4ab0, CUDA 12.0.140, driver 580.173.02, `-ngl 99 -p 512 -n 128 -r 3`, flash_attn auto, full 250 W limit). Training rows: P40 Bielik Q4_K_M, PLLuM Q4_K_M, Llama 3.1 8B; P100 Bielik Q4_K_M; V100-16 Bielik and PLLuM Q4_K_M; V100-32 Bielik Q4_K_M. Held out (`holdout_model`): P100 PLLuM Q4_K_M, P40 Bielik Q5_K_M, V100-32 Bielik Q5_K_M.
- `agile_prefill_lengths.csv` transcribes the P40 prompt-eval sweep on Bielik 11B Q4_K_M at 2048/4096/8192 tokens (595.6, 551.8, 502.7, 429.7 tok/s including the training length 512); the three longer lengths are a prefill holdout.
- Architecture facts: speakleash/Bielik-11B-v2.3-Instruct (50 layers, hidden 4096, 8 KV heads, 11.17B params; GGUF Q4_K_M 6,724,050,496 bytes and Q5_K_M 7,907,040,832 bytes from speakleash/Bielik-11B-v2.3-Instruct-GGUF) and CYFRAGOVPL/PLLuM-12B-instruct-2512 (40 layers, hidden 5120, 8 KV heads, 12.25B params; Q4_K_M GGUF 7,477,205,440 bytes from the corresponding GGUF repository). Llama 3.1 8B Q4_K_M = 4,920,739,232 bytes from bartowski/Meta-Llama-3.1-8B-Instruct-GGUF; config from unsloth/Meta-Llama-3.1-8B-Instruct.

## SpecPicks "will-it-run" matrix (CC BY 4.0)

- Download: <https://specpicks.com/will-it-run.csv> (fetched 2026-12-17; page states CC BY 4.0). The full matrix is kept at <https://specpicks.com/will-it-run.csv>; only 7 rows are transcribed into `specpicks_matrix_rows.csv`: RTX 4080 (Llama 3.1 8B, Qwen3 8B, Qwen3 14B), RTX 3060 Ti (Mistral 7B, Qwen2.5 7B, Llama 3.1 8B) and Arc B580 (Mistral 7B).
- The matrix is editorial synthesis of cited public runs (medians); Ollama/community sources, context and runtime settings are not stated per row. The `notes` column records the upstream URLs. Qwen3 8B (Qwen/Qwen3-8B, 36 layers, hidden 4096, 8 KV heads, 8.19B params) and Qwen3 14B (Qwen/Qwen3-14B, 40 layers, hidden 5120, 8 KV heads, 14.77B params), Mistral 7B (mistralai/Mistral-7B-Instruct-v0.3, 32 layers, 7.25B params) were added to `models.json`. The same CSV also lists RX 7900 XTX / RX 9070 XT community rows; those were not transcribed because their methods are not comparable with the backend-specific llama.cpp scoreboard rows.

## llama.cpp issue #28863 single-card controls (RX 7900 XTX)

- Issue: <https://github.com/ggml-org/llama.cpp/issues/28863> (fetched 2026-12-17; author LithiumDevourer, 13 Sep 2026).
- `llamacpp_issue_solo_rows.csv` uses the single-card controls from the issue's llama-bench logs: RX 7900 XTX card 0, ROCm 10.0, build f9f09f02c (10794), flags `-p 2048 -n 512 -d 0 -b 4096 -ub 512 -fa 1 --load-mode none -r 5`, `-sm none`. Rows: Qwen3.8 27B UD-Q4_K_XL 16.34 GiB = 17.545 GB, pp2048 1074.51, tg512 36.05 ± 0.04; Qwen2.5 7B Q8_0 7.54 GiB = 8.096 GB, pp2048 4534.64, tg512 95.90 ± 0.09. Card 1 controls (35.54, 95.20) are noted but not added as separate rows.
- The issue's multi-card tensor-split and layer-split rows are not a single-stream llama.cpp layer-split benchmark on identical cards of the kind the planner models; they are not used.
- Added 2026-12-17: one GTX 1660 SUPER row from llama.cpp issue #34640 (<https://github.com/ggml-org/llama.cpp/issues/34640>, Vulkan Windows regression report by user6811992, 14 Dec 2026), table row for build b11495 (Oct 8, before the b12966/b13171 decode regression): `llama-bench -m Llama-3.1-8B-Instruct-Q4_K_S.gguf -ngl 99 -p 512 -n 128 -r 2 -fa off` on Windows 11 Vulkan, pp512 486.6, tg128 40.0 (the table's earlier b10000 control pp 487.6 / tg 40.3 was not added separately; regression rows b12966 404.5 / 35.3 and b13171 265.7 / 6.6 were excluded). GGUF size 4,692,673,952 bytes from <https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF> = 4.693 GB. GTX 1660 SUPER is labelled CUDA in `profiles.csv` but this is the only clean row and was measured under Vulkan with FA off, so it trains as a one-row sparse efficiency-only fit with that caveat.

## gavinbrow P100 llama.cpp benchmark study (CC BY 4.0 data, MIT scripts/report)

- Repository: <https://github.com/gavinbrow/p100-llm-benchmarks> and report <https://gavinbrow.github.io/p100-llm-benchmarks/> (fetched 2026-12-17). 545 measurements of 29 models from an empty context to one million tokens on 2x Tesla P100-PCIE-16GB (32,574 MiB usable, PCIe 3.0, card 1 at x4), llama.cpp b10970 official CUDA 12.4 build, driver 582.78, Windows 11.
- `p100_llm_benchmarks_rows.csv` was generated from `results/master.csv`: rows with dense architecture, depth 0, f16 KV, method `bench`, flash attention on/auto, one card (`gpus=1`) train (6 rows: Llama 3.1 8B Q8_0, Mistral Small 3.2 24B UD-Q4_K_XL, Qwen3.5 9B Q4_K_M and Q8_0, Qwen3.6 27B Q4_0, Gemma 4 12B QAT UD-Q4_K_XL), and two-card layer split (`gpus=2 split=layer`) rows are `holdout_p100_dual` (7 rows: Qwen3.5 9B Q4_K_M, Qwen3.8 27B Q4_0 and Q4_K_M, Qwen3.6 27B Q4_0, Gemma 4 12B QAT, Llama 3.1 8B Q8_0, Mistral Small 24B). When several rows existed for one model/quant/setting the median tg and pp512 were taken. MoE models and BF16/GPTQ rows are not used.
- The study notes one P100 alone throttles under sustained load and two cards share the heat; the held-out two-card rows are therefore not purely a layer-split check.
- `p100_prefill_lengths.csv`: six one-card depth-0 rows at 2048 prompt tokens (Meta-Llama-3.1-8B-Instruct Q8_0 515.3, Mistral-Small-3.2-24B UD-Q4_K_XL 130.0, Qwen3.5-9B Q4_K_M 479.4 and Q8_0 499.3, Qwen3.6-27B Q4_0 107.6, gemma-4-12B-it-qat UD-Q4_K_XL 320.1 tok/s), held out from the pp512 TFLOPS fit and the length-decay fit as a second-architecture long-prompt prefill check.
- `p100_prefill_fit.csv`: three Qwen3.8-27B one-card depth-0 rows at 512 and 2048 prompt tokens from `results/master.csv`, flash attention on/auto only (Q4_0: median pp512 141.201 and pp2048 113.759 of five rows; UD-IQ4_XS: 134.921 / 108.137; UD-Q3_K_XL: pp512 median 136.169 of two rows and pp2048 104.903). The Q4_0 flash-attention-off row (pp2048 104.864) and the cold-start outlier (pp2048 140.097) are excluded. These rows are not used for the pp512 TFLOPS fit or the decode rows; they fit the global prompt-length decay alpha (0.134), which is then checked on the six `p100_prefill_lengths.csv` models and the P40 sweep above.

## Heterogeneous pair row: llama.cpp issue #27137 (RTX 3060 + Arc A770)

- Issue: <https://github.com/ggml-org/llama.cpp/issues/27137> (by garrettkajmowicz, 2026-08-15). `hetero_pair_rows.csv` uses the tag 9006 llama-bench row (`build c5a3bc39b (9006)`, Linux Ubuntu 24.04, Vulkan, RTX 3060 12 GB + Intel Arc A770 16 GB, Qwen3.6-27B Q4_K_M GGUF 16.32 GiB = 17.523 GB, `-ngl 99`, llama-bench defaults, exact tag 9006 layer counts unknown, later tag 10433 reported 6577 MiB Vulkan0/3060 + 9452 MiB Vulkan1/A770): pp512 97.37, tg128 7.88 tok/s. Build 10433 (`9b05354ec`) FA-auto regression rows (tg 2.93, pp 98.26) and the flash-attention experiments are excluded.
- Held out as `holdout_hetero` because the cards are different vendors/backends (Vulkan on NVIDIA + Intel, labels CUDA and SYCL in `profiles.csv`) and the measurement used llama.cpp's default split with capacity-proportional replay as a proxy. The speed-first adaptive proposal is shown separately. It is a real cross-vendor check, not the adaptive-split claim itself.

## V100 32GB llama-bench rows (legacy-gpu-llm-notes buyers guide)

- Source: <https://github.com/christopherrobertbrooks-tech/legacy-gpu-llm-notes/blob/main/docs/v100-buyers-guide.md> (fetched 2026-12-17; measured September 2026). PrismML fork `3ae4f51`, CUDA 12.9, `llama-bench -ngl 99 -fa on -p 512 -n 128 -d 0 -r 3`, one card visible. Rows in `v100_32_llama_bench_rows.csv`: Qwen3.5 4B Q8_0 (107 tok/s, pp512 4445, 4.465 GB), Qwen2.5-Coder 7B Q4_K_M (123, 3156, 4.7 GB; mapped to the planner Qwen2.5 7B architecture), Gemma 4 12B QAT Q4 (70, 1825, 7.0 GB), Qwen3.8 27B Q8_0 (24, 617, 29.03 GB). Raw CSVs are in the repository's `buyers-bench/`.

## llama.cpp SYCL scoreboard #23313

- Discussion: <https://github.com/ggml-org/llama.cpp/discussions/23313> (fetched 2026-12-17). First-post table of llama-bench results on Intel GPUs with the SYCL backend.
- `sycl_llamacpp_scoreboard.csv`: Arc A770 `A770x1` rows from one host/commit (@2a66703, Core Ultra 5 245KF, Debian 13, fp16 build, FA on): Qwen3 1.7B Q8_0 70.10, Qwen3 14B Q4_K_M 18.01, Qwen2.5-Coder 14B Q4_K_M 16.19, R1-Distill-Qwen 14B Q4_K_M 16.48; B570x1 fp16 FA on Llama 2 7B Q4_0 76.72 (@yqYo1, commit 5aba536); B580 fp16 FA on Llama 2 7B Q4_0 80.02 (@egeoz, commit 15759e0) and 88.13 (B580 LEx1, same reporter, pp512 893.17). The other A770 reporters' Llama 2 7B Q4_0 rows (64.49–73.66) are not used to avoid mixing hosts/commits with the 1.7B–14B rows. These SYCL rows train because profiles.csv marks Arc as SYCL; the Vulkan rows for A770/B570/B580 are `holdout_backend`.
- Model facts: Qwen/Qwen3-1.7B (28 layers, hidden 2048, 8 KV heads, 2.03B), Qwen3-4B (36 layers, hidden 2560, 8 KV heads, 4.02B), unsloth/Llama-3.2-3B-Instruct (28 layers, hidden 3072, 8 KV heads, 3.21B). GGUF sizes: Qwen3-1.7B-Q8_0 1,834,426,944 bytes; Llama-3.2-3B-Instruct-Q4_K_M 2,019,377,696 bytes; Qwen3-14B Q4_K_M weights_gb 9.0 from the SpecPicks matrix; Qwen2.5-Coder-14B and DeepSeek-R1-Distill-Qwen-14B use the planner Qwen2.5 14B architecture with weights_gb 8.99.
- Excluded: the earlier diunox/arc-inference-bench llama.cpp SYCL server table (fetched 2026-12-17). Its client-side end-to-end tok/s (Mistral 7B 25.6, Qwen3 8B 21.0, Qwen3 4B 25.6, Llama 3.2 3B 33.0, Qwen3 1.7B 33.2) includes prompt processing and is much lower than llama-bench decode on the same class of hardware; `sycl_arc_a770_rows.csv` was deleted and the cycle's A770 fit reverted to the SYCL scoreboard rows above.

## Community llama-bench rows (RX 7900 XT and RX 9070 XT)

- `llamacpp_extra_rows.csv`. RX 7900 XT Qwen3 14B Q4_K_M: <https://github.com/rocktboy1982/llama-cpp-7900xt-optimization/blob/main/docs/benchmarks.md> section 4.3 (RX 7900 XT 20 GB, ROCm 10.0, llama.cpp upstream 2ca15f540; pp512/tg128 1706/65.2 ROCm, 1627/66.1 Vulkan). ROCm trains (profile backend HIP), Vulkan is `holdout_backend`.
- RX 9070 XT (gfx1201) Llama 3.2 3B Q4_K_M: llama.cpp ROCm discussion #15021 comment by cipputi, 2026-07-15 (XFX RX 9070 XT Mercury OC 16GB, Fedora 44, ROCm 7.1.1, llama.cpp 505b1ed b10034, `-ngl 99 -fa 1`). ROCm/HIP 3 runs tg128 178.56/178.48/178.93 (median 178.56), pp512 7361.14/7373.63/7402.62 (median 7373.63) -> trains; Vulkan/RADV 26.1.4 3 runs tg128 220.39/219.80/219.84 (median 219.84), pp512 7533.54/5614.69/5589.02 (median 5614.69) -> `holdout_backend`.

## llama.cpp Vulkan #10879 and ROCm (HIP) #15021 scoreboards

- Discussions: <https://github.com/ggml-org/llama.cpp/discussions/10879> (Vulkan) and <https://github.com/ggml-org/llama.cpp/discussions/15021> (ROCm), pages fetched 2026-12-17. Same model as the CUDA scoreboard: Llama 2 7B Q4_0, `tg128`.
- The flash-attention-on tables were parsed into `llamacpp_vulkan_rocm_scoreboard.csv`; two cards (RX 6600 XT, RTX 3070) only have a flash-attention-off row on the scoreboard and keep `fa=0` with a note. Commit hashes and compiler comments are transcribed; no standard deviations are kept.
- Radeon and Instinct cards measured on both backends: the row matching the backend declared in `profiles.csv` is used for training, the other backend's row is `holdout_backend` (never fitted). Profile/backend mapping: RX 6600..6900 XT and RX 7600 -> Vulkan; RX 7800 XT, RX 7900 XT/XTX, RX 9070/XT -> ROCm; MI210 and MI50-32 -> ROCm; Intel Arc A770/B570/B580 Vulkan rows are `holdout_backend` because the SYCL scoreboard rows train instead; NVIDIA RTX 3060 Ti / 3070 were measured under Vulkan although their profile label is CUDA.
- The A750 Vulkan row (43.96) and RTX 3070 Vulkan row (78.71) are `holdout_backend` against the Token Atlas rows below (A750 trains on two SYCL rows; 3070 trains on one CUDA row). The RX 7700 XT has no row on either scoreboard and stays uncalibrated.

## Token Atlas community records (Arc A750 SYCL, RTX 3070 CUDA)

- `rigbench_tokatlas_rows.csv`: two Arc A750 SYCL rows and one RTX 3070 CUDA row for Llama 2 7B Q4_0, both `tg128` / `pp512` llama-bench columns, transcribed via the Token Atlas public records (`records.json`, fetched 2026-12-17 from <https://tokatlas.github.io/>); each record's `source_url` is the original llama.cpp discussion comment on #10879.
- Arc A750 SYCL: <https://github.com/ggml-org/llama.cpp/discussions/10879#discussioncomment-11778792> (dated 2025-01-08, threads=99, pp512 1616.11 / tg128 36.64) and <https://github.com/ggml-org/llama.cpp/discussions/10879#discussioncomment-14904580> (dated 2025-11-07, threads=100, config b00279, pp512 1631.21 / tg128 36.20). Flash-attention flag is not stated in the records; both train (profile backend SYCL).
- RTX 3070 CUDA: <https://github.com/ggml-org/llama.cpp/discussions/10879#discussioncomment-13306463> (dated 2025-05-29, threads=100, config b05529, pp512 2993.73 / tg128 84.62). Trains (profile backend CUDA, one row so efficiency-only fit).
- Token Atlas republishes community records and was used only as an index to the original discussion comments; its standard deviations and quotes are not kept.

## RigBench local LLM speeds dataset (CC BY 4.0)

- <https://huggingface.co/datasets/rigbench-lab/rigbench-local-llm-speeds> (snapshot 2026-10-22, `data/train.csv`, fetched 2026-12-17). One RTX 4080 CUDA Llama 2 7B Q4_0 row is transcribed into `rigbench_tokatlas_rows.csv`: `tg128` 143.47, `pp512` 9205.93, flash-attention on, contributor @Ristovski, llama.cpp commit 20638e4, from the llama.cpp CUDA scoreboard discussion #15013 (<https://github.com/ggml-org/llama.cpp/discussions/15013>). The same reporter's FA-off row (tg128 142.49) was not added. This gives RTX 4080 four training rows (3 SpecPicks medians + 1 CUDA llama-bench row).
- RigBench states LocalScore rows are left out pending permission and does not run benchmarks itself; rows link to the original source. Only the clean llama-bench row with stated commit and FA flag was used.

## Model architectures

`models.json` holds the dense architectures; `configs/` holds the `config.json` downloaded from Hugging Face on 2026-12-16 for the eight models used by Local LLM Advisor (the 2026-12-17 additions Bielik 11B, PLLuM 12B, Llama 3.1 8B, Mistral 7B, Qwen3 8B and Qwen3 14B were read from their Hugging Face config endpoints; see the section above for repos and parameter counts). Original eight:

- <https://huggingface.co/google/gemma-4-12B-it>
- <https://huggingface.co/google/gemma-4-31B-it>
- <https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506>
- <https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct>
- <https://huggingface.co/Qwen/Qwen3.5-4B>
- <https://huggingface.co/Qwen/Qwen3.5-9B>
- <https://huggingface.co/Qwen/Qwen3.6-27B>
- <https://huggingface.co/Qwen/Qwen3.8-27B>

Planner GGUF sizes: Qwen2.5-32B Q4_K_M = 19,851,336,576 bytes and Llama 3.3 70B Q4_K_M = 42,520,398,816 bytes (bartowski GGUF repositories on Hugging Face, checked 2026-12-16), matching `gb[0]` in `planner.js`.

`fetch_configs.py` in the project root re-downloads the eight configs above into `configs/`. The Vulkan/ROCm scoreboard rows use the same Llama 2 7B Q4_0 definition (key `cal:llama2-7b:Q4_0`) and GGUF size as the CUDA scoreboard rows, so no additional model architecture is needed.

## Other files

- `leaderboard.csv` is the public aggregate from <https://localllmadvisor.com/data/leaderboard.csv>; it is kept for reference and is not used to fit or test the simulator.
- `rigbench_tokatlas_rows.csv` holds the four rows described in the Token Atlas and RigBench sections above (Arc A750 SYCL x2 and RTX 3070 CUDA from Token Atlas, RTX 4080 CUDA from RigBench).

## Exploratory mixed GPU data, reviewed 2026-12-18

These six community-reported tg128 rows in mixed_exploratory.csv are outside the primary 458 records. They never train catalog parameters. The SD column records the published plus/minus figure. Each rig uses one reference row to learn a throughput ratio. Roles are fixed in the CSV. Same-host checks are correlated.

- [jacek2023, RTX 3090 + two 3060s](https://www.reddit.com/r/LocalLLaMA/comments/1kdd2zj/). Use the older qwen2 32B Q8_0 tables in the author's reply. The title concerns Qwen3. The 32.76B log is consistent with [Qwen2.5 32B](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/raw/main/config.json), used as a proxy. Assume 12 GB 3060s, layer mode and default context depth. The layer-mode default trains the ratio. Test on the requested 24/5/5 split. Row parallelism is excluded.
- [tabletuser_blogspot, NVIDIA + AMD Vulkan](https://www.reddit.com/r/LocalLLaMA/comments/1wgpnah/). Build b29c606e2. Power-limited [GTX 1080 Ti](https://www.nvidia.com/content/nvidiaGDC/zz/en_ZZ/geforce/products/10series/geforce-gtx-1080-ti.html). The post names MI50 and Radeon VII, so use a generic 16 GiB Vega proxy and default bandwidth efficiency. Exclude MoE and unidentified model architectures. Treat four dense rows as sensitivity checks only. Fit on Qwen3.6 27B Q4_K_M and test on Qwen3.8 27B Q5/Q6 and Llama 2 7B Q4_0. No direct evidence for the real per-device layer counts, clocks or host contention.
