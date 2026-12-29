# RunPod low-memory trials, 28 December 2026

Open report.html for the interactive results. The measurement files omit session timestamps and summarize errors by category.

## Evidence

- results.csv contains 29 successful llama-bench measurements with raw records, 5 speeds observed in live logs, and 5 unsuccessful attempts. The interrupted 20-layer trial was queued again, but its repeat result is unknown.
- measurements/b holds RTX 2000 Ada results. measurements/pair holds the A4000 host results. The JSONL files include failed attempts. Ignore timings where ok is 0. All 36 failed CUDA variants used 512 threads per block in Q4_K_M. The helper qualifier fix allowed compilation. The remaining correctness issue needs another hardware run.
- The 72B result, the 32B trial with 4 GiB, extra 7B cases and the final Ada kernel and streaming reruns were unavailable after automatic termination. Their absence does not establish failure.
- Decode tests used llama.cpp b13523, flash attention and Qwen2.5 Instruct. Short offload tests used 24 tokens twice, compared with 64 tokens three times for most GPU-only cases. CPU threads and hardware differed. The rates measure generation, not prompt speed, correctness, model quality or sustained chat performance.
- A held GPU allocation constrained free VRAM. It cannot reproduce lower-end hardware bandwidth. The A4000 single-card 32B run used 44 GPU layers and CPU offload. Both dual-card runs requested all layers. The speed difference includes the benefit of avoiding offload.
- streaming.py tested transfers for synthetic independent matrix products, not a full LLM. Quantization comparisons used separate files, not a live precision controller.

## Reproduction

Use a fresh Linux x86-64 CUDA 12.8 development environment with Python, CUDA PyTorch, curl, tar and nvcc. All scripts run on an existing host. They do not create or terminate pods. Manage billing and shutdown separately. Allow at least 65 GB free for the normal suite. Use a fresh directory for the optional 72B trial with at least 55 GB free disk and 75 GB host RAM.

- One GPU: python stress.py then python extra.py
- Two GPUs: python stress.py dual then python paired.py dual
- Separately, run python stress.py kernel and python streaming.py without other GPU work.
- Optional: python large.py dual on the two-GPU machine.

These scripts consolidate the test settings after thread tuning. The first few measurements used llama.cpp defaults instead of the final six or twelve threads. The CSV records settings for each saved row. The scripts download models and binaries and check their hashes. Save results off-host after each test before terminating temporary storage.
