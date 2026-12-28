# Excluded numbers from the 2 x RTX 2080 Ti blog

Source: https://ai-muninn.com/en/blog/qwen38-dual-2080ti-tensor-parallel (2026-08-22). These numbers were **not scored**:

- **1-card 37.1016 tok/s** - MTP n=4 draft on, not a plain decode control; unusable for comparison with no-MTP decode.
- **2-card `-sm` row 38.4308 tok/s** - different split mode/build, MTP unclear; not the `-sm tensor` no-MTP target.
- **Every MTP number** - speculative decoding changes decode rate; not comparable to the no-draft model.
- **2 x RTX 3090 dev.to relay** - all numbers have MTP draft on and there is no single-card control; unusable.

Only the 2 x RTX 2080 Ti 22 GB, `-sm tensor`, flash attention on, f16 KV, no MTP, NCCL off (`GGML_CUDA_ALLREDUCE=internal`) row (37.5449 tok/s) is scored, in `measured_community.csv`.
