#!/usr/bin/env bash
# Session A: single-card held-out validation on a rented GPU host (one card visible).
#
# Usage on the host:
#   PROFILE=V100-32 bash rental/session_a.sh
# Environment overrides:
#   DATE=YYYY-MM-DD, OUT_DIR=..., MODELS_DIR=..., LLAMA_DIR=..., LLAMA_COMMIT=..., REPEATS=3
#
# Output: $OUT_DIR/llama-bench.csv, rental-<date>-<profile>-sessionA.csv and .json, host facts,
# topology and directional copy bandwidth. Copy the rental-*.csv + rental-*.json pair into
# benchmarks/rental/ in the local repository, then run `python calibrate.py`.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$DIR/common.sh"

: "${PROFILE:?set PROFILE to the profiles.csv id of the card, e.g. V100-32, P100, V100, 3090}"
[[ "$PROFILE" =~ ^[A-Za-z0-9_-]+$ ]] || die "PROFILE must be a single profiles.csv id (no spaces or '+')"
: "${DATE:=$(date -u +%Y-%m-%d)}"
[[ "$DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || die "DATE must be YYYY-MM-DD"
: "${OUT_DIR:=$DIR/results/${DATE}-sessionA-${PROFILE}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$OUT_DIR"

log "session A: single card, profile $PROFILE, output $OUT_DIR"
log_host_facts "$OUT_DIR"
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | head -n1 | tr -d '[:space:]')"
log "visible card memory: ${VRAM_MIB} MiB"
build_llama
run_copy_bench "$OUT_DIR" "$DIR"

MODEL_FILES=()
add_model() {
  ensure_model "$1" "$2"
  MODEL_FILES+=("$MODELS_DIR/$2")
}
# Always: Qwen2.5 7B Q4_K_M (4.7 GB), Llama 3.1 8B Q4_K_M (4.9 GB), Llama 2 7B Q4_0 (3.8 GB).
add_model bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf
add_model bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
add_model TheBloke/Llama-2-7B-Chat-GGUF llama-2-7b-chat.Q4_0.gguf
# 14B Q4_K_M (9.0 GB + KV) fits from 12 GiB up (12 GiB = 12288 MiB, use 11776 as a safe cutoff).
if awk -v m="$VRAM_MIB" 'BEGIN{exit !(m >= 11776)}'; then
  add_model bartowski/Qwen2.5-14B-Instruct-GGUF Qwen2.5-14B-Instruct-Q4_K_M.gguf
else
  log "skipping Qwen2.5 14B Q4_K_M: ${VRAM_MIB} MiB is below 11776 MiB"
fi
# 32B Q4_K_M (19.85 GB + KV at 8192 + 1 GB reserve) fits from 24 GiB up (23552 MiB cutoff).
if awk -v m="$VRAM_MIB" 'BEGIN{exit !(m >= 23552)}'; then
  add_model bartowski/Qwen2.5-32B-Instruct-GGUF Qwen2.5-32B-Instruct-Q4_K_M.gguf
else
  log "skipping Qwen2.5 32B Q4_K_M: ${VRAM_MIB} MiB is below 23552 MiB"
fi
model_args "${MODEL_FILES[@]}"

COMMON=(-ngl 99 -fa 1 -r "$REPEATS" --delay 1)
run_bench "$OUT_DIR/prefill.csv" "$OUT_DIR/prefill.err" "${MODEL_ARGS[@]}" "${COMMON[@]}" -p 512,2048,4096 -n 0 -d 0
run_bench "$OUT_DIR/decode.csv" "$OUT_DIR/decode.err" "${MODEL_ARGS[@]}" "${COMMON[@]}" -p 0 -n 128 -d 0,4096,8192
combine_csv "$OUT_DIR/llama-bench.csv" "$OUT_DIR/prefill.csv" "$OUT_DIR/decode.csv"
nvidia-smi --query-gpu=clocks.sm,clocks.memory,temperature.gpu,power.draw,memory.used --format=csv > "$OUT_DIR/gpu-state-after.csv" || true

BASENAME="rental-${DATE}-${PROFILE}-sessionA"
cp "$OUT_DIR/llama-bench.csv" "$OUT_DIR/$BASENAME.csv"
cat > "$OUT_DIR/$BASENAME.json" <<EOF
{
  "date": "$DATE",
  "session": "A",
  "cards": ["$PROFILE"],
  "variant": "single",
  "file": "$BASENAME.csv",
  "notes": "first-party single-card llama-bench run; host facts, topology and copy test are in the session output directory"
}
EOF

log "session A finished"
printf 'RENTAL_ARTIFACT_DIR=%s\nRENTAL_CSV=%s\nRENTAL_MANIFEST=%s\n' \
  "$OUT_DIR" "$OUT_DIR/$BASENAME.csv" "$OUT_DIR/$BASENAME.json"
log "copy the CSV + JSON pair into benchmarks/rental/ in the repository, then run python calibrate.py; stop the instance now"
