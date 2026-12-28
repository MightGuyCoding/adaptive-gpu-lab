#!/usr/bin/env bash
# Session B: heterogeneous two-card pair, llama.cpp default layer split vs planner.js adaptive -ts split.
#
# Usage on the host (two GPUs visible):
#   CARD0=V100 CARD1=3060 bash rental/session_b.sh
# Optional: SPLIT_ENV=split.env (generate locally with
#   node rental/planner_split.js --env --context 4096 V100 3060 > split.env
#   when node is not installed on the rented host), CONTEXT=4096, ENABLE_TENSOR=1,
#   DATE, OUT_DIR, MODELS_DIR, LLAMA_DIR, LLAMA_COMMIT, REPEATS.
#
# Output: default and adaptive rental-<date>-<card0>+<card1>-{default,adaptive}.{csv,json}, plus
# host facts, topology and copy bandwidth. Copy the rental-*.csv + rental-*.json pairs into
# benchmarks/rental/ in the local repository, then run `python calibrate.py`.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$DIR/common.sh"

: "${CARD0:?set CARD0 to the profiles.csv id of the first card, e.g. V100}"
: "${CARD1:?set CARD1 to the profiles.csv id of the second card, e.g. 3060}"
[[ "$CARD0" =~ ^[A-Za-z0-9_-]+$ && "$CARD1" =~ ^[A-Za-z0-9_-]+$ ]] || die "CARD0/CARD1 must be single profile ids"
[ "$CARD0" != "$CARD1" ] || die "CARD0 and CARD1 are the same profile: identical cards do not test adaptive vs default (use session A)"
: "${DATE:=$(date -u +%Y-%m-%d)}"
[[ "$DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || die "DATE must be YYYY-MM-DD"
: "${CONTEXT:=4096}"
: "${OUT_DIR:=$DIR/results/${DATE}-sessionB-${CARD0}+${CARD1}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
mkdir -p "$OUT_DIR"

log "session B: pair $CARD0 + $CARD1, output $OUT_DIR"
log_host_facts "$OUT_DIR"
GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d '[:space:]')"
[ "$GPU_COUNT" -ge 2 ] || die "session B needs two visible GPUs (found $GPU_COUNT)"
TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{s+=$1} END{printf "%d", s}')"
log "total visible memory: ${TOTAL_MIB} MiB"
awk -v m="$TOTAL_MIB" 'BEGIN{exit !(m >= 23552)}' || die "pair needs at least 23 GiB total memory for Qwen2.5 32B Q4_K_M"

build_llama
run_copy_bench "$OUT_DIR" "$DIR"

# -ts weights: computed locally or on the host with node from the calibrated planner.
if [ -n "${SPLIT_ENV:-}" ] && [ -f "$SPLIT_ENV" ]; then
  log "reading -ts weights from $SPLIT_ENV"
  . "$SPLIT_ENV"
elif have node; then
  log "computing -ts weights with rental/planner_split.js (context $CONTEXT)"
  node "$DIR/planner_split.js" --env --context "$CONTEXT" "$CARD0" "$CARD1" > "$OUT_DIR/split.env" \
    || die "planner_split.js failed; check the card ids against profiles.csv"
  . "$OUT_DIR/split.env"
else
  die "no split weights: on a machine with node run 'node rental/planner_split.js --env --context $CONTEXT $CARD0 $CARD1 > split.env', copy split.env here and set SPLIT_ENV=split.env"
fi
: "${TS_14:?split env lacks TS_14 (Qwen2.5 14B)}"
: "${TS_32:?split env lacks TS_32 (Qwen2.5 32B)}"
[[ "$TS_14" =~ ^[0-9]+,[0-9]+$ && "$TS_32" =~ ^[0-9]+,[0-9]+$ ]] || die "-ts weights must look like N0,N1"
log "-ts adaptive weights: 14B=$TS_14, 32B=$TS_32"

ensure_model bartowski/Qwen2.5-14B-Instruct-GGUF Qwen2.5-14B-Instruct-Q4_K_M.gguf
ensure_model bartowski/Qwen2.5-32B-Instruct-GGUF Qwen2.5-32B-Instruct-Q4_K_M.gguf
FILE14="$MODELS_DIR/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
FILE32="$MODELS_DIR/Qwen2.5-32B-Instruct-Q4_K_M.gguf"
model_args "$FILE14" "$FILE32"

COMMON=(-ngl 99 -fa 1 -sm layer -r "$REPEATS" --delay 1)

# 1) Baseline: llama.cpp default layer split (no -ts).
log "baseline: default layer split, no -ts"
run_bench "$OUT_DIR/default-prefill.csv" "$OUT_DIR/default-prefill.err" "${MODEL_ARGS[@]}" "${COMMON[@]}" \
  -p 512,2048 -n 0 -d 0
run_bench "$OUT_DIR/default-decode.csv" "$OUT_DIR/default-decode.err" "${MODEL_ARGS[@]}" "${COMMON[@]}" \
  -p 0 -n 128 -d 0,4096
BASE="rental-${DATE}-${CARD0}+${CARD1}-default"
combine_csv "$OUT_DIR/$BASE.csv" "$OUT_DIR/default-prefill.csv" "$OUT_DIR/default-decode.csv"
cat > "$OUT_DIR/$BASE.json" <<EOF
{
  "date": "$DATE",
  "session": "B",
  "cards": ["$CARD0", "$CARD1"],
  "variant": "default-split",
  "file": "$BASE.csv",
  "notes": "llama.cpp -sm layer default split (no -ts); adaptive -ts weights: 14B=$TS_14 32B=$TS_32 at context $CONTEXT"
}
EOF

# 2) Adaptive: planner.js speed-first layer split; -ts applies per model, so run each separately.
log "adaptive: speed-first -ts layer split"
declare -A TS_FOR=([14]="$TS_14" [32]="$TS_32")
declare -A FILE_FOR=([14]="$FILE14" [32]="$FILE32")
ADAPT_PARTS=()
for key in 14 32; do
  run_bench "$OUT_DIR/adaptive-prefill-$key.csv" "$OUT_DIR/adaptive-prefill-$key.err" \
    -m "${FILE_FOR[$key]}" "${COMMON[@]}" -ts "${TS_FOR[$key]}" -p 512,2048 -n 0 -d 0
  run_bench "$OUT_DIR/adaptive-decode-$key.csv" "$OUT_DIR/adaptive-decode-$key.err" \
    -m "${FILE_FOR[$key]}" "${COMMON[@]}" -ts "${TS_FOR[$key]}" -p 0 -n 128 -d 0,4096
  ADAPT_PARTS+=("$OUT_DIR/adaptive-prefill-$key.csv" "$OUT_DIR/adaptive-decode-$key.csv")
done
ADAPT="rental-${DATE}-${CARD0}+${CARD1}-adaptive"
combine_csv "$OUT_DIR/$ADAPT.csv" "${ADAPT_PARTS[@]}"
cat > "$OUT_DIR/$ADAPT.json" <<EOF
{
  "date": "$DATE",
  "session": "B",
  "cards": ["$CARD0", "$CARD1"],
  "variant": "adaptive-split",
  "file": "$ADAPT.csv",
  "notes": "planner.js adaptive speed-first -ts weights: 14B=$TS_14 32B=$TS_32 at context $CONTEXT (pair $CARD0+$CARD1)"
}
EOF

# 3) Optional tensor-split probe: raw log only, NOT importable (the simulator models layer split).
if [ "${ENABLE_TENSOR:-0}" = "1" ]; then
  log "optional tensor-split probe on 14B (raw log only, not imported)"
  run_bench "$OUT_DIR/tensor-14b.csv" "$OUT_DIR/tensor-14b.err" -m "$FILE14" -ngl 99 -fa 1 -sm tensor \
    -r 2 --delay 1 -p 512 -n 128 -d 0 || log "tensor split unsupported or failed (skipped)"
fi

nvidia-smi --query-gpu=clocks.sm,clocks.memory,temperature.gpu,power.draw,memory.used --format=csv > "$OUT_DIR/gpu-state-after.csv" || true
log "session B finished"
printf 'RENTAL_ARTIFACT_DIR=%s\nRENTAL_DEFAULT_CSV=%s\nRENTAL_ADAPTIVE_CSV=%s\n' \
  "$OUT_DIR" "$OUT_DIR/$BASE.csv" "$OUT_DIR/$ADAPT.csv"
log "copy all rental-*.csv + rental-*.json pairs into benchmarks/rental/ in the repository, then run python calibrate.py; stop the instance now"
