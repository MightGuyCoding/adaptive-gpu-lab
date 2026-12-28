#!/usr/bin/env bash
# Session C: compile and time the generated Q4_0 / Q4_K_M GEMV kernel variants on one modern CUDA GPU.
# Optional / later stage; Session A/B remain the first rental priorities.
#
# Usage on the host:
#   CUDA_SRC=/path/to/gemv_q4_0.cu bash rental/session_c.sh
#   CUDA_SRC=/path/to/kernels/generated bash rental/session_c.sh   # compiles every .cu in the directory
# Generate locally first:
#   python kernel_evo.py --emit-cuda kernels/generated
# Environment overrides: PROFILE, DATE, OUT_DIR, ARCH (default sm_86 for RTX 3060/3090; sm_89 for RTX 4090).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$DIR/common.sh"

: "${CUDA_SRC:?set CUDA_SRC to the generated .cu file or directory (python kernel_evo.py --emit-cuda kernels/generated)}"
: "${DATE:=$(date -u +%Y-%m-%d)}"
[[ "$DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || die "DATE must be YYYY-MM-DD"
: "${OUT_DIR:=$DIR/results/${DATE}-sessionC}"
: "${ARCH:=sm_86}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$OUT_DIR"

if [ -d "$CUDA_SRC" ]; then
  SRC_FILES=("$CUDA_SRC"/*.cu)
else
  SRC_FILES=("$CUDA_SRC")
fi
[ -f "${SRC_FILES[0]}" ] || die "no .cu source found in $CUDA_SRC"

have nvcc || die "nvcc not found: start from a CUDA devel image (CUDA 12.4+ for Pascal/Volta or 12.8+ for Blackwell)"
log "session C: compiling ${#SRC_FILES[@]} source(s) for ${ARCH} into $OUT_DIR"
log_host_facts "$OUT_DIR"
nvcc --version | tail -n 2 | tee "$OUT_DIR/nvcc-version.txt"
CSV_PARTS=()
for src in "${SRC_FILES[@]}"; do
  name="$(basename "$src" .cu)"
  log "compiling $name"
  nvcc -O3 -arch="$ARCH" -o "$OUT_DIR/$name" "$src" 2>&1 | tee "$OUT_DIR/compile-$name.log"
  [ -x "$OUT_DIR/$name" ] || die "compile failed for $name (see $OUT_DIR/compile-$name.log)"
  # Optional PROFILE=<profiles.csv id> is written into the device column so --import-results can join roofline.
  "$OUT_DIR/$name" "${PROFILE:-}" > "$OUT_DIR/$name.csv"
  CSV_PARTS+=("$OUT_DIR/$name.csv")
done
combine_csv "$OUT_DIR/kernel_results.csv" "${CSV_PARTS[@]}"
nvidia-smi --query-gpu=clocks.sm,clocks.memory,temperature.gpu,power.draw --format=csv > "$OUT_DIR/gpu-state-after.csv" || true
log "session C finished"
printf 'RENTAL_ARTIFACT_DIR=%s\nRENTAL_KERNEL_CSV=%s\n' "$OUT_DIR" "$OUT_DIR/kernel_results.csv"
log "copy $OUT_DIR/kernel_results.csv back for comparison with kernel_evo.py roofline predictions; stop the instance now"
