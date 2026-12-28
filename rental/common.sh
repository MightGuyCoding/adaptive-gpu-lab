#!/usr/bin/env bash
# Shared helpers for rental/session_a.sh and rental/session_b.sh (source this file).
# Requirements on the rented host: bash, git, cmake, a CUDA toolkit (12.4 for Pascal/Volta),
# nvidia-smi, and one of hf / huggingface-cli / curl / wget to fetch GGUF files.

: "${LLAMA_COMMIT:=3e4dfa8f39f904e681737d9f512a6e6338d848aa}"
: "${LLAMA_DIR:=${HOME}/llama.cpp}"
: "${MODELS_DIR:=${HOME}/models}"
: "${REPEATS:=3}"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

detect_cuda_arch() {
  local cc
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 | head -n1 | tr -d '[:space:]')"
  case "$cc" in
    6.0) echo 60 ;;
    6.1) echo 61 ;;
    7.0) echo 70 ;;
    7.5) echo 75 ;;
    8.0) echo 80 ;;
    8.6) echo 86 ;;
    8.9) echo 89 ;;
    9.0) echo 90 ;;
    *) die "compute capability '$cc' is not handled; use CUDA 12.4 for Pascal/Volta or edit detect_cuda_arch" ;;
  esac
}

build_llama() {
  have git || die "git not found"
  have cmake || die "cmake not found"
  have nvcc || die "nvcc not found: start from a CUDA devel image (CUDA 12.4 for Pascal/Volta)"
  local arch
  arch="$(detect_cuda_arch)"
  log "CUDA arch sm_${arch}; nvcc: $(nvcc --version | tail -n1)"
  if [ ! -d "$LLAMA_DIR/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  fi
  git -C "$LLAMA_DIR" fetch --all --tags --quiet || true
  git -C "$LLAMA_DIR" checkout --quiet "$LLAMA_COMMIT"
  log "llama.cpp commit $(git -C "$LLAMA_DIR" rev-parse HEAD)"
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA_DIR/build" --target llama-bench -j"$(nproc 2>/dev/null || echo 4)"
  LLAMA_BENCH="$LLAMA_DIR/build/bin/llama-bench"
  [ -x "$LLAMA_BENCH" ] || die "llama-bench was not built at $LLAMA_BENCH"
  "$LLAMA_BENCH" --list-devices || true
}

ensure_model() {
  local repo="$1" file="$2"
  local url="https://huggingface.co/${repo}/resolve/main/${file}"
  mkdir -p "$MODELS_DIR"
  if [ -s "$MODELS_DIR/$file" ]; then
    log "model present: $file"
    return 0
  fi
  log "downloading $repo/$file"
  if have hf; then
    hf download "$repo" "$file" --local-dir "$MODELS_DIR"
  elif have huggingface-cli; then
    huggingface-cli download "$repo" "$file" --local-dir "$MODELS_DIR"
  elif have curl; then
    curl -L --fail --retry 3 -o "$MODELS_DIR/$file.part" "$url" && mv "$MODELS_DIR/$file.part" "$MODELS_DIR/$file"
  elif have wget; then
    wget -O "$MODELS_DIR/$file.part" "$url" && mv "$MODELS_DIR/$file.part" "$MODELS_DIR/$file"
  else
    die "no downloader (hf, huggingface-cli, curl, wget) to fetch $file"
  fi
  [ -s "$MODELS_DIR/$file" ] || die "download failed: $file"
}

# Combine llama-bench CSV outputs sharing one header (later parts lose their header line).
combine_csv() {
  local out="$1"; shift
  local first=1 part
  : > "$out"
  for part in "$@"; do
    [ -s "$part" ] || continue
    if [ "$first" -eq 1 ]; then cat "$part" >> "$out"; first=0
    else tail -n +2 "$part" >> "$out"; fi
  done
  [ -s "$out" ] || die "no llama-bench CSV rows were produced for $out"
}

log_host_facts() {
  local out="$1"
  mkdir -p "$out"
  log "GPU: $(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tr '\n' ';')"
  nvidia-smi -L | tee "$out/nvidia-smi-L.txt"
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,memory.used,clocks.max.memory,clocks.max.sm,power.limit,compute_cap,pcie.link.gen.current,pcie.link.width.current \
    --format=csv | tee "$out/gpu-info.csv"
  nvidia-smi topo -m > "$out/topology.txt" 2>&1 || true
  nvidia-smi --query-gpu=clocks.sm,clocks.memory,temperature.gpu,power.draw,memory.used \
    --format=csv > "$out/gpu-state-before.csv" || true
}

run_copy_bench() {
  local out="$1" script_dir="$2"
  if have nvcc && [ -f "$script_dir/copy_bench.cu" ]; then
    log "building and running directional copy test"
    nvcc -O3 -o "$out/copy_bench" "$script_dir/copy_bench.cu" || { log "copy_bench build failed (skipped)"; return 0; }
    "$out/copy_bench" | tee "$out/copy_bandwidth.csv" || log "copy_bench failed (skipped)"
  else
    log "nvcc/copy_bench.cu missing; copy test skipped"
  fi
}

# Build a llama-bench model argument list from absolute file paths.
model_args() {
  local f
  MODEL_ARGS=()
  for f in "$@"; do MODEL_ARGS+=(-m "$f"); done
}

run_bench() {
  # run_bench <stdout.csv> <stderr.log> <llama-bench args...>
  local csv="$1" err="$2"; shift 2
  log "llama-bench $*"
  if ! "$LLAMA_BENCH" "$@" -o csv > "$csv" 2> "$err"; then
    tail -n 25 "$err" >&2 || true
    log "llama-bench failed (see $err)"
    return 1
  fi
  if [ ! -s "$csv" ]; then
    log "llama-bench produced no rows (see $err)"
    return 1
  fi
  return 0
}
