#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../config/qwen4.env
source "$ROOT/config/qwen4.env"

export LD_LIBRARY_PATH="$ROOT/runtime/llama:$ROOT/runtime/llama/cuda:${LD_LIBRARY_PATH:-}"
# llama.cpp decodes WebP images by invoking ffmpeg/ffprobe from PATH.
export PATH="$ROOT/runtime/ffmpeg/bin:$PATH"
SERVER="$ROOT/runtime/llama/llama-server"

args=(
  -m "$MODEL_MAIN"
  --shard "$MODEL_SHARD"
  --load-mode mmap
  --lazy-mode on
  -ot per_layer_token_embd=CPU
  --n-gpu-layers "$N_GPU_LAYERS"
  --n-cpu-moe "$N_CPU_MOE"
  --moe-cache-mib "$MOE_CACHE_MIB"
  --cache-ram "$CACHE_RAM_MIB"
  --ctx-size "$CTX_SIZE"
  --parallel "$PARALLEL"
  --flash-attn "$FLASH_ATTN"
  --cache-type-k "$CACHE_TYPE_K"
  --cache-type-v "$CACHE_TYPE_V"
  --threads "$THREADS"
  --temp "$TEMP"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
  --min-p "$MIN_P"
  --presence-penalty "$PRESENCE_PENALTY"
  --reasoning "$REASONING"
  --host "$HOST"
  --port "$PORT"
  --alias "$MODEL_ALIAS"
  --api-key-file "$API_KEY_FILE"
  --jinja
  --no-context-shift
  --timeout "$REQUEST_TIMEOUT"
  --metrics
  --no-webui
  --no-slots
)

if [[ "$REASONING" != "off" ]]; then
  args+=(--reasoning-effort "$REASONING_EFFORT")
fi

if [[ -n "${MMPROJ:-}" ]]; then
  args+=(--mmproj "$MMPROJ")
  if [[ "${MMPROJ_OFFLOAD:-on}" == "off" ]]; then
    args+=(--no-mmproj-offload)
  fi
fi

exec "$SERVER" "${args[@]}"
