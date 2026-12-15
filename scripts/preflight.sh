#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../config/qwen4.env
source "$ROOT/config/qwen4.env"

fail() { echo "preflight: $*" >&2; exit 1; }
warn() { echo "preflight: WARNING: $*" >&2; }

[[ -r "$MODEL_MAIN" ]] || fail "main model not readable: $MODEL_MAIN"
[[ -r "$MODEL_SHARD" ]] || fail "engram shard not readable: $MODEL_SHARD"
if [[ -n "${MMPROJ:-}" ]]; then
  [[ -r "$MMPROJ" ]] || fail "mmproj not readable: $MMPROJ"
fi
[[ -r "$API_KEY_FILE" ]] || fail "API key file not readable: $API_KEY_FILE"
[[ -s "$API_KEY_FILE" ]] || fail "API key file is empty: $API_KEY_FILE"

key_perms="$(stat -c '%a' "$API_KEY_FILE")"
if [[ "$key_perms" != "600" && "$key_perms" != "400" ]]; then
  warn "API key file permissions are $key_perms (recommended: 600)"
fi

if grep -Eq '^[[:space:]]*$' "$API_KEY_FILE"; then
  fail "API key file contains an empty line"
fi

if ss -H -ltn "sport = :$PORT" | grep -q .; then
  fail "port $PORT is already in use"
fi

mem_avail_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
if [[ -z "$mem_avail_kib" ]]; then
  fail "could not read MemAvailable from /proc/meminfo"
fi
mem_avail_mib=$((mem_avail_kib / 1024))

if (( mem_avail_mib < MIN_FREE_MEM_MIB )); then
  fail "only ${mem_avail_mib} MiB RAM available; need at least ${MIN_FREE_MEM_MIB} MiB"
fi
if (( mem_avail_mib < RECOMMENDED_FREE_MEM_MIB )); then
  warn "only ${mem_avail_mib} MiB RAM available; IQ3_XXS works best with >= ${RECOMMENDED_FREE_MEM_MIB} MiB. Close browsers and other Electron apps if decoding slows down."
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  vram_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ "$vram_free_mib" =~ ^[0-9]+$ ]]; then
    if (( vram_free_mib < MIN_FREE_VRAM_MIB )); then
      fail "only ${vram_free_mib} MiB VRAM free; need at least ${MIN_FREE_VRAM_MIB} MiB"
    fi
    echo "preflight: ${mem_avail_mib} MiB RAM and ${vram_free_mib} MiB VRAM available"
  else
    warn "could not read free VRAM"
  fi
else
  warn "nvidia-smi not found; skipping VRAM check"
fi

disk_avail_mib="$(df -Pm "$(dirname "$MODEL_MAIN")" | awk 'NR==2 {print $4}')"
if (( disk_avail_mib < MIN_FREE_DISK_MIB )); then
  fail "only ${disk_avail_mib} MiB disk free on model filesystem"
fi

echo "preflight: ok"
