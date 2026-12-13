#!/usr/bin/env bash
set -euo pipefail

base="${BASE_MODEL:-outputs/base_model}"
adapter="${ADAPTER_PATH:-outputs/qlora_adapter}"
if [[ ! -f "$base/config.json" || ! -f "$adapter/adapter_config.json" ]]; then
  printf 'Modèle ou adaptateur introuvable. Exécutez depuis la racine du projet.\n' >&2
  exit 1
fi

exec vllm serve "$base" \
  --host 127.0.0.1 \
  --port "${PORT:-8000}" \
  --dtype "${DTYPE:-bfloat16}" \
  --max-model-len 2048 \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.8}" \
  --disable-prefix-caching \
  --enable-lora \
  --max-lora-rank 16 \
  --lora-modules "support=$adapter" \
  "$@"
