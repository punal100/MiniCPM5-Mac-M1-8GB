#!/usr/bin/env bash
set -euo pipefail

WS="${LLM_WORKSPACE:-$HOME/llm-workspace}"
BIN="${LLAMA_SERVER_BIN:-$WS/engines/llama.cpp-omni/build-metal/bin/llama-server}"
MODEL="${MODEL_PATH:-$WS/models/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf}"
LOOP="${LOOP_ADAPTER:-$WS/checkpoints/minicpm5_loop_12_18_t2_best.loopbin}"
OVL="${F16_OVERLAY:-$WS/overlays/ovl_set1_shexp20_27_bf16.f16ovl}"
THINK_BUDGET="${THINK_BUDGET:-0}"
PORT="${PORT:-8080}"

export LLAMA_MINICPM5_LOOP_ADAPTER="$LOOP"
export LLAMA_WSP_F16_OVERLAY="$OVL"
export LLAMA_MINICPM5_LOOP_HARD_EE_COS="0.0"
export LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY="1"
export LLAMA_MOE_DECODE_WINDOW="72"
if [ "$THINK_BUDGET" -gt 0 ]; then
  export LLAMA_MINICPM5_THINK_BUDGET="$THINK_BUDGET"
else
  unset LLAMA_MINICPM5_THINK_BUDGET || true
fi

exec "$BIN" -m "$MODEL" -a MiniCPM5-15B-A2.5B --host 127.0.0.1 --port "$PORT" \
  -fit off -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 256 -ub 256 -c 4096 -np 1 -t 4 \
  --moe-slot-bank 192 --moe-predictor --no-mmap --direct-io \
  --cache-ram 0 --ctx-checkpoints 0 --min-p 0 --jinja
