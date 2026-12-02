#!/usr/bin/env bash
set -euo pipefail

# Launch vLLM 0.35.0 serving frozen thinkingmachines/Inkling-2-Mini on A100 80GB
# Uses fused CUDA MoE kernels + DSpark speculative decoding (7 tokens) + high-concurrency continuous batching
pkill -x llama-server || true
pkill -f "vllm.entrypoints.openai.api_server" || true
pkill -f "vllm serve" || true
sleep 3

export HF_HOME="$HOME/hf_cache"
export VLLM_USE_V1=1
export PATH="$HOME/vllm_venv/bin:$PATH"

echo "[vllm] Starting vllm serve thinkingmachines/Inkling-2-Mini on A100 80GB..."
nohup "$HOME/vllm_venv/bin/vllm" serve thinkingmachines/Inkling-2-Mini \
  --tensor-parallel-size 1 \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 24576 \
  --gpu-memory-utilization 0.90 \
  --reasoning-parser inkling \
  --enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  > "$HOME/vllm_server.log" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$HOME/vllm_server.pid"

for i in $(seq 1 150); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[error] vLLM exited early! Last 50 lines of log:"
    tail -n 50 "$HOME/vllm_server.log"
    exit 1
  fi
  if curl -s http://127.0.0.1:8000/v1/models | grep -q "Inkling"; then
    echo "[ready] vLLM is UP (PID=$PID)!"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
    exit 0
  fi
  sleep 2
done

echo "[error] Timed out waiting for vLLM. Last 50 lines of log:"
tail -n 50 "$HOME/vllm_server.log"
exit 1
