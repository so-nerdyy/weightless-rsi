#!/usr/bin/env bash
set -euo pipefail

# Launch one GPU-pinned Unsloth llama-server per available CUDA GPU (ports 8000, 8001, ...)
# Usage: bash scripts/start_multi_gpu_servers.sh [q4|q8] [np_per_gpu] [ctx_per_gpu] [dspark|nodraft]
QUANT="${1:-q4}"
NP_PER_GPU="${2:-4}"
CTX_PER_GPU="${3:-65536}"
DRAFT_MODE="${4:-dspark}"
MODEL_DIR="$HOME/inkling_models"
LLAMA_DIR="$HOME/llama_cpp_bin_cu12"

mkdir -p "$MODEL_DIR" "$LLAMA_DIR"

if [ ! -x "$LLAMA_DIR/llama-server" ]; then
  echo "[setup] Downloading prebuilt unslothai/llama.cpp b12823-mix-034de92 (cuda12-portable)..."
  curl -L --progress-bar -o /tmp/llama_cu12.tar.gz \
    "https://github.com/unslothai/llama.cpp/releases/download/b12823-mix-034de92/app-b12823-mix-034de92-linux-x64-cuda12-portable.tar.gz"
  tar -xzf /tmp/llama_cu12.tar.gz -C "$LLAMA_DIR"
  rm -f /tmp/llama_cu12.tar.gz
  BIN_PATH="$(find "$LLAMA_DIR" -name llama-server -type f | head -n 1)"
  if [ "$BIN_PATH" != "$LLAMA_DIR/llama-server" ]; then
    ln -sf "$BIN_PATH" "$LLAMA_DIR/llama-server"
  fi
fi

if [ "$QUANT" = "q8" ]; then
  MODEL_FILE="Inkling-2-Mini-UD-Q8_K_XL.gguf"
else
  MODEL_FILE="Inkling-2-Mini-UD-Q4_K_XL.gguf"
fi
DRAFT_FILE="dspark-Inkling-2-Mini-Q8_0.gguf"

if [ ! -f "$MODEL_DIR/$MODEL_FILE" ]; then
  echo "[setup] Downloading $MODEL_FILE..."
  curl -L --progress-bar -o "$MODEL_DIR/$MODEL_FILE" \
    "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/$MODEL_FILE"
fi
if [ "$DRAFT_MODE" = "dspark" ] && [ ! -f "$MODEL_DIR/$DRAFT_FILE" ]; then
  echo "[setup] Downloading $DRAFT_FILE..."
  curl -L --progress-bar -o "$MODEL_DIR/$DRAFT_FILE" \
    "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/$DRAFT_FILE"
fi

pkill -x llama-server || true
sleep 2

LIB_DIR="$(dirname "$(readlink -f "$LLAMA_DIR/llama-server")")"
CUDA_EXTRA="$(python -c '
import glob, os, sys
dirs = set()
for root in sys.path:
    for p in glob.glob(os.path.join(root, "nvidia", "*", "lib")):
        if os.path.isdir(p):
            dirs.add(p)
for p in ["/usr/local/cuda/lib64", "/usr/local/cuda-12/lib64"]:
    if os.path.isdir(p):
        dirs.add(p)
print(":".join(sorted(dirs)))
')"
export LD_LIBRARY_PATH="${LIB_DIR}:${CUDA_EXTRA}:${LD_LIBRARY_PATH:-}"

NUM_GPUS="$(nvidia-smi --list-gpus | wc -l)"
echo "[multi-gpu] Detected $NUM_GPUS GPU(s); launching $MODEL_FILE (np=$NP_PER_GPU, draft=$DRAFT_MODE) on each..."

EXTRA_ARGS=()
if [ "$DRAFT_MODE" = "dspark" ]; then
  EXTRA_ARGS+=(--model-draft "$MODEL_DIR/$DRAFT_FILE" --spec-type draft-dspark --spec-draft-n-max 2 --n-gpu-layers-draft 99)
fi

for ((g=0; g<NUM_GPUS; g++)); do
  PORT=$((8000 + g))
  CUDA_VISIBLE_DEVICES="$g" nohup "$LLAMA_DIR/llama-server" \
    --model "$MODEL_DIR/$MODEL_FILE" \
    --alias "thinkingmachines/Inkling-2-Mini" \
    "${EXTRA_ARGS[@]}" \
    --n-gpu-layers 99 \
    --flash-attn on \
    --jinja \
    --reasoning-format auto \
    -cb \
    -np "$NP_PER_GPU" \
    -c "$CTX_PER_GPU" \
    -b 2048 \
    -ub 256 \
    -ctk q8_0 \
    -ctv q8_0 \
    --port "$PORT" \
    --host 127.0.0.1 \
    > "$HOME/llama_server_gpu${g}.log" 2>&1 < /dev/null &
  echo "[multi-gpu] Started GPU $g on port $PORT (PID=$!)"
done

for ((g=0; g<NUM_GPUS; g++)); do
  PORT=$((8000 + g))
  for i in $(seq 1 90); do
    if curl -s "http://127.0.0.1:${PORT}/v1/models" | grep -q "Inkling"; then
      echo "[ready] GPU $g server UP on http://127.0.0.1:${PORT}/v1"
      break
    fi
    sleep 2
  done
done

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
