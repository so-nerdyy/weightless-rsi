#!/usr/bin/env bash
set -euo pipefail

# Start Unsloth llama-server serving frozen thinkingmachines/Inkling-2-Mini on GPU
# Usage: bash scripts/start_inkling_server.sh [q8|q4] [np_slots] [ctx_size] [nodraft|dspark]
QUANT="${1:-q8}"
NP_SLOTS="${2:-12}"
CTX_SIZE="${3:-196608}"
DRAFT_MODE="${4:-nodraft}"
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

if [ "$QUANT" = "q4" ]; then
  MODEL_FILE="Inkling-2-Mini-UD-Q4_K_XL.gguf"
else
  MODEL_FILE="Inkling-2-Mini-UD-Q8_K_XL.gguf"
fi
DRAFT_FILE="dspark-Inkling-2-Mini-Q8_0.gguf"

if [ ! -f "$MODEL_DIR/$MODEL_FILE" ]; then
  echo "[setup] Downloading $MODEL_FILE from unsloth/Inkling-2-Mini-GGUF..."
  curl -L --progress-bar -o "$MODEL_DIR/$MODEL_FILE" \
    "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/$MODEL_FILE"
fi

if [ "$DRAFT_MODE" = "dspark" ] && [ ! -f "$MODEL_DIR/$DRAFT_FILE" ]; then
  echo "[setup] Downloading $DRAFT_FILE from unsloth/Inkling-2-Mini-GGUF..."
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

EXTRA_ARGS=()
if [ "$DRAFT_MODE" = "dspark" ]; then
  EXTRA_ARGS+=(--model-draft "$MODEL_DIR/$DRAFT_FILE" --spec-type draft-dspark --spec-draft-n-max 7 --n-gpu-layers-draft 99)
fi

echo "[server] Launching llama-server ($MODEL_FILE, np=$NP_SLOTS, ctx=$CTX_SIZE, draft=$DRAFT_MODE)..."

nohup "$LLAMA_DIR/llama-server" \
  --model "$MODEL_DIR/$MODEL_FILE" \
  --alias "thinkingmachines/Inkling-2-Mini" \
  "${EXTRA_ARGS[@]}" \
  --n-gpu-layers 99 \
  --flash-attn on \
  --jinja \
  --reasoning-format auto \
  -cb \
  -np "$NP_SLOTS" \
  -c "$CTX_SIZE" \
  -b 4096 \
  -ub 512 \
  -ctk q8_0 \
  -ctv q8_0 \
  --port 8000 \
  --host 127.0.0.1 \
  > "$HOME/llama_server.log" 2>&1 < /dev/null &

SERVER_PID=$!
echo "$SERVER_PID" > "$HOME/llama_server.pid"

for i in $(seq 1 90); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[error] llama-server exited early! Last 40 lines of log:"
    tail -n 40 "$HOME/llama_server.log"
    exit 1
  fi
  if curl -s http://127.0.0.1:8000/v1/models | grep -q "Inkling"; then
    echo "[ready] llama-server is UP (PID=$SERVER_PID)!"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
    exit 0
  fi
  sleep 2
done

echo "[error] Timed out waiting for llama-server. Log tail:"
tail -n 40 "$HOME/llama_server.log"
exit 1
