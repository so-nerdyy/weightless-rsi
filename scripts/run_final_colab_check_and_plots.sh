#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/3] Colab Pro L4 24GB Portability Verification (UD-Q4_K_XL + draft-dspark max=7) ==="
pkill -f "vllm" || true
pkill -x llama-server || true
sleep 2

bash scripts/start_inkling_server.sh q4 4 65536 dspark

# Run 44-task Dev portability verification with winning GEPA-evolved prompt + M1 14k budget on Colab-L4 quant
python -m benchmarks.run_eval \
  --run-id colab_q4_gepa_m1_16k_dev \
  --split dev \
  --mode m1_hygiene \
  --temperature 0.7 \
  --effort-init 0.5 \
  --max-tokens 14336 \
  --workers 4 \
  --quant-profile UD-Q4_K_XL

echo "=== [2/3] Stopping ALL GPU inference servers cleanly (zero idle burn) ==="
pkill -x llama-server || true
pkill -f "vllm" || true
sleep 2
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

echo "=== [3/3] Computing all paper statistics & generating 3 publication SVG figures ==="
python scripts/compute_all_paper_stats.py
python scripts/generate_paper_figures.py
echo "=== DONE ==="
