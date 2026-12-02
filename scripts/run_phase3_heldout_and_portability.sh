#!/usr/bin/env bash
set -euo pipefail

echo "=================================================================="
echo "[1/6] Dev verification of Winning Evolved RSI Stack (M5 GEPA + CoSPlay-MBR + BCB API Probe)"
echo "=================================================================="
python -m benchmarks.run_eval \
  --run-id vllm_m5_gepa_cosplay_dev \
  --split dev \
  --mode m3_cosplay_mbr \
  --temperature 0.7 \
  --effort-init 0.5 \
  --effort-repair 0.7 \
  --effort-ut 0.2 \
  --cosplay-codes 3 \
  --cosplay-tests 3 \
  --max-tokens 16384 \
  --api-probe \
  --workers 16 \
  --quant-profile vLLM-NVFP4

echo "=================================================================="
echo "[2/6] STRICT ISOLATED HELD-OUT (80 tasks): Untouched Baseline v0"
echo "=================================================================="
python -m benchmarks.run_eval \
  --run-id vllm_baseline_v0_heldout \
  --split heldout \
  --mode baseline_v0 \
  --temperature 0.2 \
  --max-tokens 8192 \
  --workers 16 \
  --quant-profile vLLM-NVFP4

echo "=================================================================="
echo "[3/6] STRICT ISOLATED HELD-OUT (80 tasks): M1 Serving & Effort Hygiene"
echo "=================================================================="
python -m benchmarks.run_eval \
  --run-id vllm_m1_hygiene_heldout \
  --split heldout \
  --mode m1_hygiene \
  --temperature 0.7 \
  --effort-init 0.5 \
  --max-tokens 16384 \
  --workers 16 \
  --quant-profile vLLM-NVFP4

echo "=================================================================="
echo "[4/6] STRICT ISOLATED HELD-OUT (80 tasks x k=3 rollouts): Winning Evolved RSI Stack"
echo "=================================================================="
for R in 1 2 3; do
  echo "--- Held-Out Rollout ${R}/3 ---"
  python -m benchmarks.run_eval \
    --run-id "vllm_winner_heldout_r${R}" \
    --split heldout \
    --mode m3_cosplay_mbr \
    --temperature 0.7 \
    --effort-init 0.5 \
    --effort-repair 0.7 \
    --effort-ut 0.2 \
    --cosplay-codes 3 \
    --cosplay-tests 3 \
    --max-tokens 16384 \
    --api-probe \
    --workers 16 \
    --quant-profile vLLM-NVFP4
done

echo "=================================================================="
echo "[5/6] Colab Pro L4 24GB Portability Check (UD-Q4_K_XL + DSpark-7, VRAM < 22 GB)"
echo "=================================================================="
pkill -f "vllm" || true
sleep 3

# Launch llama-server with exact Colab Pro L4 24GB quant + tuned --spec-draft-n-max 7
LD_LIB_EXTRA=""
for d in $(python -c "import site, pathlib; [print(p) for sp in site.getsitepackages() for p in pathlib.Path(sp, 'nvidia').glob('*/lib')]" 2>/dev/null); do
  LD_LIB_EXTRA="${LD_LIB_EXTRA}:${d}"
done
export LD_LIBRARY_PATH="$HOME/llama_cpp_bin_cu12${LD_LIB_EXTRA}:${LD_LIBRARY_PATH:-}"

nohup "$HOME/llama_cpp_bin_cu12/llama-server" \
  -m "$HOME/inkling_models/Inkling-2-Mini-UD-Q4_K_XL.gguf" \
  -md "$HOME/inkling_models/Inkling-2-Mini-dspark-Q8_0.gguf" \
  --spec-type draft \
  --spec-draft-n-max 7 \
  -ngl 999 -ngld 999 -fa on -np 4 -c 65536 -ub 512 \
  --jinja --port 8000 --host 127.0.0.1 \
  --alias thinkingmachines/Inkling-2-Mini \
  > "$HOME/llama_server_colab_q4.log" 2>&1 < /dev/null &
LPID=$!

for i in $(seq 1 60); do
  if curl -s http://127.0.0.1:8000/health | grep -q '"status":"ok"'; then
    echo "[ready] Colab-L4 UD-Q4_K_XL + DSpark-7 llama-server UP (PID=$LPID)"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
    break
  fi
  sleep 2
done

# Run full 44-task Dev portability check with GEPA-evolved prompt + M2b 16k budget on Colab-L4 UD-Q4_K_XL quant
python -m benchmarks.run_eval \
  --run-id colab_q4_gepa_m2b_dev \
  --split dev \
  --mode m2_disc_debug \
  --temperature 0.7 \
  --effort-init 0.5 \
  --effort-repair 0.7 \
  --effort-ut 0.2 \
  --repair-rounds 2 \
  --max-tokens 14336 \
  --api-probe \
  --workers 4 \
  --quant-profile UD-Q4_K_XL

echo "=================================================================="
echo "[6/6] Stopping GPU inference servers cleanly & printing paired stats"
echo "=================================================================="
pkill -x llama-server || true
pkill -f "vllm" || true

python scripts/analyze_results.py \
  ledger/benchmarks/vllm_baseline_v0_heldout/verdict.json \
  ledger/benchmarks/vllm_winner_heldout_r1/verdict.json \
  ledger/benchmarks/vllm_winner_heldout_r2/verdict.json \
  ledger/benchmarks/vllm_winner_heldout_r3/verdict.json \
  > ledger/heldout_confirmation_stats.json

cat ledger/heldout_confirmation_stats.json
echo "=== ALL PHASE 3 CONFIRMATION + PORTABILITY RUNS COMPLETE ==="
