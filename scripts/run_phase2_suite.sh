#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] Updating clean M2b row in Qualia table ==="
python -m benchmarks.run_eval \
  --run-id vllm_m2b_budget16k_disc_dev \
  --split dev \
  --mode m2_disc_debug \
  --temperature 0.7 \
  --effort-init 0.5 \
  --effort-repair 0.7 \
  --effort-ut 0.2 \
  --repair-rounds 2 \
  --max-tokens 16384 \
  --workers 16 \
  --quant-profile vLLM-NVFP4

echo "=== [2/4] Running M3: Full CoSPlay + Output-Consensus MBR + Judgment Distribution ==="
python -m benchmarks.run_eval \
  --run-id vllm_m3_cosplay_mbr_dev \
  --split dev \
  --mode m3_cosplay_mbr \
  --temperature 0.7 \
  --effort-init 0.5 \
  --effort-repair 0.7 \
  --effort-ut 0.2 \
  --cosplay-codes 3 \
  --cosplay-tests 3 \
  --max-tokens 16384 \
  --workers 16 \
  --quant-profile vLLM-NVFP4

echo "=== [3/4] Installing M_0-Verified Domain Skills & Running M4: Skills + Read-Only API Probe + CoSPlay-MBR ==="
python scripts/install_domain_skills.py
python -m benchmarks.run_eval \
  --run-id vllm_m4_skills_api_dev \
  --split dev \
  --mode m4_full_rsi \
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

echo "=== [4/4] Running M5: 4-Iteration Closed-Loop Autonomous RSI Evolution (GEPA + CoEvoSkills + SIM + GUARD + EvoX + Dream-RSI) ==="
python -m benchmarks.run_rsi_loop \
  --parent-run-id vllm_m4_skills_api_dev \
  --iterations 4 \
  --eval-mode m4_full_rsi \
  --workers 16 \
  --quant-profile vLLM-NVFP4

echo "=== PHASE 2 COMPLETE! Summary Table ==="
python -c "
import json
from pathlib import Path
for p in sorted(Path('ledger/benchmarks').glob('vllm_*/summary.json')):
    s = json.loads(p.read_text())
    ss = s['suite_scores']
    print(f\"{s['run_id']:32s} | agg={s['aggregate_score']*100:5.1f}% ({s['passed_tasks']:2d}/{s['total_tasks']}) | bcb={ss.get('bcb_hard',0)*100:5.1f}% | lcb={ss.get('lcb_v6',0)*100:5.1f}% | sys={ss.get('systems_sci',0)*100:5.1f}% | str={ss.get('starter_v1',0)*100:5.1f}% | wall={s['wall_s']:5.1f}s\")
"
