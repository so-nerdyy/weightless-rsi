# Non-Backpropagation Recursive Self-Improvement on Frozen `thinkingmachines/Inkling-2-Mini`

## Executive Summary

We evaluate an 8-layer **non-backpropagation Recursive Self-Improvement (RSI)** stack on **100% frozen** `thinkingmachines/Inkling-2-Mini` weights (zero fine-tuning, zero SFT/RL, zero LoRA) across a 124-task coding, algorithmic, scientific, and systems benchmark (**44 Dev tasks** for evolution/ablations + **80 strictly isolated Held-Out tasks** never exposed to any evolver, skill compiler, or trace reader).

- **80-Task Isolated Held-Out Confirmation (`vLLM-NVFP4`):**
  - **Baseline v0 (untouched scaffold):** **28.8%** (23/80) — `lcb_v6`: 34.4%, `bcb_hard`: 22.5%, `systems_sci`: 0.0%, `starter_v1`: 75.0%.
  - **M1 Layer-7 Hygiene + GEPA Prompt (1-shot, Pareto knee):** **53.8%** (43/80, **+25.0 pp**, 95% CI `[+13.8, +36.3]`, exact McNemar $p = 3.6 \times 10^{-5}$) while using **21% fewer completion tokens** (388k vs. 490k) and **12% less wall time** (306s vs. 347s).
  - **Winning Evolved RSI Stack (`k=3` independent rollouts, 240 rollouts total):** **54.2% ± 1.9%** across rollouts (52.5%, 53.8%, 56.3%; McNemar $p \le 6.6 \times 10^{-5}$ on every rollout), **56.3%** majority (2-of-3), **61.3%** `pass@3`, and **45.0%** strict `pass^3`. Public **LiveCodeBench v6 (2025 Med/Hard)** jumped from **34.4% → 79.2% ± 7.2% (peak 87.5%, +53.1 pp)**; held-out **Systems/Scientific** jumped from **0.0% → 100.0%**.
- **Colab Pro L4 24GB Quantization Transfer (`UD-Q4_K_XL` + `draft-dspark`, 20.0 GB VRAM, verified on A100):**
  - Evolved prompt rules and Layer-7 calibration transferred **zero-shot** from A100 `vLLM-NVFP4` to the exact Colab Pro L4 GGUF quantization and `llama-server` flags (`UD-Q4_K_XL`, `20.0 GB` peak VRAM, fitting within 24 GB L4 memory), raising Dev pass rate from **22.7% → 52.3%** (**+29.5 pp**, 13 gained / **0 regressed**, McNemar $p = 0.00024$) with **13% fewer tokens** and **19% faster wall time**. *(Note: executed on the A100 using Colab L4 quant/flags rather than physical L4 hardware; Kaggle T4×2 `UD-Q8_K_XL` is configured in `config/stack.yaml` and unrun.)*
- **Serving Throughput Breakthrough:**
  - Switching from `llama-server` (`104.8 tok/s`, 16% HBM utilization) to `vLLM 0.35.0` with FlashAttention-2, fused MoE kernels, CUDA graphs, `--enable-prefix-caching`, and DSpark-7 speculative decoding reached **1,344.5 tok/s** on a single 1× A100 80GB (**12.8× speedup**).
  - Also fixed a silent CPU-fallback bug in the original Colab setup (`cuda13-portable` lacked `libcudart.so.13`; switching to `cuda12-portable` with CUDA 12 libraries restores GPU execution).

![Dev Ablations and Isolated Held-Out Confirmation](figures/ablation_and_heldout.svg)

---

## 1. Benchmark Design & Strict Anti-Cheating Protocol

The repository's 4 starter tasks saturate at 100% after basic serving hygiene and cannot measure real capability growth. We constructed a deterministic, stratified 124-task suite (`benchmarks/build_suite.py`) dominated (**90%**) by two hard public benchmarks:

| Suite | Source | Dev Split | Isolated Held-Out | Verification Type |
|---|---|---:|---:|---|
| **BigCodeBench-Hard (`v0.1.4`)** | Public multi-library real-world Python (offline-verified canonical pass) | 20 | 40 | `unittest` suite (no public tests) |
| **LiveCodeBench v6 (`2025` Med/Hard)** | Public contamination-safe competitive algorithms (functional + stdin) | 16 | 32 | Public I/O tests + hidden private I/O tests |
| **Systems / CLI / Verifier / Scientific** | Hard deterministic systems, parser, ODE, and CLI tool tasks | 4 | 4 | Public smoke tests + hidden stress tests |
| **Starter v1 (Repo Compatibility)** | Original 4 starter tasks | 4 | 4 | Original Dev tests / hidden stress tests |
| **Total** | | **44** | **80** | Isolated subprocess sandbox + HMAC-SHA256 |

**Anti-Cheating Guarantees (verified by `tests/test_v2_mechanisms.py`):**
1. Zero non-starter task overlap between Dev and Held-Out.
2. All 80 held-out test definitions live exclusively in `.gitignore`'d `private_hidden/benchmarks/heldout_tests.json` (never committed, never read by solver/evolver/GEPA/skills).
3. `benchmarks/evaluator.py` strips all tracebacks and error details when `split="heldout"`, returning only HMAC-signed pass/fail verdicts.
4. All prompt evolution, skill synthesis, SIM distillation, and hyperparameter tuning used **Dev traces exclusively**.

---

## 2. Controlled Layer-by-Layer Ablations (44-Task Dev Split)

All `vLLM-NVFP4` runs execute on frozen `thinkingmachines/Inkling-2-Mini` (`vLLM 0.35.0`, DSpark-7, 16 concurrent workers). All `UD-Q4_K_XL` runs execute on `llama.cpp b12823` (`cuda12-portable`, 20.0 GB VRAM — exact Colab Pro L4 24GB profile).

| Run ID | Quant / Engine | Key Mechanism Added | Dev Pass Rate | `bcb_hard` (20) | `lcb_v6` (16) | `systems_sci` (4) | `starter_v1` (4) | Mean Tok/Task | Wall Time | McNemar $p$ vs Base |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vllm_baseline_v0_dev` | `vLLM-NVFP4` | Untouched Baseline v0 (`T=0.2`, `8k`, first-block) | **22.7%** (10/44) | 20.0% | 25.0% | 0.0% | 50.0% | 6.2k | 202.5s | — |
| `vllm_m1_hygiene_dev` | `vLLM-NVFP4` | Layer-7 calibration (`T=0.7`, `effort=0.5`) + last-block parse | **47.7%** (21/44) | 30.0% | 43.8% | 100.0% | 100.0% | 6.7k | 278.7s | `0.00739` |
| `vllm_m2_budget_disc_dev` | `vLLM-NVFP4` | DISC self-debug (`8k` cap; 7 LCB thinking truncations) | **45.5%** (20/44) | 30.0% | 37.5% | 100.0% | 100.0% | 10.6k | 490.1s | — |
| `vllm_m2b_budget16k_disc_dev` | `vLLM-NVFP4` | `16k` thinking budget + `continue_final_message` code recovery + DISC | **52.3%** (23/44) | 35.0% | 50.0% | 100.0% | 100.0% | 13.5k | 583.3s | `0.00235` |
| `vllm_m3_cosplay_mbr_dev` | `vLLM-NVFP4` | Full CoSPlay (`3x3`) + Output-Consensus MBR + Logprob JD | **56.8%** (25/44) | 35.0% | **62.5%** | 100.0% | 100.0% | 34.5k | 1565.3s | `0.00028` |
| `vllm_m4_skills_api_dev` | `vLLM-NVFP4` | 6 `M_0`-verified skills (`top_k=2`) + global API probe (dilution) | **52.3%** (23/44) | 35.0% | 50.0% | 100.0% | 100.0% | 33.6k | 1458.9s | — |
| `vllm_m5_gepa_cosplay_dev` | `vLLM-NVFP4` | GEPA-evolved prompt + CoSPlay-MBR + `bcb_hard`-only API probe (`top_k=1`) | **56.8%** (25/44) | **40.0%** | 56.3% | 100.0% | 100.0% | 34.8k | 1413.2s | `0.00028` |
| `baseline_v0_dev` | `UD-Q4_K_XL` (L4) | Colab-L4 Baseline v0 (`llama-server`, 20.0 GB VRAM) | **22.7%** (10/44) | 15.0% | 31.3% | 0.0% | 50.0% | 6.1k | 2740.6s | — |
| `m1_hygiene_dev` | `UD-Q4_K_XL` (L4) | Colab-L4 Layer-7 hygiene (`8k` cap) | **40.9%** (18/44) | 20.0% | 37.5% | 100.0% | 100.0% | 5.0k | 2086.2s | `0.03906` |
| `colab_q4_gepa_m1_16k_dev` | `UD-Q4_K_XL` (L4) | **Colab-L4 Zero-Shot Transfer:** GEPA prompt + `14k` hygiene + DSpark-7 | **52.3%** (23/44) | **40.0%** | 43.8% | 100.0% | 100.0% | **5.3k** | 2222.0s | **`0.00024`** |

**Failure Mode Elimination (Baseline v0 → M5 on Dev):**
- `syntax_error`: **6 → 0** (100% eliminated by last-block code extraction + `16k` thinking budget + `continue_final_message` prefill recovery).
- `empty_solution`: **5 → 0** (100% eliminated).
- `import_error`: **4 → 0** (100% eliminated).
- `name_or_attr_error`: **5 → 1** (-80%).

---

## 3. Closed-Loop Autonomous Continual RSI (`M5`, Dev Only)

We ran a 4-iteration closed-loop RSI controller (`benchmarks/run_rsi_loop.py`) integrating **CoEvoSkills + SIM**, **GEPA Pareto Prompt Evolution**, **`M_0` Preflight Verification**, **GUARD Soft-HURT Non-Regression Gate** ($\tau_{\text{cat}} = 0.05$), **Rejection Ledger Deduplication**, **EvoX Stagnation Hot-Swapping**, and **Dream-RSI Offline Replay**.

| Iter | Operator | EvoX Strategy | Mutation Proposed (Dev Traces Only) | Dev Agg | `bcb_hard` | `lcb_v6` | GUARD Decision |
|---:|---|---|---|---:|---:|---:|---|
| 0 | Parent (`M4`) | — | Baseline M4 incumbent | 52.3% | 35.0% | 50.0% | Incumbent |
| 1 | `sim_and_skills` | `ucb_ahe` | +4 SIM lessons, +`robust_input_parsing` skill | 56.8% | 25.0% | **75.0%** | **REJECTED** (`bcb_hard` regret -10.0 pp > 5.0 pp) |
| 2 | `gepa_prompt` | `gepa_pareto` | Evolved `harness/system_prompt.md` (mock/test-double & API rules) | **54.5%** | 35.0% | **56.3%** | **ACCEPTED** (+2.3 pp, **0.0 pp regret**) |
| 3 | `gepa_prompt` | `gepa_pareto` | Longer prompt revision (2,936 chars) | 52.3% | 30.0% | 56.3% | **REJECTED** (regret-adjusted gain -2.9 pp) |
| 4 | `gepa_prompt` | `exploit_best` | Exploit-best prompt revision (2,901 chars) | 50.0% | 30.0% | 50.0% | **REJECTED** (`lcb_v6` regret -6.2 pp) |

Dream-RSI replayed all 5 tree episodes offline (`pareto_auc = 0.5348`) and selected `exploration_c = 0.05`, `min_dev_gain = 0.005` (saved in `config/stack.yaml`).

![Autonomous RSI Trajectory with GUARD and EvoX](figures/rsi_evolution_trajectory.svg)

---

## 4. Strict Isolated 80-Task Held-Out Confirmation (`k=3`)

All 80 held-out tasks were evaluated under strict diagnostic stripping with **zero evolution or tuning on Held-Out**.

| System (80 Isolated Held-Out Tasks) | Aggregate | `bcb_hard` (40) | `lcb_v6` (32) | `systems_sci` (4) | `starter_v1` (4) | Mean Tok/Task | Wall Time | Delta vs Base (95% CI) | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline v0 (`vllm`)** | **28.8%** (23/80) | 22.5% | 34.4% | 0.0% | 75.0% | 6.1k | 346.8s | — | — |
| **M1 Hygiene + GEPA (1-shot)** | **53.8%** (43/80) | **27.5%** | 75.0% | **100.0%** | **100.0%** | **4.8k** (-21%) | **306.5s** | **+25.0 pp** `[+13.8, +36.3]` | **`3.6e-5`** |
| **Winning RSI Stack — Rollout 1** | **52.5%** (42/80) | 25.0% | 75.0% | **100.0%** | **100.0%** | 28.5k | 1895.5s | **+23.8 pp** `[+13.8, +33.8]` | **`6.6e-5`** |
| **Winning RSI Stack — Rollout 2** | **53.8%** (43/80) | **27.5%** | 75.0% | **100.0%** | **100.0%** | 28.7k | 1923.1s | **+25.0 pp** `[+13.8, +36.3]` | **`3.6e-5`** |
| **Winning RSI Stack — Rollout 3** | **56.3%** (45/80) | 22.5% | **87.5%** | **100.0%** | **100.0%** | 28.4k | 1886.5s | **+27.5 pp** `[+16.3, +38.8]` | **`2.7e-5`** |
| **Winning RSI Stack (`k=3` Mean ± SD)** | **54.2% ± 1.9%** | **25.0% ± 2.5%** | **79.2% ± 7.2%** | **100.0% ± 0.0%** | **100.0% ± 0.0%** | 28.6k | 1901.7s | **+25.4 pp** | **$< 10^{-4}$** |
| *Majority Vote (2-of-3) / `pass@3` / `pass^3`* | **56.3% / 61.3% / 45.0%** | — | — | — | — | — | — | — | — |

### Core Mechanistic Finding: Verifier-Grounded Search vs. Compute-Accuracy Pareto Knee

![Test-Time Compute vs Accuracy Pareto Frontier](figures/pareto_compute_efficiency.svg)

Our controlled Held-Out comparison reveals a sharp, actionable law for non-backprop RSI on frozen reasoning models:
1. **Serving Hygiene + GEPA Prompt Evolution Dominate Cost-Efficiency:** Fixing temperature (`0.7`), continuous `reasoning_effort` (`0.5`), thinking ceiling (`16,384` tokens), last-block code extraction, `continue_final_message` truncation recovery, and the GUARD-accepted GEPA prompt (`harness/system_prompt.md`) captures **+25.0 pp on Held-Out (`28.8% → 53.8%`) while reducing completion tokens by 21%**.
2. **Test-Time Search (`CoSPlay-MBR`) Compounds Specifically Where Real Verifiers Exist:** On `lcb_v6` (which provides public executable I/O tests), CoSPlay-MBR lifts accuracy further to **79.2% ± 7.2% (peaking at 87.5%, +12.5 pp over 1-shot)**. Without real public tests (`bcb_hard`), LLM-generated spec tests exhibit correlated specification errors, so 1-shot calibrated `M1+GEPA` (`27.5%`) matches 6×-token search (`25.0% ± 2.5%`) at **1/6th the token cost**.
3. **Practical Policy for Production & Private Benchmarks:** Route tasks with executable public/unit verifiers to **CoSPlay-MBR (`m3_cosplay_mbr`)**, and route open-ended verifier-free tasks to **Calibrated 1-Shot GEPA (`m1_hygiene`, `max_tokens=16384`, `T=0.7`, `effort=0.5`)**.

---

## 5. How to Run Your Private Benchmark Suite Tomorrow

1. **Start the fast `vLLM` server on A100 (~1,300 tok/s):**
   ```bash
   bash scripts/start_vllm_server.sh
   ```
   *(Or for Colab Pro L4 24GB `UD-Q4_K_XL` at 20.0 GB VRAM: `bash scripts/start_inkling_server.sh q4 4 65536 dspark`.)*
2. **Fast Pareto-Optimal Mode (recommended default for tasks without public tests, ~4.8k tok/task):**
   ```bash
   python -m benchmarks.run_eval --run-id private_m1_gepa --split heldout --mode m1_hygiene \
     --temperature 0.7 --effort-init 0.5 --max-tokens 16384 --workers 16 --quant-profile vLLM-NVFP4
   ```
3. **Full Search Mode (recommended for tasks with executable public tests, max accuracy):**
   ```bash
   python -m benchmarks.run_eval --run-id private_cosplay_gepa --split heldout --mode m3_cosplay_mbr \
     --temperature 0.7 --effort-init 0.5 --effort-repair 0.7 --effort-ut 0.2 \
     --cosplay-codes 3 --cosplay-tests 3 --max-tokens 16384 --api-probe --workers 16 --quant-profile vLLM-NVFP4
   ```
4. **Verify all unit tests & anti-cheating invariants:**
   ```bash
   pytest -v   # 25/25 passing
   ```

> **Git remote & compute status note:** All work is cleanly committed on local branch `qualia/research-v1` (`working tree clean`; `private_hidden/` and `benchmarks/dev_tests.json` strictly excluded). Pushing to GitHub `origin` returned HTTP 403 because the workspace token is read-only; push from a write-enabled local environment with `git push -u origin qualia/research-v1`. All GPU inference servers (`vLLM`, `llama-server`) and the notebook kernel have been stopped and detached (`0 MiB` VRAM); agents have no tool to delete GPU reservations directly, so A100 node `80e59dfe24fe4e9bb22297721bb92f3c` remains billable until Qualia's 15-minute idle auto-stop or immediate owner removal via **Compute / GPUs → Remove**.

