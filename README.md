# funsy-rsi (v1 Closed-Loop Non-Backprop RSI Stack)

A lean, zero-backpropagation recursive self-improvement stack built for **frozen open-weight models** (default: `thinkingmachines/Inkling-2-Mini`) across **Colab Pro**, **Modal** (CPU-only disposable sandboxes + isolated hidden verifier, capped within your \$30 credits), and **Kaggle GPUs** (45 hrs/wk batch regression & skill consolidation).

## 8-Layer Architecture

1. **Verification & Containment (`modal_verifier/`, `core/policy.py`)**: Tether-style path/AST audits + network-disabled Modal CPU sandboxes + private held-out Volume with HMAC-SHA256 signed verdicts.
2. **Evolving Skills & Staleness Checks (`skills/`, `core/preflight.py`)**: `SKILL.md` bundles gated by zero-LLM `M_0` pre-flight probes before prompt injection.
3. **Research & Replay (`core/dream_replay.py`, `kaggle/`)**: Dream-RSI offline replay over `ledger/tree.jsonl` to tune search parameters without extra LLM calls.
4. **Self-Modifying Harness (`harness/`, `core/git_ops.py`, `core/debugger.py`)**: AHE trace distillation, falsifiable `ChangeManifest`s, file-level git rollback, and deduplicated `rejection_ledger.jsonl`.
5. **Reflective Prompts & Skill Compiler (`core/gepa.py`, `core/skill_compiler.py`)**: GEPA Pareto prompt evolution and repair-first/rebuild-fallback skill maintenance.
6. **Search & Routing (`core/search_router.py`)**: Complexity router + CoSPlay test-time code/unit-test self-play with consensus tiebreaking.
7. **Steering & Serving Control (`core/steering.py`, `core/llm_client.py`)**: ASA orthogonalization + signed abstention gates, GCAD attention-delta gating, and `llama-server` JSON grammar/slot caching.
8. **Meta-Improvement (`core/meta_evox.py`, `harness/search_strategy.py`)**: EvoX stagnation detection and hot-swapping across search strategies without resetting the archive.

---

## 1. Local Setup & Verification

```bash
pip install -e ".[dev]"
pytest -v
```

---

## 2. Isolate & Deploy the Modal Hidden Verifier

1. Copy `private_hidden_template/` into `private_hidden/` (`.gitignore`'d — **never** commit `private_hidden/` to git) and customize/expand your private held-out tests:
   ```bash
   cp -r private_hidden_template private_hidden
   ```
2. Install Modal (`pip install -e ".[modal]"`) and authenticate (`modal setup`).
3. Create the Modal secret with your bearer key and HMAC signing secret:
   ```bash
   modal secret create funsy-rsi-secrets \
     VERIFIER_API_KEY="<strong-random-bearer-token>" \
     VERIFIER_HMAC_SECRET="<strong-random-hmac-secret>"
   ```
4. Upload `private_hidden/` to the Modal Volume and deploy the CPU-only verifier:
   ```bash
   python -m modal_verifier.upload_hidden_suite --hidden-dir private_hidden --manifest tasks/public_dev/manifest.json
   modal deploy modal_verifier/app.py
   ```
   Save the printed ASGI URL as `MODAL_VERIFIER_URL`. Daily (\$1.00/day) and total (\$25.00) circuit breakers are enforced in `modal_verifier/app.py`.

---

## 3. Colab Pro Online Loop (`thinkingmachines/Inkling-2-Mini`)

Open [colab/run_online_loop.ipynb](colab/run_online_loop.ipynb) in Colab Pro with an **L4 (24GB)** runtime, add your Colab Secrets (`GITHUB_PAT`, `GITHUB_REPO_URL`, `MODAL_VERIFIER_URL`, `VERIFIER_API_KEY`, `VERIFIER_HMAC_SECRET`), and run the cells.

It downloads Unsloth's prebuilt `llama.cpp` (`b12823-mix-034de92`) CUDA binary and serves `Inkling-2-Mini-UD-Q4_K_XL.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf` with `q8_0` KV cache (~17.8 GB VRAM, ~49–57 tok/s).

---

## 4. Kaggle Batch Regression & Offline Consolidation

On Kaggle (T4 × 2, 32GB total VRAM), serve the near-lossless **`UD-Q8_K_XL` GGUF (~22.87 GB)** split across both cards on port `8000`:

```bash
llama-server -hf unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL --tensor-split 0.5,0.5 --ctx-size 16384 --n-gpu-layers 99 --port 8000
```

Then run the batch regression and skill-consolidation job:

```bash
python -m kaggle.batch_eval_consolidate
```

This runs `k=3` rollouts across the dev and held-out suites, flags or retires persistently stale skills (`staleness_failures >= 3`), and saves a report under `ledger/reports/`.
