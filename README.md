# funsy-rsi (v1 Closed-Loop Non-Backprop RSI Stack)

A lean, zero-backpropagation recursive self-improvement stack built for **frozen open-weight models** (default: `thinkingmachines/Inkling-2-Mini`) across **Colab Pro**, **Modal** (CPU-only disposable sandboxes + isolated hidden verifier, capped within your \$30 credits), and **Kaggle GPUs** (45 hrs/wk batch regression & skill consolidation).

## 4-Layer Architecture

1. **Self-Modifying Harness + Git Rollback — AHE (`arXiv:2604.25850`)**: Modular file-mounted components (`harness/`), trace distillation (`ledger/traces/`), falsifiable `ChangeManifest`s (`ledger/manifests/`), file-level `git` rollback, and a deduplicated `ledger/rejection_ledger.jsonl`.
2. **Evolving `SKILL.md` + Staleness Checks — Stale Skills (`arXiv:2611.22525`)**: `skills/<id>/{SKILL.md, profile.json}` gated by zero-LLM `M_0` pre-flight probes (`core/preflight.py`) before prompt injection.
3. **Deterministic Sandbox + Regression Gate — Tether (`arXiv:2611.25599`) on Modal**: Static path/AST audits (`core/policy.py`) + network-disabled Modal CPU containers (`modal_verifier/app.py`) + private held-out Volume with HMAC-SHA256 signed verdicts.
4. **Automated Experiment Loop — AIDE² (`arXiv:2609.26457`)**: Outer UCB tree search (`core/loop.py`, `ledger/tree.jsonl`) promoting solely on non-regressing held-out grades.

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

Open [colab/run_online_loop.ipynb](colab/run_online_loop.ipynb) in Colab Pro, add your Colab Secrets (`GITHUB_PAT`, `GITHUB_REPO_URL`, `MODAL_VERIFIER_URL`, `VERIFIER_API_KEY`, `VERIFIER_HMAC_SECRET`), and run the cells.

- **L4 (24GB, default):** Cell 2A launches vLLM on the native NVFP4/MXFP8 checkpoint with FP8 KV cache (`--kv-cache-dtype fp8`), embedding offload (`--cpu-offload-params embed_tokens`), and DSpark speculative decoding so 32K context fits cleanly while saving compute units.
- **A100 / H100 (40GB–80GB):** Use the command in Cell 2B (drops `--cpu-offload-params embed_tokens`).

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
