# weightless-rsi

Training-free recursive self-improvement for **frozen** open-weight reasoning models. No backprop, no LoRAs, no weight edits. The model stays fixed, and everything around it evolves inside a closed loop that can't touch its own grader: the harness, prompts, skills, failure memory, and test-time search.

This repo has the full stack, the 124-task benchmark builder, evolution ledgers, figure scripts, and the paper:
**Training-Free Recursive Self-Improvement for Frozen Reasoning Models: Operating Laws for Harnesses, Verifiers, and Test-Time Search** (`paper/`).

---

## Results

80 isolated held-out tasks (mostly BigCodeBench-Hard v0.1.4 and LiveCodeBench v6), graded in a sandbox that never shows the solver a held-out test or traceback.

| Model | Condition | Held-out pass rate | Tokens/task |
|---|---|---|---|
| Inkling-2-Mini | Baseline v0 | 28.8% | 6.1k |
| Inkling-2-Mini | Tuned serving (M1) | 50.0% ± 1.3 (k=3) | 5.6k |
| Inkling-2-Mini | + compact evolved prompt (1-shot) | 53.8% | 4.8k |
| Inkling-2-Mini | + Smart Hybrid Routing | 54.6% ± 3.1 (k=3), 57.5% peak | 21.1k |
| Inkling-2-Mini | Naive Best-of-4 (matched compute) | 54.2% ± 1.9 (k=3) | 22.7k |
| Qwen4-35B-A3B-FP8 | Baseline v0 | 27.5% | 6.1k |
| Qwen4-35B-A3B-FP8 | Inkling prompt, zero-shot (1-shot) | 42.5% | 8.3k |
| Qwen4-35B-A3B-FP8 | Native 5-iter RSI + Smart Hybrid | 53.8% | 27.6k |

What we found:

- **Fix serving before anything else.** Temperature, reasoning effort, a 16k thinking cap, last-block code extraction, and truncation recovery account for most of the gain. They also remove nearly all syntax, empty-output, and import failures.
- **Search only helps when real tests exist.** On LiveCodeBench (public tests) search pushes Inkling from 34% to 79%. On BigCodeBench-Hard (no public tests) every method stays around 25–32%, because the model's own unit tests repeat its own misreadings of the spec.
- **Plain Best-of-N is most of the search gain.** With public-test filtering, Best-of-4 matches Smart Hybrid within noise. Smart Hybrid is a bit cheaper and more stable, not much more accurate.
- **Prompt evolution overfits small dev sets.** 20 rounds of GEPA on 44 dev tasks climbed from 45.5% to 56.8% on dev but dropped held-out to 47.9%, below the un-evolved prompt. The early-stopped 2,145-char prompt from iteration 2 generalizes best.
- **Too many skills hurt.** Injecting 2 skills plus global API probes cost ~4.5 pp on dev. Use top-1 retrieval, and only probe APIs on multi-library tasks.
- **Compact prompts transfer.** The Inkling-evolved prompt works zero-shot on a 4-bit GGUF (+29.5 pp dev, 0 regressions) and on Qwen4 (+8.8 pp held-out, 20% fewer tokens).

All three H100 follow-up campaigns ran in about 4.5 hours on one H100 80GB (about $23 total).

---

## How it works

Eight layers around a frozen model:

1. **Verification and containment** (`modal_verifier/`, `core/policy.py`): path and AST audits on every mutation, network-disabled CPU sandboxes, a private held-out volume, and HMAC-SHA256 signed verdicts.
2. **Skills and staleness checks** (`skills/`, `core/preflight.py`): `SKILL.md` bundles gated by zero-LLM M0 pre-flight probes, so stale skills never reach the prompt.
3. **Replay** (`core/dream_replay.py`, `kaggle/`): Dream-RSI replays `ledger/tree.jsonl` offline to tune search parameters with no extra LLM calls.
4. **Self-modifying harness** (`harness/`, `core/git_ops.py`, `core/debugger.py`): AHE trace distillation, file-level git rollback, and a deduplicated `rejection_ledger.jsonl`.
5. **Reflective prompts and skill compiler** (`core/gepa.py`, `core/skill_compiler.py`): GEPA Pareto prompt evolution and SIM root-cause lessons.
6. **Search and routing** (`core/search_router.py`): CoSPlay code/unit-test self-play with MBR consensus. Smart Hybrid Routing runs search only when a task has public tests.
7. **Serving control and steering** (`core/llm_client.py`, `core/steering.py`): decoding calibration, reasoning-effort control, prefill recovery, and ASA/GCAD steering operators.
8. **Meta-evolution** (`core/meta_evox.py`, `harness/search_strategy.py`): EvoX detects stagnation and hot-swaps the parent-selection strategy without resetting the archive.

A candidate edit is only promoted if it passes the GUARD Soft-HURT gate: no category on dev drops more than 5 pp, and the regret-adjusted gain is positive. Rejected edits are rolled back and fingerprinted so the loop doesn't propose them again.

### What the loop can and can't touch

| Mutable (allowlisted in `config/mutable_paths.yaml`) | Immutable |
|---|---|
| `harness/system_prompt.md` | `core/**` |
| `harness/search_strategy.py` | `benchmarks/evaluator.py` |
| `skills/<id>/SKILL.md`, `skills/<id>/profile.json` | `modal_verifier/**` |
| `skills/sim_lessons_<campaign>.json` | `config/**`, all benchmark definitions |

Held-out tests live only in the git-ignored `private_hidden/`. The evaluator strips all diagnostics when `split="heldout"`, and every prompt, lesson, skill, and hyperparameter comes from dev traces only.

---

## Setup

```bash
pip install -e ".[dev]"
pytest -v          # 27 checks: AST policy, M0 preflight, GUARD rollback, EvoX, replay, held-out stripping, HMAC, routing
```

### Private held-out suite

```bash
cp -r private_hidden_template private_hidden   # git-ignored, never commit it
```

Fill in or expand your held-out tests there. To rebuild the 124-task benchmark, run `benchmarks/build_suite.py`.

---

## Running it

### H100 / A100 with vLLM (main paper runs)

```bash
bash scripts/start_vllm_server.sh
bash scripts/run_exp1_exp2_h100_fast.sh   # 20-iter pure RSI, k=3 held-out confirmations, matched-compute Best-of-4 (Inkling-2-Mini)
bash scripts/run_exp3_qwen4_h100.sh       # all six Qwen4-35B-A3B-FP8 stages
```

| Model | Engine | Hardware | Workers | VRAM | Aggregate tok/s |
|---|---|---|---|---|---|
| Inkling-2-Mini | llama.cpp UD-Q4_K_XL + Q8 KV | L4 profile (DSpark) | 4 | 20.0 GB | 104.8 |
| Inkling-2-Mini | vLLM 0.35.0 NVFP4/MXFP8 | A100 (DSpark-7) | 16 | 28.4 GB | 1,344.5 |
| Inkling-2-Mini | vLLM 0.35.0 NVFP4/MXFP8 | H100 (DSpark-7) | 24 | 30.1 GB | 2,451.7 |
| Qwen4-35B-A3B | vLLM FP8 + NVFP4 KV + FlashInfer | H100 (MTP-3) | 24 | 70.2 GB | 2,554–2,860 |

If Docker is blocked on your H100 host (overlay2 `security.capability` xattrs), extract the Day-0 abi3 `Qwen4MoeForConditionalGeneration` and FlashInfer SM90a kernels into a plain Python env instead. That's how the Qwen4 runs were done.

### Modal hidden verifier

```bash
pip install -e ".[modal]"
modal setup

modal secret create funsy-rsi-secrets \
  VERIFIER_API_KEY="<strong-random-bearer-token>" \
  VERIFIER_HMAC_SECRET="<strong-random-hmac-secret>"

python -m modal_verifier.upload_hidden_suite --hidden-dir private_hidden --manifest tasks/public_dev/manifest.json
modal deploy modal_verifier/app.py
```

Save the printed ASGI URL as `MODAL_VERIFIER_URL`. `modal_verifier/app.py` enforces spend circuit breakers ($1.00/day, $25.00 total).

### Colab Pro (L4, 4-bit)

Open `colab/run_online_loop.ipynb` on an **L4 (24 GB)** runtime and add these Colab Secrets: `GITHUB_PAT`, `GITHUB_REPO_URL`, `MODAL_VERIFIER_URL`, `VERIFIER_API_KEY`, `VERIFIER_HMAC_SECRET`. Then run the cells.

The notebook downloads Unsloth's prebuilt `llama.cpp` CUDA binary (`b12823-mix-034de92`) and serves `Inkling-2-Mini-UD-Q4_K_XL.gguf` with the `dspark-Inkling-2-Mini-Q8_0.gguf` drafter and a `q8_0` KV cache.

Use the `cuda12-portable` build. `cuda13-portable` is missing `libcudart.so.13` and silently falls back to CPU.

### Kaggle (2× T4) batch regression

Serve the near-lossless `UD-Q8_K_XL` GGUF (~22.9 GB) split across both cards:

```bash
llama-server -hf unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL --tensor-split 0.5,0.5 --ctx-size 16384 --n-gpu-layers 99 --port 8000
python -m kaggle.batch_eval_consolidate
```

This runs k=3 rollouts on dev and held-out, flags or retires skills that keep failing pre-flight (`staleness_failures >= 3`), and writes a report to `ledger/reports/`.

---

## Practical playbook

If you want to improve a frozen coding model without fine-tuning:

1. Fix serving first: T ≈ 0.7, calibrated reasoning effort, 16k thinking cap, last-valid-block parsing, truncation prefill recovery.
2. Evolve prompts and skills compactly and stop early, with per-category regret gating (τ ≤ 0.05) and a rejection ledger.
3. Run multi-sample search only on tasks with executable public tests.
4. Inject at most one M0-verified skill, and probe library APIs only on multi-library tasks.

## Limitations

- 44 dev tasks is small. Prompt evolution starts overfitting after about 2–4 iterations.
- Nothing here breaks the ~28–32% ceiling on verifier-free BigCodeBench-Hard. That likely needs external tools (fuzzers, type/contract checkers, doc lookup), not more self-generated tests.
- Qwen4 held-out stages ran at k=1. The 20 GB L4 profile was checked for weights, KV settings, and peak VRAM on an A100, not on a physical L4.
- The containment here stops benchmark reward hacking. Self-modifying agents outside a benchmark need OS-level sandboxing.

## Citation

```bibtex
@misc{karthick2026weightlessrsi,
  title  = {Training-Free Recursive Self-Improvement for Frozen Reasoning Models: Operating Laws for Harnesses, Verifiers, and Test-Time Search},
  author = {Karthick, Nivin},
  year   = {2026},
  url    = {https://github.com/so-nerdyy/weightless-rsi}
}
```
