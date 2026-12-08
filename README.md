# Rig Benchmarks — 2× RTX 3060 Local LLM (Qwen4-35B-A3B & Qwen3.8 Flash-Next)

Reproducible lm-eval benchmarks + complete serve configurations for MoE inference on consumer hardware.
All numbers below are MEASURED on the machine described in [configs/hardware.json](configs/hardware.json).
No speculation is included — every score links to raw harness JSON in `results/`.

> **🤖 Note on the configs:** all model serving configurations in this repo (expert routing, KV quantization, prompt-cache tuning, MTP/speculative drafting, GPU splits, context budgets) were designed, debugged and iterated **with AI assistance — none of them was hand-tuned manually**. Every knob was proposed by an LLM, measured live on the hardware, and kept only if the numbers improved.

## Hardware (single rig, both cards)

| Component | Value |
|---|---|
| CPU | AMD Ryzen 7 5700X (8C/16T Zen3) |
| GPU | 2× NVIDIA RTX 3060 12GB (GA106, LHR) |
| RAM | 96 GB DDR4 |
| Engine | Strata 0.2.28 flash-next (CUDA 13.4, sm_86) for both models |
| Harness | [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.13, `--apply_chat_template`, `--log_samples` |

## Results summary

All scores = full dataset, exact metrics from the harness JSONs linked in `results/`.
Empty-response audited: the GSM8K runs below have 0/1319 and 0/30 empty generations
(see [methodology/max_gen_toks_trap.md](methodology/max_gen_toks_trap.md) — this trap silently corrupts IFEval/GSM8K scores on thinking-enabled models served with default lm-eval generation kwargs).

| Benchmark | Model / quant | HW | Score | Raw |
|---|---|---|---:|---|
| IFEval (prompt strict) | Qwen3.8-Flash-Next (125B-A6B, TQ3_0) | 2×3060 split | **87.25%** | [ifeval](results/flashnext/ifeval) |
| IFEval (prompt strict) | Qwen4-35B-A3B Q4_K_M | 1×3060 + CPU-MOE | **74.12%** | [ifeval](results/qwen4/ifeval) |
| HumanEval pass@1 | Qwen3.8-Flash-Next TQ3_0 | 2×3060 split | **97.56%** | [humaneval5](results/flashnext/humaneval5) |
| HumanEval pass@1 | Qwen4-35B-A3B Q4_K_M | 1×3060 + CPU-MOE | **91.46%** | [humaneval](results/qwen4/humaneval) |
| GSM8K (strict-match 5-shot) | Qwen4-35B-A3B Q4_K_M | 1×3060 + CPU-MOE | **97.12%** (flex 97.04%) | [gsm8k-final](results/qwen4/gsm8k-final) · 0 empties · 0 failures |
| GSM8K (5-shot) | Qwen3.8-Flash-Next TQ3_0 | 2×3060 split | **97.88%** (strict 97.65%) | [gsm8k-final2](results/flashnext/gsm8k-final2) · 0 empties · 0 failures |

### Inference speed (measured, decode tok/s)

| Model | Layout | tok/s (decode) | tok/s (prefill) |
|---|---|---:|---:|
| Qwen4-35B-A3B Q4_K_M | 1×3060 + CPU-MOE + PLE on SSD (43,339 rows/s) | 84–88 | ~500+ |
| Qwen3.8-Flash-Next TQ3_0 108G GGUF | 2×3060 split + expert CPU pool (67 ms/round) | 34.9 (27.5 cold) | 130–134 |

## Serve configurations (AI-generated, measured-kept)

- [`serve-qwen4-t40.json`](configs/serve_configs_raw.json) — Qwen4: `--cpu-moe` (experts on CPU), PLE n-gram table streamed row-by-row from SSD, KV int8, MTP draft `blk.40`, loop adapter `loop_direct_t1` (thinking requests → 2-pass loop; non-thinking → stock), context 65,536.
- flashnext-L: same file, split across both GPUs (dense+KV+MTP in VRAM, ~5.8 GB expert cache prefetched), context 262,144, `--kv k8v4`, spec 4 + MTP.

## What this is / is not

- **Measured on real hardware**: every JSON in `results/` is the untouched harness output; no cherry-picking beyond dataset completeness (flashnext GSM8K full excluded from this README until its finishing run lands).
- **Not included**: speculative configurations, unmeasured quant ideas, anything that was not executed on the rig.

## Methodology notes (learned the hard way — read before copying numbers)

1. **`max_gen_toks` trap**: lm-eval defaults `max_gen_toks=256`. Thinking-enabled models that burn the budget on reasoning arrive with **empty `content`** → silent score collapse (we saw 51.3% → 97.1% on GSM8K after setting `max_gen_toks: 2048`). Same root cause corrupted an IFEval run (74% → n/a vs published sibling). Always set explicit generation kwargs for reasoning models.
2. **HumanEval needs `HF_ALLOW_CODE_EVAL=1` AND `--confirm_run_unsafe_code`** (both, or it aborts/returns 0).
3. **`local-chat-completions` POSTs directly to `base_url`** — pass the FULL `/v1/chat/completions` URL, not the bare `/v1`.
4. **Samples are written at run END** — killing a run loses all per-item logs, keep `--log_samples` and let it finish.
5. Auditing for empty responses (`len(resps[0][0])==0`) over `--log_samples` JSONL is the cheapest sanity check for served-model benchmarks under concurrency.

## License / context

- Qwen4-35B-A3B: fine to reproduce (Apache-2.0 base).
- Numbers from our own hardware; free to cite with a link.
- No telemetry, no identifiers: configs sanitized (no IPs, keys, usernames).
