# The `max_gen_toks` trap (thinking models + lm-eval defaults)

**Symptoms**: an lm-eval run against a served thinking model (Qwen4, Qwen3.8-Flash-Next,
any model whose chat template triggers reasoning) returns suspiciously low scores with
no visible error. Sampling logs show some rows with `resps[0][0] == ""`.

**Root cause**: lm-eval's task YAMLs do not always set `max_gen_toks`. The harness default
is **256 tokens**. The thinking phase alone consumes up to 768 tokens in our serve configs
(reasoning budget), so the model spends the entire generation window reasoning and the
final answer never reaches `content`. With 5-shot prompts and concurrency, this silently
drops a large share of responses to empty strings.

**Measured impact on GSM8K** (Qwen4-35B-A3B Q4_K_M, 1× RTX 3060 + CPU-MOE):

| Run | `max_gen_toks` | exact_match (flex) | empty responses |
|---|---|---:|---:|
| Round 1 (default kwargs) | 256 (default) | 51.33% | ~1,300 raw resp rows truncated/empty |
| Round 2 (`max_gen_toks: 2048`) | 2048 | **97.04%** | **0** |

Same-family effect on HumanEval: the `humaneval` task ships stop-words
(`"\ndef"`, `"\nclass"`, …) intended for completion-style prompting. In chat
template mode the model begins its answer with `\n```python` and the stop token hits
immediately → 0/164 without a filter fix, sane pass@1 with it.

**Fixes applied in this repo**:
- `tasks/gsm8k/gsm8k.yaml`: added `generation_kwargs.max_gen_toks: 2048`
- `tasks/humaneval/utils.py`: fence-aware extraction (`_strip_fences`) so the
  prompt-pasted prediction uses the code body between ``` fences
- probe-before-full protocol: `--limit 30` run, audit sample JSONL for
  `len(resps)==0`, only then launch the full set

**Rule of thumb**: for any served thinking model, explicitly set
`max_gen_toks` ≥ thinking budget + max answer length, then audit empties
on a 30-prompt probe before trusting any number.
