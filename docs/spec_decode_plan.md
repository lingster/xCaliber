# Speculative decoding plan (verified against installed vLLM 0.19.1 source)

Verified 2026-07-18 from `.venv/.../vllm`: `config/speculative.py`,
`v1/spec_decode/draft_model.py`, `v1/spec_decode/eagle.py`,
`engine/arg_utils.py`. CLI flag is `--speculative-config '<JSON>'`.

Constraints (source-verified):
- Draft vocab must equal target vocab (`verify_equal_vocab_size_if_draft_model`).
- Draft runs on the SAME GPUs as target; `draft_tensor_parallel_size` must
  equal target TP (no cross-GPU draft — user's 2-GPU split idea is not
  supported by vLLM; A/B design instead: spec replica vs plain replica).
- Multimodal target + draft_model → NotImplementedError; Gemma 4 requires
  `--language-model-only`.
- Draft `quant_config` is stripped → unquantized dense draft + quantized MoE
  target is first-class.

## Qwen3-30B W4A16 (target) — no restrictions

```bash
vllm serve RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16 \
  --speculative-config '{"method": "draft_model", "model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 3}'
```
Draft: Qwen3-0.6B (1.5 GB bf16, vocab 151936 exact). Alternate: Qwen3-1.7B
(4.1 GB, higher acceptance). Sweep num_speculative_tokens {3,5} as separate
ledger entries.

## Gemma 4 26B int4 (target) — needs --language-model-only

```bash
vllm serve /tmp/hf-cache/gemma4-26b-int4-routerfix \
  --tokenizer google/gemma-4-26B-A4B-it \
  --language-model-only \
  --speculative-config '{"method": "draft_model", "model": "google/gemma-4-E2B-it", "num_speculative_tokens": 3}'
```
Draft: gemma-4-E2B-it (10.25 GB bf16, vocab 262144 exact; smallest that
exists — poor draft/target size ratio, expect modest gains). gemma-4-12B
excluded (arch not in this vLLM's registry). NVFP4 drafts excluded (Ada).
Zero-VRAM fallback: `{"method": "ngram", "num_speculative_tokens": 5,
"prompt_lookup_max": 5, "prompt_lookup_min": 2}`.

**OUTCOME 2026-07-18: draft_model with E2B FAILS at engine init** —
`AssertionError: All drafting layers should belong to the same kv cache
group`. Gemma-4's hybrid attention (alternating sliding-window/global
layers) splits the drafter's KV cache into multiple groups, which vLLM
0.19.1 draft-model speculation cannot handle. Applies to the whole Gemma-4
family as drafts → the Gemma spec arm uses the ngram config above instead.
(ngram also suits agentic workloads: repeated paths/code favor prompt-lookup
acceptance.)
