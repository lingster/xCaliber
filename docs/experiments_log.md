# xCaliber × WolfBench Experiments Ledger (append-only)

Newest entries at top. Never delete/overwrite a result — corrections are dated
addenda. Protocol: one variable changed per experiment.

## Fixed protocol (2026-07-18)

```text
hardware      2x RTX 6000 Ada (sm_89, 48 GB), driver 590.48.01, CUDA 12.8
serving       vLLM 0.19.1, one replica per GPU (xR64ABS requires TP1/EP1/DP1)
plugin        xcaliber_int4_vllm (xR64ABS), built with XCALIBER_CUDA_ARCHS=89
harness       WolfBench feat/ollama-local-benchmarking branch, --sandbox docker,
              terminus-2 agent via openai/<model> + local api_base
models        A: Intel/gemma-4-26B-A4B-it-int4-AutoRound   (GPTQ sym W4 g128, gelu_tanh)
              B: RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16
                 (compressed-tensors sym W4 g128, actorder=static, silu)
metrics       WolfBench five-metric (solid/worst/avg/best/ceiling) + serving tok/s
storage       HF cache at /tmp/hf-cache (root fs; /home at 95%)
```

Checkpoint-compat verification (2026-07-18, HF configs, no download):
Gemma AutoRound bits=4 g128 sym=true packing=auto_gptq, E=128 H=2816 I=704
top_k=8 → matches XCaliberR64ABSAutoRoundMoE constraints. Qwen W4A16
pack-quantized g128 symmetric actorder=static E=128 H=2048 I=768 top_k=8 →
matches XCaliberR64ABSCompressedTensorsMoE (only group/dynamic actorder
rejected).

---

### E10 — WolfBench sample · Qwen3-30B bf16 (unquantized, stock vLLM) ✅
- Arm: Qwen/Qwen3-30B-A3B-Instruct-2507 bf16, TP2 across BOTH GPUs (61 GB
  does not fit one 48 GB Ada), VLLM_PLUGINS='' (no xCaliber code in path),
  otherwise identical protocol to E7.
- Result: **1/10 (0.100)**, 1 AgentTimeoutError, wall **1h07m59s**.
- vs E7 int4+xR64ABS (2/10, 0 exc, 53m44s): bf16 did NOT outperform int4 on
  accuracy (1-task delta = single-run noise both directions) and was ~26%
  slower despite using 2 GPUs vs int4's 1. Consistent with W4A16 being
  accuracy-neutral here; int4 wins deployment economics decisively
  (half the GPUs, faster wall-clock).
- Confound noted: TP2 all-reduce vs TP1; both arms n=1 — E11/E13 (full-89)
  are the definitive comparison.

### E9 — WolfBench sample · Qwen3-30B + Qwen3-0.6B draft spec ✅ (adopt for speed)
- One variable vs E7: --speculative-config draft_model Qwen/Qwen3-0.6B k=3,
  colocated same GPU (vLLM requirement). GPU1 uncontended both arms.
- Speed: wall **38m45s vs 53m44s baseline = −28% elapsed**, 0 exceptions.
  Draft acceptance 60.7–84.2% across windows, mean acceptance length
  3.43–3.53 (max 4). Throughput windows up to 153 tok/s (vs ~... baseline
  windows not directly comparable; wall-clock is the honest metric here).
- Accuracy: 1/10 vs 2/10 baseline — one-task delta at n=10 with nonzero
  temperature = within single-run noise (spec decode is distribution-
  preserving in expectation; task-level flips expected across seeds).
  NEEDS replicates (3-5 runs/arm) before any accuracy claim either way.
- Outcome: ADOPT for Qwen serving speed; queue replicate runs for the
  five-metric spread + accuracy confirmation.

### E8 — WolfBench sample · Gemma 4 + ngram spec decode ❌ (reject)
- One variable vs E6: --speculative-config ngram k=5 lookup 2-5 (+
  --language-model-only). NOTE: draft_model w/ gemma-4-E2B INFEASIBLE in
  vLLM 0.19.1 — "All drafting layers should belong to the same kv cache
  group" (hybrid sliding/global attention) — applies to entire Gemma-4
  family as drafts; ngram was the fallback arm.
- Accuracy: **2/10 (0.200) — identical to E6 baseline** ✓ (spec decode is
  distribution-preserving; property held).
- Performance: WORSE — 4 AgentTimeoutError (vs 2), wall 1h27m58s (vs
  1h25m29s). vLLM SpecDecoding metrics: avg draft acceptance ~23.5%, mean
  acceptance length 2.18 (windows as low as 0%). At k=5, target verifies 5
  drafted tokens to emit ~1-2 → net slowdown on this agentic workload.
- Outcome: REJECT ngram spec for Gemma at k=5 on contended GPU. Untested:
  smaller k (2-3), quiet-GPU rerun.

### E7 — WolfBench sample · Qwen3-30B W4A16 + xR64ABS baseline ✅
- Protocol: identical to E6 except model + GPU1 (uncontended, util 0.85).
- Result: **2/10 solved (0.200)**, 0 exceptions, wall **53m44s** (vs Gemma
  1h25m + 2 timeouts). Same headline accuracy, cleaner + faster run.
- run: /tmp/wolfbench-runs/t2-ollama-qwen3-30b-w4a16-xr64/. Qwen BASELINE
  arm for spec A/B.

### E6 — WolfBench sample · Gemma 4 26B int4 + xR64ABS baseline ✅
- Protocol: terminal-bench-sample@2.0 (10 tasks), terminus-2, docker sandbox,
  concurrent 4, timeout 3600 s, ctx 16384, --enforce-eager, GPU0 util 0.70.
- Result: **2/10 solved (0.200)**, rewards {1.0×2, 0.0×8}, 2 AgentTimeoutError,
  wall 1h25m29s. run: /tmp/wolfbench-runs/t2-ollama-gemma4-26b-int4-xr64/
  2026-07-18__13-15-26.
- Caveats: single run (no five-metric spread yet — needs replicates); GPU0
  shared with foreign job for part of the run; timeouts may convert to
  solves on a quiet GPU. This is the Gemma BASELINE arm for spec-decode A/B.

### E5 — WolfBench Gemma arm, attempt 1 ❌ (infra) + protocol fix
- Smoke (1 task) passed end-to-end: harness→docker→terminus-2→vLLM chain
  verified (11 chat completions served, 0 trial errors).
- 10-task sample run CRASHED at ~38 min: /home hit 100% — harbor
  materialized ~61 GB of task workspace data under jobs_dir (~6 GB/task;
  conversation logs exonerated: 323 requests ≈ tens of MB). Deleted failed
  run dir + uv cache → 51 G free restored; user's 178 historic runs and our
  smoke untouched.
- PROTOCOL CHANGE (all future runs): --jobs-dir /tmp/wolfbench-runs (root
  fs, 798 G). Added --sample mode to wolfbench-ollama.py (10-task dataset)
  for per-arm tractability. Rerun in flight.
- Serving observation during run: ~52-54 tok/s aggregate on Gemma int4 under
  GPU contention (foreign job at 99% util) — contended-regime number, not a
  clean baseline.

### E4 — Gemma 4 26B int4 root cause + fix ✅ (repro round 2)
- Verdict: NOT an xCaliber bug. vLLM 0.19.1 gptq_marlin.create_weights sizes
  scale/qzero rows with FLOOR(K/group): down_proj K=2112 g=128 → 16 rows
  allocated, checkpoint carries CEIL=17 (real tail group), ConchLinearKernel
  indexes ceil → 1-row OOB read every dense down_proj forward. Sanitizer:
  "Invalid __global__ read of size 2 … 521 bytes after allocation of 90,112
  bytes" (= exactly 16×2816×2) at conch gemm.py:359, 6178 errors → same
  async illegal-access signature as production. Caching allocator masked it
  as silent NaN corruption (the gibberish).
- xCaliber _C.forward exonerated at production scale: N=8192 identical-row
  routing (live=NS), real layer-0 weights + real per_expert_scale — clean,
  sanitizer 0 errors, bit-identical across iters.
- Fix: plugin.py register() now wraps GPTQMarlinLinearMethod.create_weights,
  re-allocating scales/qzeros to ceil rows when K % group != 0 (no-op for
  Marlin-eligible shapes → Qwen path untouched). Editable install → no
  rebuild.
- Verified: server up (util 0.70, shared GPU0), chat probes correct (Paris /
  56 / Jupiter / valid code), haiku coherent. Raw non-chat greedy prompts
  show it-model repetition loops — format artifact, also present on many
  instruct models; not a numerics signal.
- Upstreamable: (a) vLLM floor-vs-ceil allocation bug + silent truncating
  load, (b) conch could bounds-check. Fork TODO: plugin self-logging handler
  (vLLM swallows external-namespace logs).

### E2 — Qwen3-30B W4A16 · xR64ABS on vs off (sm_89, GPU0) ✅
- Question: does the xCaliber INT4 MoE kernel work + win on Ada?
- One variable: VLLM_PLUGINS=xcaliber_xr64_abs vs '' (same model, greedy,
  8 prompts × 128 tok, enforce_eager, in-proc engine, util 0.80).
- Result: plugin ON = coherent, "xR64ABS compressed-tensors active E=128
  H=2048 I=768 swiglu actorder=static", **245.0 tok/s**. Stock = coherent,
  **190.1 tok/s**. Δ = **+28.9%**.
- Caveats: single run, small batch, no CUDA graphs on either arm; treat as
  smoke-level baseline, not the WolfBench protocol number.
- Outcome: kernel validated on sm_89 → proceed to serving + WolfBench.

### E3 — Gemma 4 26B AutoRound · isolation matrix ❌ (kernel bug found)
- Stock vLLM (no plugin): CRASH pre-generation — moe_wna16 asserts
  "Only SiLU activation is supported" → stock vLLM cannot serve Gemma-4
  W4A16 AT ALL; xCaliber is the only path.
- Plugin: registers, repack + shape validation pass (E=128 H=2816 I=704
  S2_groups=6 gelu_tanh), then ILLEGAL MEMORY ACCESS in first forward
  (profile_run). Earlier server garbage = same fault, nondeterministic.
- Hypotheses (Gemma-only inputs): (1) FF2 tail scale group — I=704 % 128
  = 64, Qwen I=768 never exercises tail; (2) gelu_tanh branch (Qwen used
  swiglu); (3) per_expert_scale binding.
- NEXT: standalone _C.forward factorized repro {shape × activation} +
  compute-sanitizer.
- ADDENDUM (07-18, repro round 1): 6-case matrix {H,I}×{gelu,silu} at T=8,
  random weights — ALL PASS, sanitizer 0 errors on control + Gemma case.
  Kernel indexing/math exonerated at small scale (matches full static review
  of FF1/FF2/preamble/router/repack/bridge: no OOB found at Gemma dims).
  Revised suspects: (1) ConchLinearKernel — Gemma-ONLY dense path, K=2112 =
  16.5 groups of 128 (Qwen dense uses Marlin; Conch never tested);
  (2) production-scale conditions: N≈max_batch identical rows → all tokens
  to same 8 experts, live=NS, real weights + real per_expert_scale.

### E1 — Gemma 4 26B AutoRound bring-up on sm_89 ⏳ (setup log)
- 07:29 launch failed: no WNA16 kernel for dense K=2112 (Marlin needs K%128;
  Machete/Cutlass need sm_90). Fix: conch-triton-kernels==1.3 → ConchLinearKernel.
- 07:31 failed: KeyError router.proj.qweight — Intel AutoRound quantized the
  router; vLLM Gemma4 expects bf16 router. Fix: offline dequant of 30 router
  modules (GPTQ z-1 convention verified: qzeros nibbles=7 → w = s·(q−8)) →
  /tmp/hf-cache/gemma4-26b-int4-routerfix.
- 07:34 server up (quantization=inc — vLLM 0.19.1 routes AutoRound via
  INCConfig; plugin patches INCConfig.apply_gptq_quant_layer). BUT greedy
  completion is gibberish. Plugin verified loading in isolation; server log
  silence explained: vLLM drops external-namespace logger output (AA2 notebook
  patched a handler for this exact reason).
- NEXT: isolation matrix on GPU0 — stock-INC vs plugin (Gemma), plugin
  (Qwen compressed-tensors) — to localize gibberish to xR64 kernel vs
  upstream (Conch/router-fix/INC loader).

<!-- entries go above this line, newest first -->
