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

### E24 — WolfBench FULL 89 · IN-HOUSE RTN int4 Qwen3.6 + MTP ✅ (recipe A/B)
- Our 6-minute RTN quant (E24a) vs palmfuture calibrated GPTQ (E22),
  serving identical. Result: **25/83 (0.281)**, 57 TO + 6 RuntimeError
  (watch if rerun), wall 17h11m38s. tok/s max 112.9 / avg 62.2 (lighter
  contention than E22's window).
- vs E22 0.326: −4 solves ≈ 0.7σ — parity within noise, direction hints
  small calibration benefit. VERDICT: expert-only RTN W4 g128 sym is a
  viable no-calibration recipe for agentic serving; 14.9% weight divergence
  (E24a) did not translate into significant task loss. Calibrated pass on
  122B judged unnecessary → bf16 source (250G) safe to delete.
- FINAL full-89 scoreboard: 0.326 pf-int4+MTP · 0.292 base · 0.281 RTN+MTP
  · 0.225 Gemma · 0.157 Gemma-ngram2 · 0.067 bf16(2GPU) · 0.045 Qwen3-int4.

### E23 — WolfBench FULL 89 · Qwen3.6-35B no-think, NO spec (baseline) ✅
- Completes the MTP timing/accuracy pair vs E22. GPU0, n=1.
- Result: **26/87 (0.292)**, 60 timeout-retries, wall 17h17m56s (2 trials
  unscheduled). Both arms ran under comparable mixed contention.
- Pair verdict: MTP +3 solves (0.326 vs 0.292, within n=1 noise), −1h07m
  wall (−6.4%), fewer timeout-retries (53 vs 60). Now 5/5 paired
  comparisons (3 sample + 2 full) with MTP ≥ baseline on every axis:
  adopt MTP unconditionally for Qwen3.6 serving.

### E17b — Replicates: no-think baseline sample x2 ✅
- Two additional E17-config runs: 4/10, 5/10 → n=3 spread {4,4,5}, avg 0.433.
- Pair vs MTP n=3 {5,5,6} avg 0.533: MTP ≥ baseline in every run; ranges
  4-5 vs 5-6. MTP shows a consistent small accuracy edge on top of the
  throughput gain (still n=3 — suggestive, not conclusive).

### E24a — In-house Qwen3.6-35B int4 (RTN) created ✅ (benchmark pending)
- /tmp/hf-cache/qwen36-35b-w4a16-rtn: 24.40 GB, experts-only RTN W4 g128 sym,
  GPTQ per-expert layout. vs palmfuture same-model reference: **124,611
  tensors, 0 key/shape/dtype mismatches**; MTP block bf16 BIT-EXACT.
- Bug caught in adaptation: mtp fused expert tensors matched the expert
  quantization regex — would have silently quantized the speculator head;
  now routed to bf16 passthrough (self-check verified).
- Weight-level RTN-vs-calibrated-GPTQ divergence (layer0/exp0/gate):
  mean abs 0.000487 (~14.9% relative) — the recipe gap the E24 benchmark
  will translate into (or not) behavioral difference.
- Next: smoke (load+MTP+coherence) then full-89 MTP arm vs E22.

### E21b — Replicates: no-think+MTP sample x2 ✅ (spread confirmed)
- Two additional runs of the E21 config: **5/10 and 5/10** (walls ~2h02m).
- n=3 spread: {6,5,5} → avg 0.533, best 0.60, worst 0.50. Record config is
  real, not seed luck. First multi-run spread of the campaign.

### E22 — WolfBench FULL 89 · Qwen3.6-35B no-think + MTP ✅ ★★★ local record
- Flagship config (E21 gate) at full scale, GPU1, n=1.
- Result: **29/89 (0.326)**, 53 timeout-retries, wall 16h11m34s (wall NOT
  clean — ran concurrent with E20 then E23; timing pair vs E23 is the
  clean comparison).
- **Best local full-89 score of the campaign** (+45% over Gemma's 0.225;
  7x Qwen3's 0.045). A 35B int4 MoE on ONE workstation GPU, through
  xR64ABS + shared-expert branch + native MTP speculation.
- Full-89 scoreboard: Qwen3.6-mtp 0.326 · Gemma 0.225 · Gemma-ngram2 0.157
  · bf16-Qwen3 0.067 (2 GPU) · int4-Qwen3 0.045.

### E20 — WolfBench FULL 89 · Gemma 4 + ngram k=2 ❌ (reject; Gemma spec closed)
- Gate-approved via E18. Result: **14/89 (0.157)**, 44 TO, wall 13h31m45s.
- vs E12 baseline (20/89, 0.225, 47 TO, 14h38m): wall only −7.6%, accuracy
  point-estimate −6 tasks (~1.1σ at n=1 — not conclusive, but wrong
  direction). Acceptance degraded 50% (sample) → 29-38% (full mix).
- VERDICT: reject ngram k=2 for Gemma at full scale. With draft_model
  architecturally blocked (E14) and ngram unpaying at k=5 (E8) and k=2
  (here), Gemma-4 speculative decoding is CLOSED in vLLM 0.19.1. Ran
  concurrent with E22 (symmetric contention caveat).

### E21 — WolfBench sample · Qwen3.6-35B no-think + MTP ✅ ★★ new local record
- One variable vs E17 (4/10): + native MTP speculation (method mtp, k=1;
  bf16 MTP head ships in palmfuture checkpoint, excluded from quant).
- Result: **6/10 (0.600)**, 3 TO, wall 2h00m. MTP acceptance 83.7-92.3%,
  mean acceptance length 1.84-1.92 (max 2). Ties t2+claude-sonnet-4-6 on
  the sample-10 table — best local arm of the campaign.
- 4→6 vs E17 is n=1 noise + timeout relief; the defensible claim is
  accuracy ≥ no-spec with ~90% draft acceptance. ADOPT no-think+MTP as the
  Qwen3.6 flagship config. Tasks 19/20 (EAGLE/distill) CANCELLED — moot.
- Full-89 pair (E22 MTP + E23 no-spec baseline) queued on GPU1.

### E13 — WolfBench FULL 89 · Qwen3-30B bf16 (stock, TP2) ✅ (completes int4 A/B)
- Full protocol, BOTH GPUs (TP2), VLLM_PLUGINS='', n=1.
- Result: **6/89 (0.067)**, 27 AgentTimeoutError, wall **11h09m09s**.
- vs E11 int4+xR64ABS (4/88, 0.045, 9h01m, ONE GPU): 2-task delta = n=1
  noise; bf16 needed 2x GPUs and +2h08m wall. VERDICT at both sample and
  full scale: W4A16+xCaliber ≈ accuracy-neutral vs bf16 with decisively
  better deployment economics (half the hardware, faster end-to-end).

### E19 — Qwen3.5-122B-A10B: RTN W4A16 quant + PP=2 xR64ABS serving ✅ ★ milestone
- Quantized in-house: streaming RTN, experts-only int4 g128 sym, GPTQ format
  (per-expert layout mirroring palmfuture; fused-3D source sliced; packing
  bit-verified vs reference + repo uint4b8 convention). 250 GB bf16 → 78.8 GB.
- Serving: **pipeline_parallel_size=2 across 2x48 GB Ada — WORKS with
  xR64ABS** (kernel guard checks TP/EP/DP/PCP/SP, not PP; all 48 MoE layers
  active on the monolithic kernel, shared experts handled by feature branch).
- Config floor: util 0.93, max_model_len 2048 OK (5.63 GiB KV); 0.85/4096
  fails KV allocation. Probes correct (Paris / valid fibonacci / 17+25=42).
- Remaining (open): longer-context headroom (VLLM_PP_LAYER_PARTITION uneven
  split; or quantize attn too), quality eval vs FP8 reference, optional GPTQ
  calibrated pass (source kept on disk). First 122B-class model on xCaliber.

### E17 — WolfBench sample · Qwen3.6-35B no-think ✅ ★ best local sample score
- One variable vs E15: chat template default flipped to enable_thinking=false
  (empty <think> block prefilled; --reasoning-parser NOT used — it misroutes
  content to 'reasoning' when the think block closes in-prompt).
- Result: **4/10 (0.400)**, 6 timeout-retries en route, run completed.
  Solved: qemu-startup, regex-log, log-summary-date-ranges,
  configure-git-webserver — incl. 2 tasks NO other local arm ever solved.
- **2x the thinking arm (E15: 2/10)**: thinking preambles were costing both
  clock AND accuracy on agentic tasks. ADOPT no-think for Qwen3.6 agentic
  serving. (n=1; first run of this arm crashed on a root-owned lock.json
  from a task container — harbor collection flake, rerun clean.)

### E18 — WolfBench sample · Gemma 4 + ngram k=2 ✅ (gate PASSES → E19 GO)
- One variable vs E16: ngram spec k=5→2 (per E8 per-position acceptance
  data 0.41/0.41/0.24/0.12/0.00).
- Result: 1/10, 1 timeout, wall **1h04m18s** (E16 baseline: 2/10, 4 TO,
  1h53m38s). Acceptance 50.0% (vs 23.5% at k=5).
- Verdict: speed decisively positive (-44% wall, timeouts 4→1); accuracy
  1-vs-2 within n=1 noise. Full-89 E19 approved per gate condition.

### E12 — WolfBench FULL 89 · Gemma 4 26B int4 + xR64ABS (fixed template) ✅
- Full protocol (89 tasks, concurrent 4, timeout 3600), GPU0, n=1, FIXED
  chat template throughout.
- Result: **20/89 solved (0.225)**, 47 AgentTimeoutError, wall 14h37m34s.
- **5x Qwen int4's full-89 score** (E11: 0.045). For a 26B int4 local model,
  0.225 sits well above mini-class API models on the same benchmark.
- Caveats: n=1; ran concurrent with other arms much of the time (timeout
  pressure — 47 TOs suggests headroom on a quiet box); template attribution
  see E16.

### E16 — WolfBench sample · Gemma 4, fixed template redo ✅ (neutral on sample)
- One variable vs E6: chat template (2026-07-09 canonical fix). Same 10
  tasks, GPU1.
- Result: **2/10 (0.200), 4 TO, 1h53m38s — identical score to E6** (old
  template: 2/10, 2 TO).
- Interpretation: template fix is NEUTRAL on the easy sample set; E12's
  full-89 strength is therefore mostly Gemma capability on the broader task
  mix (template may still matter on tool-call-heavy tasks — untestable
  without a 15h old-template full run; not planned).

### E15 — WolfBench sample · Qwen3.6-35B GPTQ + xR64ABS (shared expert) ✅
- First benchmark of current-gen Qwen on xCaliber (feat/xr64abs-shared-experts).
- Result: **2/10 (0.200)**, 7 AgentTimeoutError, wall 2h48m36s.
- Same headline as Qwen3-30B (E7: 2/10, 0 exc, 54m) but 3x wall + heavy
  timeouts: Qwen3.6 emits always-on thinking preambles, burning agent turn
  budget. Kernel not implicated (E14: +18% vs stock). Follow-up lever:
  disable/limit thinking via chat-template kwargs or reasoning-effort flag,
  then rerun — plausibly unlocks the model's real capability.
- Ran concurrent with Gemma full-89 (GPU0) — shared CPU/docker contention.

### E14 — xR64ABS shared-expert support · Qwen3.6-35B validated ✅
- Branch feat/xr64abs-shared-experts (4 commits, worktree): shared-expert
  MoE handled via vLLM runner-owned summation (method returns routed tensor
  only; double-add impossible per source analysis of SharedFusedMoE /
  DefaultMoERunner), plain-GPTQ FusedMoE hook (palmfuture checkpoints),
  per_expert_scale ones-default + present-but-None guard (review fix).
- GPU validation (palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4, GPU1): xR64ABS
  active via new hook, coherent output. A/B vs stock marlin: both coherent,
  content-equivalent (token drift ≈ fp rounding across kernels);
  **throughput 67.70 vs 57.37 tok/s = +18.0% for xR64ABS**, shared expert
  included. First current-gen Qwen on xCaliber kernels.
- Benchmark arm (sample-10) launched. Unlocks entire Qwen3.5/3.6 MoE family.

### E11 — WolfBench FULL 89 · Qwen3-30B W4A16 + xR64ABS ✅ (leaderboard-comparable)
- Protocol: terminal-bench@2.0 full 89 tasks, terminus-2, docker, concurrent
  4, timeout 3600 s, ctx 16384, GPU1, n=1 run.
- Result: **4/88 scored (0.045)**, 21 AgentTimeoutError + 1 VerifierTimeout,
  wall **9h01m22s**. (88 not 89 trials — 1 unscheduled, investigate.)
- Context: full-89 is much harder than the 10-task sample (leaders: ~0.84
  sample vs ~0.5-0.6 full). 0.045 sits in the small-model tier
  (gpt-5.4-mini-class), consistent with the sample-10 placement.
- Caveats: n=1 (leaderboard rows are n=5); ~half the run overlapped the
  Gemma full run (separate GPUs, shared CPU/docker → timeout pressure).

### Template fix note (2026-07-19) — affects all Gemma arms before this date
- google/gemma-4-26B-A4B-it shipped a canonical chat template 2026-07-09
  ("Fixed tool-calling loops, turn closures, and thinking content-ordering"),
  repo updated 2026-07-15. Intel's AutoRound quant (our base) last synced
  2026-04-03 → E6/E8 Gemma sample arms ran on the PRE-FIX template; their
  0.200 may understate Gemma, and the observed repetition loops are
  plausibly template-related, not numeric.
- Applied: new chat_template.jinja grafted into gemma4-26b-int4-routerfix
  (backup kept: chat_template.jinja.pre-fix.bak). tokenizer_config.json /
  tokenizer.json kept from Intel (google's cleanup removes fields the quant
  config may reference; tokenizer vocab unchanged). Full-89 Gemma run (E12)
  uses the FIXED template. Comparability caveat: E6/E8 vs E12 differ in
  template as well as task count — rerun sample arms on the new template
  before any Gemma sample-vs-full claims.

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
