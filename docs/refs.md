# External References

Kaggle notebooks that consume the xCaliber kernels. Both are competition
submissions rather than kernel benchmarks: the kernels are a dependency of the
run, not the thing being measured.

## AA3 — NVIDIA/Gemma 4 26B NVFP4

<https://www.kaggle.com/code/pranshubahadur/xcaliber-aa3-nvidia-gemma-4-26b-nvfp4>

```text
competition   ARC Prize 2026 / arc-agi-3
hardware      RTX PRO 6000 Blackwell, single GPU
lane          xR64 NVFP4
model         gemma-4-26b-a4b-nvfp4 (E=128, TOPK=8, I=704, H=2816)
serving       vLLM 0.19.1, offline, --enforce-eager
version       11, last run 2026-07-15
```

An ARC-AGI-3 *interactive game* agent. A ~1,900-line `MyAgent` is written to
disk, registered into the competition's `ARC-AGI-3-Agents` harness, and driven
against a locally spawned Arcade server on port 8001. The agent encodes the
last four game frames as per-row RLE into a prompt, asks the model for 1–4
actions as JSON, repairs malformed JSON on retry, and writes bounded Markdown
reflections to `agent_memory/<game>.md` every 10 transitions. Two numpy
heuristics (salient-click ranking, structural dead-click pruning) are gated
behind `GEMMA_*` env vars.

xCaliber enters through the vLLM plugin path:

```text
VLLM_PLUGINS               xcaliber_xr64
XCALIBER_XR64_ACTIVATION   gelu_tanh
extension module           xcaliber_vllm._C
server                     python -m xcaliber_vllm.serve
```

Registration is verified by asserting the plugin swapped vLLM's fused-MoE
dispatch class:

```text
ModelOptNvFp4Config.FusedMoEMethodCls.__name__ == "XCaliberR64ModelOptNvFp4FusedMoE"
Gemma4MoE._xcaliber_scale_bound is True
```

Hardware is hard-pinned: `torch.cuda.get_device_capability(0) != (12, 0)`
raises. The notebook will refuse anything that is not SM 12.0.

## AA2 — INT4 Killah Bee Swarm

<https://www.kaggle.com/code/pranshubahadur/xcaliber-aa2-int4-killah-bee-swarm>

```text
competition   ARC Prize 2026 / arc-agi-2
hardware      4x NVIDIA L4, sm_89
lane          xR64ABS INT4 W4A16
model         RedHatAI/Qwen3-30B-A3B-Instruct-2507-W4A16
serving       vLLM 0.19.1, offline wheelhouse
version       22, last run 2026-07-15
```

A batch solver for static ARC-AGI-2 tasks. One vLLM worker per physical L4 on
ports `8100..8103`, each carrying an independent solver role (distinct
instruction and temperature). Tasks run 8 at a time through a
`ThreadPoolExecutor` under a wall-clock deadline, with `fallback_predictions`
covering anything that does not finish in time. The submission is then
validated hard — grid dimensions 1..30, cell values 0..9, both `attempt_1` and
`attempt_2` present for every test input.

xCaliber enters through the INT4 plugin:

```text
VLLM_PLUGINS      xcaliber_xr64_abs
entry point       xcaliber_int4_vllm.plugin:register
kernels           xFused-XXXX-Kernels/xMoE/xW4A16/sm75/xR64/
```

Guards on exactly four GPUs, all reporting compute capability `8.9`.

## Notes for anyone reproducing these

**Neither notebook contains executed output.** Every cell in both saved
versions has `outputs: []` and `execution_count: null`. No throughput,
accuracy, or ARC score is recoverable from either file. The only performance
claim is prose in AA3's header — *"current MoE kernels are 2x and we get like
upto ~500 toks / s on this model"* — which nothing in the notebook
substantiates, and which sits alongside `--enforce-eager` (CUDA graphs
disabled). AA2's solve cell ran for roughly 2h23m by execution timestamp;
that is the only hard number either notebook yields.

Both commit paths can also look green without ever touching the kernels:
AA3's local self-test is off by default (`RUN_LOCAL_SELFTEST=0`) and its
competition branch only fires under `KAGGLE_IS_COMPETITION_RERUN`.

**The two notebooks use two different, incompatible plugins.** Only AA2's is
in this repository:

```text
AA2   xcaliber_xr64_abs / xcaliber_int4_vllm   present under sm75/xR64/vllm/
AA3   xcaliber_xr64     / xcaliber_vllm        NOT in this repo
```

AA3's `xcaliber_vllm` package, its `XCaliberR64ModelOptNvFp4FusedMoE` method
class, and both notebooks' `install_offline_submission.py` build script live
only inside the private Kaggle dataset `pranshubahadur/xcaliber-gemma4-runtime`.
The NVFP4 sources under `xFused-NVFP4-Kernels/` are in this repo, but the vLLM
binding that AA3 actually loads is not. Reproducing AA3 from this repository
alone is therefore not currently possible.

Two build details worth knowing before rebuilding a wheelhouse:

- `sm75/xR64/vllm/setup.py` defaults to `XCALIBER_CUDA_ARCHS="75,120"`, but AA2
  runs on **sm_89**. That wheel must have been built with the variable
  overridden to `89`; nothing in the repo records this. A default-built wheel
  will import cleanly and then have no cubin for the target GPU.
- AA3 monkeypatches the installer at runtime, reaching into a private global
  (`install_runtime.__globals__["_pip"]`) and substituting a fake `venv` module
  to force `with_pip=False` and dodge `ensurepip` offline. Any rename inside
  the dataset's installer breaks this silently.

Both notebooks patch their runtime by string replacement against
indentation-sensitive multi-line needles — AA2 rewrites
`runtime/xcaliber_swarm_servers.py` twice and splices a new `run_solver` into
`solver/xcaliber_arc2_swarm.py` by source index; AA3 rewrites
`LD_LIBRARY_PATH` by matching `/compat` and `/stubs` suffixes. Whitespace
changes in the packet sources will break these.
