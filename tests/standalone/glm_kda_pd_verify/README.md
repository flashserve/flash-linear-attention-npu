# A5 ordinary RecoverSSM Verify verification

Run these checks on Ascend 950 with the installed npu_glm_kda_pd_verify
operator. This directory contains the frozen independent CPU reference, exact
model Triton definitions, deterministic fixtures and public-entry checks.
source-manifest.json records SHA256 after normalizing CRLF to LF, matching a
Linux checkout without making file verification modify the source files.

The model source is pinned to vllm-project/vllm-ascend commit
a0d43a9d4a3281f7c92b75f16dbdddd179f581c4. Original functions were extracted
verbatim with AST source spans; only runtime imports and the fixed SD-layout
environment were adapted. sources/model-baseline/provenance.json identifies
all original Git blobs. The baseline executes the original Ascend C convolution,
Triton Verify and sigmoid gated RMSNorm, including required metadata copies and
zero initialization.

Required environment: CANN 9.2.0, Python 3.12, torch/torch_npu 2.12.0,
triton-ascend 3.6.0.post2 and CATLASS 2.3.1.dev20261207. Baseline/Commit checks
also require the repository's causal_conv1d_fn and causal_conv1d_update in the
base OPP. Installing only the new-op overlay preserves this base implementation.

After activating the environment, from this directory:

```bash
mkdir -p logs perf test/evidence
python scripts/verify-provenance.py
python test/validate_reference.py
python test/calibrate_model.py
python test/check_native.py
python test/check_model_call.py
python test/check_contract.py
python test/check_workspace.py
python test/check_final_edges.py
python scripts/collect-performance.py --version reproduce --triton-version triton-reproduce
```

Set ASCEND_RT_VISIBLE_DEVICES before starting Python to select the physical
device; tests use process device npu:0. Run correctness and profiling
sequentially on an otherwise idle card. The collector runs five separate
processes per dtype/batch/implementation; each warms up ten times, restores
mutable input buffers, and measures one complete invocation. It retains
msprof CSVs and the full kernel sequence. Reported device time is the sum of
the scoped kernel durations; Python submission gaps, input restoration,
projection and communication are excluded. Compare each of B1/B16 ×
checkpoint FP32/BF16 independently, with speedup at least 2.0.

Coverage includes all 17 positional tensors, two keyword-only attributes,
read-only checkpoint, five mutated buffers, byte-exact untouched regions,
capacity padding, strided page IDs, padded physical pages, nonzero storage
offsets, zero/null requests, all window lengths 0–6, B33 pipeline wraparound,
BF16/FP32 gamma, invalid static inputs, dynamic graph metadata and the original
model Commit consumer. The model-call test executes the exact patched methods
with synthetic projections and checks aliases/call order. It does not start a
full model or exercise distributed communication.
