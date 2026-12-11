# GLM-5.3-Flash ordinary RecoverSSM Verify on A5

The public npu_glm_kda_pd_verify entry fuses the post-projection convolution,
ordinary RecoverSSM Verify and sigmoid gated RMSNorm. It accepts the 17 tensors
in the supplied A5 API order, returns contiguous BF16 [C,96,128], updates the
convolution history and four request-row records, and leaves checkpoint state
read-only. The original model Commit consumes those records unchanged.

See [API](docs/api.md), [model argument mapping](docs/model-interface.md),
[design](docs/design.md), [validation and performance](docs/validation.md),
and [optimization findings](docs/optimization-feedback.md).
The six state/record views support non-contiguous outer dimensions and a
contiguous last dimension; see [layout handling](docs/noncontiguous.md).
The current wheel's accuracy, integration and performance results are in
[strided-layout validation](docs/noncontiguous-validation.md).
The API document preserves the frozen user requirement; the validation report
records the completed implementation and measured results.

The implementation targets Ascend 950, H=96, D=128, convolution width 4 and
request windows L=0–6 and batch sizes B=1–16. H64, B=0 and B>16 are rejected before launch. Checkpoint FP32 and BF16 have separate compiled kernels.
Dynamic starts/page IDs/accepted counts remain device inputs. History uses
[P,8,36864] and checkpoint [P,96,V,K]. They and the four records preserve their
independent positive outer strides and storage offsets. Null pages and capacity tails produce exact zeros. P, B and R are
separate capacities; active page IDs must be unique.

## Build and install

Activate a CANN 9.2.0 environment with Python 3.12, GCC 11,
torch/torch_npu 2.12.0 and the official CATLASS DSL daily wheel.
The verified daily is **2.3.1.dev20261207**, from the
[official release repository](https://github.com/ascend-catlass/ascend-catlass.github.io).
It is a build-time dependency; both compiled ELF resources and their checked
ABI descriptions are embedded in the opapi library.

From the repository root:

```bash
FLA_NPU_SOC=ascend950 \
FLA_NPU_OPS=glm_kda_pd_verify \
FLA_NPU_OVERLAY_OPS=npu_glm_kda_pd_verify \
python scripts/build_wheel.py
python -m fla_npu_opp_manage --overlay --source dist/<generated-a5-wheel>.whl
```

Keep the base OPP's causal_conv1d implementation installed for the original
model baseline and Commit checks. If replacing an existing overlay, use the
overlay manager to remove the superseded installation before importing the new
operator in a fresh Python process. The source build fails explicitly when
this op is requested without its A5 target or DSL compiler; ordinary builds
without the optional DSL compiler skip this new op.

## Model adapter

The independent current-main model submission is
[vllm-ascend #25571](https://github.com/vllm-project/vllm-ascend/pull/25571),
updated to H96/B1–16. Its actual methods passed 34 NPU calls against this
operator wheel and 51 isolated CPU tests; see the validation report for exact
commit and source identities. The pinned-source patch below is also verified.

Apply [the patch](docs/vllm-ascend-a0d43a9.patch) to vllm-ascend commit
a0d43a9d4a3281f7c92b75f16dbdddd179f581c4:

```bash
git apply --check /path/to/vllm-ascend-a0d43a9.patch
git apply /path/to/vllm-ascend-a0d43a9.patch
```

The adapter calls the fused entry after QKV/gate projections and before the
existing O projection. It preserves connector wait/save ordering and the
original Commit path. Static eligibility checks restrict the optimized path to
the documented ordinary Verify shape/layout; other paths retain the model's
original implementation. A full model launch is outside this task's agreed
verification scope.

## Reproduce the checks

[The standalone test package](../../../../../tests/standalone/glm_kda_pd_verify/README.md)
contains an independent CPU oracle, pinned original Triton functions, public
interface tests, exact patched-method tests, dynamic graph replays, original
Commit integration and raw hardware profiling scripts. Compare all 32
B1–16 × checkpoint FP32/BF16 cases separately; B1/B12/B16 have priority.

Each AIV owns one complete head. The AIC multiplies that head's short-window
probe by its checkpoint and sends the full result to its owning AIV. This
removes duplicate Q/K work and makes the 128-channel RMS reduction local.
Both compiled dtype variants use this H96 full-head implementation; no H64 legacy kernel is selectable.
