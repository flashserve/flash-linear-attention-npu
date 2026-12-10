# Final A5 acceptance

The C05 operator passes the CATLASS workflow's interface, CPU reference,
design, implementation, template validation/optimization and final G1–G4
acceptance. Both dtype templates and the operator are complete. The original
model Triton baseline was freshly remeasured for FINAL; every required case
independently exceeds 2×.

## Performance

| checkpoint | B | Triton (μs) | CATLASS (μs) | speedup |
|---|---:|---:|---:|---:|
| FP32 | 1 | 37.105 | 15.471 | 2.398× |
| FP32 | 16 | 208.287 | 86.484 | 2.408× |
| BF16 | 1 | 37.401 | 14.822 | 2.523× |
| BF16 | 16 | 204.889 | 79.048 | 2.592× |

Each cell is the median of five independent processes. Each process runs ten
warmups, restores all mutable inputs, and profiles one complete invocation
using msprof task-based hardware timestamps. Input seed is 5311. Capacity is
C=6 for B1 and C=96 for B16, with request length 6. The original model path
includes metadata preparation, zero initialization, causal convolution,
Triton Verify and sigmoid gated RMSNorm. The fused path includes its metadata
copy and fused kernel. Device kernel durations are summed; input restoration,
projection, communication and Python submission gaps are excluded. These are
warm-cache operator results, not model throughput or end-to-end latency.

All five samples and kernel sequences are in [validation-data.json](validation-data.json).
The local/remote delivery evidence bundle retains original msprof CSVs,
full measurements, logs and immutable workflow fingerprints. Frozen initial
absolute targets were also checked; they do not replace the new paired 2× gate.

BF16/B16 native sample 3 was 311.352 μs; it is retained in the raw results.
Its metadata Slice took 222.599 μs and the fused kernel took 88.753 μs.
The other four samples were 76.535–79.152 μs. Acceptance uses the predefined
five-process median, so the reported speedup does not establish tail latency.

## Correctness and integration

| Check | Result |
|---|---|
| Independent CPU oracle | 24 checks passed |
| Pinned original model calibration | 22 cases passed |
| Installed public operator vs CPU | 22 cases passed |
| Exact patched model methods | 4 cases passed: FP32/BF16 × C6/C192, B2, lengths 1/5 |
| Dynamic graph | 6 replays passed with changed starts/pages/accepted |
| Original model Commit consumer | 2 dtype groups passed, six accepted/null-page cases each |
| Invalid static contracts | 23 rejection checks passed |
| Direct ACLNN workspace query and launch | 8 cases passed |
| Additional boundaries and determinism | 16 groups passed, including L3/4, B33, R=B, P1, offsets and repeated bitwise equality |
| Repository build/runtime contract tests | 84 passed, 2 platform-dependent skips (Windows Python 3.14) |
| New ACLNN header/adapter parity | 1 call site, no mismatches |
| Model patch application | git apply --check and exact applied-source comparison passed |

The frozen CPU/model-calibrated precision policy is unchanged. Tests compare
all five mutated buffers and the read-only checkpoint, untouched bytes and
guards; null requests and capacity tails are exact zeros. The unified wheel
was used for both templates. No model weights, full model launch, HCCL,
A2/A3 hardware run or repository-wide NPU CI is claimed.

## Build identity and reproduction

- Wheel: flash_linear_attention_npu_a5-26.10.0+unknown-py3-none-manylinux_2_34_aarch64.whl
- SHA256: a064dda30a300cbdc6146d4c99e90de2cd481c8b887556adc176522e5f7e4525

Ascend950DT_9582, CANN 9.2.0, GCC 11.4, Python 3.12.16, torch 2.12.0+cpu,
torch_npu 2.12.0, triton-ascend 3.6.0.post2, official CATLASS DSL daily
2.3.1.dev20261207 (compiler source f3b4adabc134a2f41021dda69deb7c04935a41d1).
Strict FP32 Cube mode keeps HF32 disabled; BF16 state uses high/low probes.
Nonempty ACLNN workspace is 1114624 B (1114112 B user + 512 B system); empty
input requires zero workspace. State pools are not materialized as dense copies.

See the [operator README](../README.md) for the build/install command,
[model mapping](model-interface.md) for the 17 tensor contract and patch,
and [standalone checks](../../../../../../tests/standalone/glm_kda_pd_verify/README.md)
for all reproducible commands. The base causal convolution implementation must
remain installed when running the original baseline and Commit checks.
