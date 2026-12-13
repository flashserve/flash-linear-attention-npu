# Issue #912 A5 PTP Scan review and validation

The review branch preserves the original KCP commit history and integrates the A5 kernel and host sources used for the tested V-before-Prepare package. The device target for the evidence below is Ascend 950PR with CANN 9.3.0 and SHMEM 1.7.0 MTE. The optimization scope is the continuous CP forward in `ptp_scan_em` mode. Existing input defaults remain preprocessed. Raw benchmark inputs explicitly enable Q/K normalization, in-kernel gate and beta sigmoid, and safe gate with `lower_bound=-5`. Numerical comparisons use B=1, K=V=128, scale `128**-0.5` and the same raw tensors and sequence boundaries.

## Changes carried by this PR

| Commit | Main code locations and purpose |
| --- | --- |
| `dd05b447` | [A5 dispatch](../op_kernel/arch35/gather_forward.h), [device schedule](../op_kernel/forward_schedule.h), [summary](../op_kernel/arch35/chunk32_l1_summary.h), [window VF](../op_kernel/arch35/window_forward_vector.h) and [host tiling](../op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp). Integrates the frozen A5 short-shard kernel baseline and its raw/TND dispatch dependencies. |
| `e7e95911` | [`forward_exchange.h`](../op_kernel/forward_exchange.h), `ScanSendRound`. A terminal receiver that only needs H0 gets the E half. Rounds that compose or forward a summary still send E/M. Slot layout and READY/FREE semantics are retained. |
| `3e24d331` | [`chunk32_l1_summary.h`](../op_kernel/arch35/chunk32_l1_summary.h), `PrefetchOperandV`, `ExportOperands` and the pair loop. Prefetches V into the released gate UB bank before the next raw Prepare, produces K factors early, and applies beta in NZ while keeping the BF16 rounding and L1 publication order. |
| `06012e69` | [`cp/kda.py`](../../../../../../torch_custom/fla_npu/fla_npu/cp/kda.py) and [`cp/session.py`](../../../../../../torch_custom/fla_npu/fla_npu/cp/session.py). Restores the Python agreement and transport selection used in the measured package. The two source files match the installed package hashes. |
| `b28ccaf8` | [KCP contract tests](../../../../../../tests/test_kcp_contract.py). Checks both route consensus and the agreed fallback when relay eligibility differs. |
| `5936a0dc` | Merges upstream `main` at `ff095ca6` while preserving the KCP commit IDs. |

## Prior commit map

Paths without a full prefix are under `fla/ops/ascendc/cp/flash_kda_cp_fwd` unless otherwise noted. The initial review tree used the predecessor name `chunk_kda_cp_fwd`.

| Original commit | Where it changed and why |
| --- | --- |
| `a0367d59` | Predecessor `chunk_kda_cp_fwd/{op_kernel,shmem}`, initial SHMEM named forward and reverse-state prototypes, stable C++ bindings and Python wrappers. Establishes the original review stack. |
| `9284d5d3` | Predecessor review guide, `stable_chunk_kda_cp_shmem.cpp`, and `_flash_kda_cp.py` / `_kcp_shmem.py`. Clarifies session entry points and wrapper names. |
| `d1967b2e` | Predecessor SHMEM build integration and then-shared `chunk_kda_fwd_fused/op_kernel/arch35/chunk_kda_fwd_fused` sources. Completes the initial SHMEM delivery and review guide. |
| `9d02b10d` | `fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/CMakeLists.txt`. Links the then-shared chunk32 adapter against the CANN math OpApi. |
| `0ddadb27` | `build.sh`, `op_abi_validate.py` and stable gate tests. Adds scoped OPP and adapter checks. |
| `c8463dcc` | Moves the forward operator into `flash_kda_cp_fwd`, isolates `csrc/kcp_shmem` and public `fla_npu/cp` entry points, and removes reverse prototypes from the final operator. |
| `c3f23206` | `docs/validation.md`. Records platform build and forward verification. |
| `596356e3` | `op_kernel/arch35/window_forward{,_cube,_vector}.h`, `window_sync.h`, summary and gather paths. Isolates and pipelines arch35 forward windows and returns the shared KDA chunk32 sources to their independent path. |
| `5264c26d` | `op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp`, `op_kernel/flash_kda_cp_fwd.cpp`, and `flash_kda_cp_fwd_tiling_key.h`. Selects input movement from actual strides. |
| `e2d6be95` | `docs/validation.md`. Records same-card timings and ABI checks. |
| `9513556e` | Host definition, ACLNN, tiling, and arch22/arch35 forward state code. Extends output state layout to V-first. |
| `db33421` | Host/tiling, forward recurrence and arch-specific kernels, stable wrapper and Python forward. Exposes chunk-entry states independently of training caches. |
| `d29736f` | Host/stable API, runtime, `chunk_recurrence.h` and forward kernels. Supports explicit raw and preprocessed gate modes. |
| `ba55cc02` | `forward_schedule.h`, `forward_exchange.h`, SHMEM host/session, Python CP metadata and ACLNN. Adds source-pruned exchange and the final forward API. |
| `5a27b7b3` | CP example README and `docs/validation.md`. Records integrated forward validation. |
| `c2138979` | Host def/ACLNN/tiling, gate and forward kernels, and stable/Python wrappers. Aligns defaults with preprocessed inputs. |
| `5208b01e` | ACLNN ABI declarations, CPU reference, contract tests and examples. Completes the defaults ABI and coverage. |
| `1a8afb97` | `docs/validation.md`. Records the defaults accuracy and performance comparison. |

## Accepted results and boundaries

Performance is per-call maximum over the ranks, followed by p50/p95. Device numbers below are device-event intervals. They should not be equated with the isolated task duration from msprof.

| CP4 shape and comparison | Warmup / samples | Raw-to-out p50/p95 A → B, ms | Device event p50/p95 A → B, ms | Raw-to-out p50 saved |
| --- | --- | --- | --- | --- |
| H28, local 4K, #866 complete PTP → V-before-Prepare, A first | 8 / 32 | 1.789/1.972 → 1.714/2.089 | 1.755/1.802 → 1.686/2.064 | 0.075 ms, 4.19% |
| Same shape, B first | 8 / 32 | 1.847/2.454 → 1.627/2.396 | 1.811/2.422 → 1.584/2.060 | 0.220 ms, 11.89% |
| H28, local 8K, E-only → V-before-Prepare, A first | 2 / 4 | 2.745/3.343 → 2.432/2.507 | 2.704/3.305 → 2.394/2.457 | 0.313 ms, 11.39% |
| Same shape, B first | 2 / 4 | 2.841/3.070 → 2.637/2.718 | 2.808/3.043 → 2.599/2.686 | 0.204 ms, 7.17% |
| H28, local 32K, E-only → V-before-Prepare, A first | 2 / 4 | 7.139/7.724 → 6.944/7.046 | 7.113/7.691 → 6.900/7.007 | 0.196 ms, 2.74% |
| Same shape, B first | 2 / 4 | 7.253/7.329 → 6.935/7.751 | 7.218/7.290 → 6.898/7.690 | 0.317 ms, 4.38% |
| H96, local 4K, #866 complete PTP → V-before-Prepare, A first | 2 / 4 | 5.355/5.686 → 4.624/5.372 | 5.315/5.626 → 4.592/5.324 | 0.731 ms, 13.65% |
| Same shape, B first | 2 / 4 | 5.519/5.960 → 4.811/5.368 | 5.482/5.917 → 4.771/5.332 | 0.708 ms, 12.83% |

H28 measurement cards were 0, 2, 6, 1. The H28 fusion-to-fusion outputs matched bitwise on all ranks. Global 4K FP64 and the same-session communication, no communication, resumed communication and changed-source sequence passed, with maximum absolute error 0.001183. The #866 H28/H96 fixed-position maximum absolute errors were 0.000977 and 0.001465. The formal H28 #866 windows had r3 as the slowest end-to-end rank on 31/32 and 24/32 calls. A native trace verified one fused forward kernel per rank. A verified prior E-only H28 configuration requested zero tiling workspace in the three measured diagnostics. SHMEM arena and allocator usage are reported separately. The rebuilt PR head still needs product CI, a fresh package build and workspace verification.

## Candidate status

- The earlier H56 small-group Scan result against #866 was 24.18% and 22.17% at local 4K in the two orders. Its frozen package and tuning are separate from the retained H28 package.
- The correction VF register negate has 8/32 support at local 8K, with 0.156 ms and 0.024 ms saved against V-before-Prepare. The local 32K result changed sign by order. It remains a separate candidate.
- The 8+8 E/M split passed four-rank FP64 and slot reuse. Local 4K formal CP4 p50 saved 1.86% and 5.05%, with p95 regressions of 5.86% and 21.39%. Local 32K formal windows remain unpaired. The default summary remains V-before-Prepare.
- The full P0 single-VF trial could only release Delta after VF exit on the tested CANN backend, and its isolated 4K summary regressed 1.35–1.47%. The narrower gate/β/K factors VF retained the original Delta and RHS boundary. Two-card isolated summary 8/16 windows saved 0.28–1.10% at 4K and 0.24–1.31% at 32K. This candidate awaits a usable whole-operator OPP and CP4 comparison.
- DT and CP64/128 cross-node timing remain open. The performance claims above cover the measured PR cases only.

## Artifact identity and reproduction

| Component | SHA-256 |
| --- | --- |
| E-only parent wheel | `52c9110ce1109d8c08d1455aa923e4e4036f58bca87de8d6e96551a62cf06361` |
| V-before-Prepare wheel | `73c970edd7e5b1dcba0e15f93526c016d2f65f559dfc55d77d80efbe64c95073` |
| V-before-Prepare tiling key 0 | `a4a30bb144dbbfd13a4411ce895f3af6cc27e07d246bb7a28dc66a8ca2d5e913` |

The experiment archive is `summary-v-before-prepare-vs-866-8w32-dec11.tgz` for the #866 comparison and `summary-v-before-prepare-cp4-dec11-r4.tgz` plus `summary-v-before-prepare-cp4-rev-dec11.tgz` for the fusion comparison. The local archive names identify the retained internal artifacts. The benchmarks are not included in the production wheel.

From the experiment bundle, use the retained wheel tags for A/B. With CANN and the benchmark virtualenv active, compare the matching raw-input driver:

```bash
cd ptp-customer-short
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PTP_BENCH_DRIVER=bench_fused_warm.py
export PTP_WARM_ACQUIRE=1 PTP_WARMUP=8 PTP_SAMPLES=32
python pair-ag.py review-4k 4 28 4096 fw fw-ptp ptp-short-summary-v-before-prepare-v0 scan 0 2 6 1 --window window-ag.sh
```

Locally on the PR branch:

```bash
python -m unittest discover -s tests -p 'test_kcp_*.py'
```

All 27 tests passed. This CPU suite covers contracts and metadata. The historical wheel measurements above are separate from the required NPU CI for the review head.
