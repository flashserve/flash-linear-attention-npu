# ChunkGatedDeltaRuleFwd: arch35 chunk64 fused route

## Status

Source-level two-group producer/consumer implementation. The public ACLNN ABI, stable Python signature and ten-element return tuple are unchanged. The internal OpDef keeps the upstream/main input, output and attribute prefix, then appends only sparse-private inputs/attributes; the public ACLNN signature is unchanged. Host/device integration uses key 64. The launch contains `2*min(chainCount,AIC/2)` MIX groups and larger chain sets run in successive passes. Producer AIV0/AIV1 independently own even/odd full chunks, while Producer AIC executes the paired KKT/QKT GEMMs. Each owner performs a complete FP32 64x64 Vector inverse and QKMask; there is no diagonal split or Cube coupling. Consumer receives BF16 normalized Q/K through per-chunk GM workspace records and executes W/U and H/O. Device correctness and performance evidence is maintained in the operator ATK README (`tests/atk_chunk64/README.md`).

## Entry and selector

The route is considered only by the existing `npu_chunk_gated_delta_rule_fwd` entry. It uses existing arguments, not chunk size alone:

- `chunk_size == 64`
- Ascend 950 / arch35
- BF16 q/k/v/output; FP32 gate and beta after the wrapper's existing casts
- optional a_log/dt_bias must be FP32 for the new route
- `K == V == 128`, `Hv % Hk == 0`, `Hv/Hk <= 4`
- no optional output or supported mode may be silently ignored

Native low-precision Prepare inputs are cast to FP32 by the existing wrapper before entering key 64. All chain counts are eligible; the host caps the launch at the available producer/consumer pairs and the device iterates over chain sets. The host obtains real AIC cores from the platform API. Internal additions are append-only after the upstream/main prefix, and legacy calls use `fused_prepare=false`.

The stable Python API already exposes `use_qk_l2norm_in_kernel` and `use_beta_sigmoid_in_kernel`. They remain the selectors for those semantics; no new public argument is proposed. Existing ACLNN behavior ties beta sigmoid in Prepare to a non-null `betaEffOutOptional`; `allowNegEigval=true` requires that optional output. The fused route must preserve this coupling and produce beta_eff when requested. It must not change behavior based on chunk size.

## Inputs

The public ACLNN ABI is unchanged. The internal operator keeps upstream/main's input/output prefix, including `h` at output 8 and `beta_eff` at output 9, and then appends sparse-private `a_log`/`dt_bias` inputs and five attributes (`fused_prepare`, `use_qk_l2norm`, `use_exp2`, `use_beta_sigmoid`, `output_a`). Main's `is_out_l2norm`, `output_h` and `output_beta_eff` remain at attribute indices 9/10/11. Key 64 branches before Phase6 validation and has its own POD; it does not reinterpret the Phase6 trailer. Chunk32's beta-in-slot-4 convention remains unchanged.

The implemented structural contract is dense head-major or packed BF16, `K=V=128`, chunk64 and `Hv/Hk` in [1,4]; wider ratios keep the existing Prepare composition. Tails and optional public outputs retain the existing allocations and exports. Native low-precision a_log/dt_bias use the existing fallback; low-precision gate/beta are cast to FP32 by the wrapper. Device numerical coverage is tracked in `tests/atk_chunk64/README.md`.

The wrapper exposes `use_qk_l2norm_in_kernel` and `use_beta_sigmoid_in_kernel`. The ACLNN composite requests Prepare sigmoid when `betaEffOutOptional` is non-null; `allowNegEigval` requires that output. Any fused route must preserve this coupling, write `beta_eff` and other allocated outputs with existing semantics, and accept both enabled/disabled cases only if implemented. No new public selector or semantic inference from chunk size is approved.

## Outputs

No output ABI change. Stable Python continues returning `(o, final_state, g_cumsum, A, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd)`. Key64 honors main's `output_g_cumsum`, `is_out_l2norm`, `output_h` and `output_beta_eff` switches; no intermediate export is added to the default o/final_state path. `disable_recompute` jointly requests g_cumsum/A and available L2 outputs, while h and beta_eff retain their independent switches. Public h uses dense `[B,NT,Hv,...]` and packed `[1,total_NT,Hv,...]` layout. Every output allocated or requested by the existing wrapper must be written with the existing shape, dtype, layout, and semantics before a call is eligible for fusion. An output cannot be silently ignored; fallback must preserve the current behavior.

## Compatibility

- Chunk32 key 32 now uses upstream/main's kernel, tiling and ACLNN optional-output implementation, including g_cumsum/A, hats/rstd, h and beta_eff.
- The shared chunk32 vector header keeps a chunk64-local tight-stride `StoreNzEvenOdd32`; main's padded chunk32 NZ layout must not leak into sparse key64.
- Phase6 keys 1, 2, and 301 and their workspace layout are unchanged.
- All calls not matching the complete new predicate retain existing dispatch and validation.
- The new route requires a private tiling key and POD, with host/device predicate parity.
- Support is not declared until Ascend 950 build, accuracy, deterministic synchronization, and regression evidence exist.
