# ChunkGatedDeltaRuleFwd: arch35 chunk64 fused route

## Status

Arch35 chunk64 fused route, selected by the existing `npu_chunk_gated_delta_rule_fwd` ACLNN entry.
The public ACLNN ABI, stable Python signature and ten-element return tuple are unchanged.

## Entry and selector

The route is considered only by the existing `npu_chunk_gated_delta_rule_fwd` entry. It uses existing
arguments, not chunk size alone:

- `chunk_size == 64`
- Ascend 950 / arch35
- BF16 q/k/v/output; FP32 gate and beta after the wrapper's existing casts
- optional `a_log`/`dt_bias` must be FP32
- `K == V == 128`, `Hv % Hk == 0`, `Hv/Hk` in `[1,4]`
- contiguous `o`

Calls that do not match this predicate keep the existing Prepare/H/O composition; A2/A3 and A6 are
unchanged. Low-precision `a_log`/`dt_bias` also use the existing fallback. The stable Python API
continues to expose `use_qk_l2norm_in_kernel` and `use_beta_sigmoid_in_kernel` as the selectors for
those semantics; no new public argument is proposed.

## Inputs

The public ACLNN ABI is unchanged. Internally the operator keeps upstream/main's input/output prefix,
including `h` at output 8 and `beta_eff` at output 9, and appends `a_log`/`dt_bias` inputs and five
attributes (`fused_prepare`, `use_qk_l2norm`, `use_exp2`, `use_beta_sigmoid`, `output_a`). Main's
`is_out_l2norm`, `output_h` and `output_beta_eff` remain at attribute indices 9/10/11.

The fused route accepts dense head-major or packed BF16 input, `K=V=128`, chunk64 and `Hv/Hk` in
`[1,4]`. Existing optional outputs retain their shapes, dtypes and layouts. The ACLNN composite ties
beta sigmoid in Prepare to a non-null `betaEffOutOptional`; `allowNegEigval=true` requires that output.

## Outputs

No output ABI change. Stable Python continues returning
`(o, final_state, g_cumsum, A, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd)`. The route honors
`output_g_cumsum`, `is_out_l2norm`, `output_h` and `output_beta_eff`; no intermediate export is added
to the default `o`/`final_state` path. `disable_recompute` jointly requests `g_cumsum`/`A` and
available L2 outputs, while `h` and `beta_eff` retain their independent switches. Public `h` uses
dense `[B,NT,Hv,...]` and packed `[1,total_NT,Hv,...]` layout.

## Compatibility

- Chunk32 key 32 uses the upstream/main implementation, including `g_cumsum`/`A`, hats/rstd, `h` and
  `beta_eff`.
- Phase6 keys 1, 2 and 301 and their workspace layout are unchanged.
- All calls not matching the selector retain existing dispatch and validation.
