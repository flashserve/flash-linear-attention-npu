# Init/Process and tiling refactor, 2026-12-14

Based on PR #1503 head55a0f6da. Followed the class Init/Process pattern in
chunk_kda_bwd_prepare/op_kernel/arch22/chunk_kda_bwd_prepare_vector.h and cube.h;
also examined chunk_kda_bwd_recompute and chunk_kda_fwd_finalize.

- Removed the entire optional launcherStatus out-parameter and propagation path.
  Its original purpose was surfacing launcher error status, not kernel computation.
- GVA workspace budget is200,000,000 bytes, including system workspace,
  per-core buffers and partials. The former INT64_MAX was an arithmetic safety
  ceiling, not a memory budget.128-bit intermediate size arithmetic remains.
- Removed the112-byte GvaTilingData static_assert. Host/kernel still share the
  same structure and use sizeof, with legacy raw layouts unchanged.
- Removed GvaExecution* and activeHeads optional function parameters. Device-local
  task tiling is derived from the Host GVA tiling and contains the current
  head/chunk execution fields. Shared Cube/Vector Init consume tiling.
- Removed the separate V/Q rank check requested by review; the existing combined
  rank validation remains. A test must not expect the removed GVA_V_RANK_MISMATCH
  diagnostic from this version.
- Zero used cores use the repository OP_CHECK_IF/error/return pattern.
- GvaGroupWriter owns GM views, UB storage and event IDs; Init binds/allocates,
  Process performs tiled computation. GvaParameterReducer follows Init/Process
  for its separate UB phase. Lifetimes remain per completed group/reduction,
  so buffers from different mathematical stages are not simultaneously resident.

A2 build and ACLNN header audit passed. Final GVA source and compiler-staged
source hashes match. Final package was reinstalled before accepted checks.
Post-refactor accuracy:200/200 plus8/8, all1456 output comparisons pass.
Eight supplemental cases complete temporary-memory measurement below200MB.
Five negative cases pass; V-rank now checks the original aggregate rank diagnostic.
An earlier run had two CPU tasks fail while test files were being copied; it is
excluded. Accepted main/extra runs used frozen test assets with no concurrent edits.
These targeted checks do not replace historical full determinism/sanitizer or
performance acceptance. No new A5/A6 device validation is claimed.

Evidence: /home/yqw/finalize_style_results_20261214; final build log
/home/yqw/finalize_style_repackage_20261214.log.
