# PR #1503 conflict resolution

2026-12-04. Integrated main `287b0d615d760b3e71ee08d50b4992661f2b65b5`
into PR head `61950d536569942e9f9409fabe95a4e4ee5c6de2`.

Resolved four files / seven conflict blocks:

- Host tiling: retain the main-branch named shape/dtype diagnostics, extend
  validation helpers with independent head counts, check q/k/rstd and dq/dk
  against HK, and other value/gate tensors against HV.
- Tiling processor: retain the GVA relation HQ=HK>0, HV divisible by HK,
  ratio 1–16; do not restore the old equal-head-only error contract.
- Kernel entry: retain upstream arch92/A6 dispatch and include arch22 GVA
  only in the arch22 branch. Keep GVA key103 and legacy keys101/102.
- Design document: retain both the GVA notes and upstream A5/A6 material.

## Targeted post-merge validation

Separate source/build directory: `/home/yqw/finalize_gva_pr_update`.
Separate dependency directory: `/home/yqw/finalize_gva_pr_third_party`.
Catlass matches the merged main requirement
`3a6b66970ea1469fb566eb5f50afa9a469606e92`; CANN9.3.0 and Ascend910B3.

Build command:

```bash
bash build.sh --pkg --soc=ascend910b --ops=chunk_kda_bwd_finalize \
  --vendor_name=fla_npu \
  --cann_3rd_lib_path=/home/yqw/finalize_gva_pr_third_party -j8
```

Build/package and installation passed. ACLNN header audit reported one call
site checked, zero mismatches. Verified the actual selected overlay's op_api
and all six kernel objects against the packaged files: all seven match.
The older `verify_libcust_opapi_md5.py` checks only the base OPP and therefore
reports a false mismatch for this installation layout; the active overlay
was checked explicitly, and test logs record its path.

Run package SHA256:
`fe84baadb6510f5c0a016a6cc94a7656626a26cdbb3a3a3d2e5636bfb9bdc3b5`.

| Check | Post-merge result |
| --- | --- |
| Main accuracy, seed round0 | 200/200,1400/1400 output comparisons |
| Extra accuracy, including HK16 and R1 | 8/8,56/56 output comparisons |
| Invalid inputs | 4/4 rejected as expected |
| Extra determinism | 8/8,50 repetitions per fixed input |
| Extra temporary memory | 8/8, maximum60,820,736 bytes, below200,000,000 |

Main accuracy ran on device0; the successful extra retry, negative,
determinism and memory checks used device0 with `TASK_QUEUE_ENABLE=0`.
The first extra run on device4 with the default task queue stalled in
runtime stream synchronization. Its stack/log are preserved and it is not
counted as a pass; no device reset was performed. A retry on device0 passed
all eight extra cases. This does not prove the cause of the first stall.

Evidence: `/home/yqw/finalize_gva_pr_checks/post_merge_summary.json`, per-scope
ATK reports, `overlay_consistency.json`, installation log and saved stall
stack; build log `/home/yqw/finalize_gva_pr_merge_build.log`.

These are targeted post-merge checks. The earlier full three-seed accuracy,
208-case determinism,31-case sanitizer and msprof results in validation.md
remain historical results for the earlier frozen build. Full sanitizer,
msprof, A3/A5 and overall Example ST were not rerun for this merge and are
not claimed complete. The PR remains a draft with its existing scope limits.
