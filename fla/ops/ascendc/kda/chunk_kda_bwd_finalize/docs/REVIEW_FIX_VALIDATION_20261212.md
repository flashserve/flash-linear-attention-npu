# A2 review fixes and full revalidation — 2026-12-12

Implementation baseline: PR #1503 `28a852fafe274e07509eb3ef097db666809a0ee8`.
Test baseline: PR #1593 `22923b75932d257daa7a37b768f9f28aa12e8934`.

## Fixes

- Kernel dispatch explicitly accepts only __NPU_ARCH__ 2201/3510/9201.
  Undefined and unknown architectures fail preprocessing; only2201 enters arch22 GVA key103.
- GVA zero-core errors contain platform cores, group tasks and selected cores.
  Workspace size is computed in128-bit arithmetic and converted to exact decimal
  on overflow, reporting both required bytes and supported INT64_MAX limit.
- Shared Host validation reports distinct Q/K mismatch, HV divisibility and ratio
  errors with actual HQ/HK/HV. Stable ABI uses safe placeholder output shape only
  for malformed V rank, preserving the actual input so Host performs rejection;
  it does not convert the input or mask a valid output.
- Negative executor checks each specific diagnostic, not a generic invalid/launch
  failure. Added V-rank case proves the rejection originates from Host and
  reaches the Python public entry with actual V/Q rank.

## Verification

Ascend910B3, CANN9.3.0, Python3.11, public fla_npu.ops.ascendc entry.
Full wheel rebuilt and installed; explicitly installed its run overlay because
an existing older overlay otherwise takes precedence over a wheel reinstall.
The first negative run detected this stale-overlay mismatch and is excluded.
All accepted runs load the final overlay; op_api, six kernels and Python
wrappers were checked against this build. The full tests below are new runs.

| Check | Result |
| --- | --- |
| Main accuracy three fixed seeds | 600/600 executions,4200/4200 output comparisons |
| Extra accuracy | 8/8,56/56 output comparisons |
| Specific negative diagnostics | 5/5, includes malformed V rank reaching Host |
| Determinism | 208/208,50 repetitions each |
| Temporary memory | 208/208 + models2/2, all below200,000,000 bytes |
| mssanitizer memcheck | 31/31, including keys103/101/102 |
| Architecture guard | six macro configurations passed; preprocessing only, no A5/A6 build claim |
| Host edge checks | zero cores, huge partial overflow, system+scratch overflow and valid allocation passed |

Temporary-memory maximum,208 cases: 60820736 bytes.
Models: [('finalize_gva_M0', 72290816), ('finalize_gva_M1', 77861376)].
Host edge checks execute the real tiling header using isolated mock CANN context
and record required bytes and limits without allocating huge device tensors.
Sanitizer register-default/debug-line warnings are preserved in its raw logs;
the per-case memory verdicts all pass. Memcheck acceptance combines22 completed
ATK verdict tables from the first run and9 report rows from a fresh retry.
The first run stalled before case143 launch inside sanitizer DomainSocketClient::Write
(SanitizerPre). Raw logs, archived per-case sanitizer logs and the stack are retained;
completed verdicts are explicitly extracted from the log, not presented as an
uninterrupted31-case report. No input distribution, precision threshold
or comparison region was relaxed. Original user assets are unchanged.

## Performance after all correctness/memory gates

ATK performance_device,10 warmups,20 retained samples; msprof op_summary Task Duration(us).
M0 dense B1/HK16/HV128/T11264; M1 packed16×1024,T16384. K=V128,chunk64,
FP32 raw_g/beta,norm=false; same frozen manifests as earlier measurements.

| Model | Median us | P95 us | AIC blocks |
| --- | ---: | ---: | --- |
| M0 | 47987.979 | 48007.139 | 20 |
| M1 | 69697.122 | 69726.073 | 20 |

H20 baselines supplied by requester: M0 28.294ms,M1 42.069ms. User clarified
performance ratio >=0.4 for A2/A3 (one platform suffices): time ceilings
70.735ms/105.1725ms. Performance ratio is H20 time / measured time.
This run validates A2 only; no claim of new A5/A6 hardware verification.

Evidence root: /home/yqw/finalize_fix_results_20261212, including summary.json,
per-case ATK reports, peaks.jsonl, sanitizer logs, arch_guards.json,
host_edges.log, binary_consistency.log and performance/performance_summary.json.
Build: /home/yqw/finalize_fix_20261212/dist/fla-npu-build.log.
