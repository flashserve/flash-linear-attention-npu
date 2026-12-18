# GVA standalone validation assets

**Current results are in [FINAL_REPORT.md](FINAL_REPORT.md).** The earlier
preparation notes below describe candidate generation, not current acceptance.
910B3 results: 200 cases × 3 seeds passed (4200 output comparisons); eight
extra branch/regression cases passed. All 208 cases passed 50-repeat determinism.
200 small cases and both model cases passed the temporary-memory budget.
Multi-AIC memcheck passed a complete 31-case single-process run with
TASK_QUEUE_ENABLE=0, covering GVA and legacy keys 101/102. Register-state warnings
remain; see FINAL_REPORT.md. Msprof Task Duration medians are 47921.768 us /
69777.645 us, with measured Block Num=20 for both models. Core count is queried
from the platform and bounded by HK * chunk count, not hardcoded.
Performance-target acceptance, A5 GVA and arbitrary-large-shape partial fallback
are unfinished. A3 is not device-tested.

Source checkout: `/home/yqw/chunk_kda_bwd_finalize_gva`, base
`c4ca968446089b4293248483eecd56a0eaa66a18`.
User design: `/home/yqw/requirement/chunk_kda_bwd_finalize_GVA_详设_v1.md`.

The original user asset directory is unchanged; SHA256 verification is saved at
`/home/yqw/finalize_original_assets_20261203.sha256`.

- Accuracy candidates: 200 separate GVA cases, ratios 2–16, T≤129, HK≤3,
  HV≤48, dense B=1/2, packed metadata with empty sequences, partial chunks,
  four output layouts, norm on/off, four raw_g/beta dtype combinations.
- Seed rounds: `KDA_SEED_ROUND=0/1/2` add 0/10000/20000 to each fixed seed.
- CPU reference: original user equations, mapped q/k by `hv // ratio`;
  unrounded per-value-head gradients summed before normalization and BF16 cast.
  CPU decomposition checks do not constitute NPU accuracy acceptance.
- Performance candidates retain design M0 (dense 11264) and M1 (16×1024
  packed); their larger shapes are excluded from accuracy candidates.
- Actual device key is 103 for R>1; R=1 retains 101/102. The original candidate
  expected-key metadata is informational; sanitizer and msprof names provide
  actual dispatch evidence for the current implementation.

The extra manifest covers HK=16, R=1, sigmoid modes and fixed-input regressions.
The negative manifest checks ratio17, non-divisibility, Q/K mismatch and an
unpaired rstd. Exact definitions, seeds and sequences are saved in the JSONs.

Run `bash run_accuracy.sh`, `bash run_device_checks.sh determinism`, and
`bash run_device_checks.sh memory` in the final installed environment.
Use `TASK_QUEUE_ENABLE=0 GVA_SUITE=atk_finalize_multicore_mss.json bash run_memcheck_sp.sh memcheck`
for sanitizer, then `bash run_multicore_performance.sh` and `python export_multicore_msprof.py`.
`GVA_DEVICE`, `GVA_PORT`, `GVA_OUT`, `GVA_SUITE`, `KDA_SEED_ROUND` select the
device, local ATK port, new output directory, manifest and fixed seed round.
Do not edit a running shell script. Check per-case reports, not CLI exits alone.
The accuracy launcher enforces seven successful output comparisons per case.

Regenerate into a new directory using
`python prepare_gva_assets.py --source <original-dir> --output <new-dir>`.

CPU self-check:

```bash
cd /home/yqw/chunk_kda_bwd_finalize_gva/tests/atk/chunk_kda_bwd_finalize/gva_assets
TORCH_DEVICE_BACKEND_AUTOLOAD=0 /data/miniconda3/envs/hey/bin/python check_reference.py
```

ATK executor uses only the public `npu_chunk_kda_bwd_finalize` Stable-ABI
entry. Run it against the verified current GVA build described in FINAL_REPORT.md.
