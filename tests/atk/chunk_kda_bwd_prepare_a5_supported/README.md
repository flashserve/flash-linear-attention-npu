# A5 supported-layout regression matrix

Independent matrix; existing mixed-layout cases remain intact. SoC ascend950. 200 accuracy cases, one fixed seed per case; 20 cases for determinism and memory sanitizer. Dense BNSD and variable NTD only; ordinary DO_TOKEN_MAJOR=0 route. R1..16, both state directions, HK1/3/16, batch and token boundaries, empty sequences, implicit/explicit indices. ID199 preserves old case193 seed20261317 and inputs.

Run ATK with executor_chunk_kda_bwd_prepare_a3.py (inherited registry name). Accuracy input: atk_chunk_kda_bwd_prepare_a3.json; DC/MSS input: atk_chunk_kda_bwd_prepare_a3_mss.json. Prepare matched normal/sanitizer runtime externally. Use CPU FP32 Bench plus automatic FP64 Golden; no threshold/input-range changes. Generator --kind full/mss --check validates assets.

Validated 2026-12-04 on Ascend950PR: accuracy200/200 (three outputs), DC20/20 (3 repeats), final instrumented memcheck20/20. M1/M2 model accuracy2/2 using original model assets. No compatibility d_o route or other-architecture device validation claimed; no allocator peak measurement. CT Tool was unavailable; captured ATK output tensors and native double-benchmark metrics were used.

The original one-shot A5 dq_raw dot product triggered small-value error count3 vs Bench1 on old193. Four compact K32 partials plus compensated FP32 merge reduce Actual count to0 without changing seed or threshold2. RMS1.608026e-9→1.241193e-9. Normal and final instrumented kernels were matched to tested payloads.

Same-device before/after alternating measurements,3 rounds x20 samples after10 warmups: M1 median2069.721→2102.3195us (+1.58%); M2 median3006.379→3054.7495us (+1.61%). Shared server, no frequency lock. See performance_comparison.md. No native baseline target claim.
