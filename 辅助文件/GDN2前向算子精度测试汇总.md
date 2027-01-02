# GDN2 前向算子精度测试汇总

更新于 2026-11-24。汇总已有 A3 实机结果和留存数据的 CT 复核。

**项目书 27 例中，22 例的 `attn_out` 和 `final_state` 均通过 CT L1，4 例因固定版 FLA 输出含 NaN 暂无法判定，1 例因 workspace 分配失败未产生 DUT 输出。** 定长 20 例中 15 例通过，变长 7 例全部通过。另有 A3 Stable 代表矩阵 **31 例、341 项输出检查全部通过**。两个矩阵的输入与检查范围不同，数量各自统计。

## 测试配置

- A3（Ascend910_9382），`myenv`，CANN 9.0.0-beta.1。
- 项目用例为 BF16 Q/K/V、FP32 `g/b_gate/w_gate`、K=V=128、HK=HV、C=64。定长用 BSND，变长用 TND 及 `cu_seqlens`。启用 raw-g safe gate（`lower_bound=-5`）、`state_v_first` 和 `output_final_state`，关闭 Q/K L2Norm 和公开中间状态。输入为按用例规格生成的固定种子数据。
- CT 0.6.1 L1 双标杆使用 AscendC 待测输出（DUT）、独立 CPU FP64 计算结果（golden，落盘为 FP32）和固定 FLA Triton Ascend 输出（bench，commit `b0de6fc886300ef99b019591cd67abca3f77527b`）。两项输出均通过才计为通过。
- 原跑批对两个输出均使用 BF16 的 CT 配置。本次保留 `attn_out` 的 BF16 报告，用已存张量将 26 例的 `final_state` 按实际输出 dtype FP32 重新比较，结论未变化。本表引用复核后的状态报告，后续跑批脚本也按输出 dtype 配置。 [跑批脚本](../tests/atk/chunk_gdn2_fwd/dev/run_model_case_correctness.py) · [FP32 复核索引](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/final_state_float32_recheck_summary.json) · [项目用例定义](../tests/atk/chunk_gdn2_fwd/MODEL_CASES.md)

## 项目书 27 例逐项结果

| Case | 布局 | 序列规格 | 头数 | Token 总数 | attn_out | final_state | 结论 |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| sow_01 | BSND | B=64, S=1024 | 8 | 65536 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_01/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_01/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_02 | BSND | B=32, S=2048 | 16 | 65536 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_02/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_02/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_03 | BSND | B=16, S=4096 | 32 | 65536 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_03/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_03/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_04 | BSND | B=8, S=8192 | 32 | 65536 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_04/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_04/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_05 | BSND | B=128, S=1024 | 4 | 131072 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_05/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_05/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_06 | BSND | B=64, S=4096 | 8 | 262144 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_06/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_06/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_07 | BSND | B=32, S=8192 | 16 | 262144 | [标杆 NaN](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_07/attn_out_ct_l1.json) | [标杆 NaN](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_07/final_state_ct_l1_float32_recheck.json) | 精度待判定 |
| sow_08 | BSND | B=16, S=16384 | 32 | 262144 | — | — | Workspace OOM · [日志](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_08_dut_only.log) |
| sow_09 | BSND | B=64, S=2048 | 8 | 131072 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_09/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_09/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_10 | BSND | B=32, S=4096 | 16 | 131072 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_10/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_10/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_11 | BSND | B=16, S=8192 | 32 | 131072 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_11/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_11/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_12 | BSND | B=8, S=16384 | 32 | 131072 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_12/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_12/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_13 | BSND | B=1, S=1024 | 4 | 1024 | [标杆 NaN](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_13/attn_out_ct_l1.json) | [标杆 NaN](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_13/final_state_ct_l1_float32_recheck.json) | 精度待判定 |
| sow_14 | BSND | B=48, S=2048 | 8 | 98304 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_14/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_14/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_15 | BSND | B=24, S=4096 | 16 | 98304 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_15/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_15/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_16 | BSND | B=12, S=8192 | 32 | 98304 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_16/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_16/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_17 | BSND | B=1, S=32768 | 32 | 32768 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_17/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_17/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_18 | BSND | B=8, S=4096 | 2 | 32768 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_18/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_18/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_19 | BSND | B=1, S=5000 | 8 | 5000 | [标杆 NaN](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_19/attn_out_ct_l1.json) | [标杆 NaN](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_19/final_state_ct_l1_float32_recheck.json) | 精度待判定 |
| sow_20 | BSND | B=21, S=195 | 32 | 4095 | [标杆 NaN](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_20/attn_out_ct_l1.json) | [标杆 NaN](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_20/final_state_ct_l1_float32_recheck.json) | 精度待判定 |
| sow_21 | TND | 32 条 | 16 | 33792 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_21/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_21/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_22 | TND | 64 条 | 8 | 133120 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_22/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_22/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_23 | TND | 16 条 | 32 | 69632 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_23/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_23/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_24 | TND | 8 条 | 32 | 73728 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_24/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_24/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_25 | TND | 5 条 | 32 | 18284 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_25/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_25/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_26 | TND | 739 条 | 32 | 65536 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_26/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_26/final_state_ct_l1_float32_recheck.json) | 通过 |
| sow_27 | TND | 43 条 | 32 | 4096 | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_27/attn_out_ct_l1.json) | [PASS](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/sow_27/final_state_ct_l1_float32_recheck.json) | 通过 |

## 四个 FLA 标杆异常用例

DUT 与 CPU golden 的两项输出均为有限值。下表是两者全量数据直接计算的相对 L2 误差 `‖DUT−golden‖₂ / ‖golden‖₂`，以及对应 FLA 张量的 NaN 数量。相对 L2 仅用于判断接近程度，CT 双标杆仍待有效的 FLA 输出。

| Case | attn_out 相对 L2 | final_state 相对 L2 | FLA attn_out NaN 数 | FLA final_state NaN 数 |
| --- | ---: | ---: | ---: | ---: |
| sow_07 | 0.2884% | 0.1692% | 983,296 | 16,384 |
| sow_13 | 0.2857% | 0.1669% | 163,840 | 32,768 |
| sow_19 | 0.2885% | 0.1833% | 4,307,968 | 114,688 |
| sow_20 | 0.2884% | 0.1733% | 199,680 | 131,072 |

对照已通过的 sow_01 和 sow_25，其注意力输出相对 L2 分别为 0.2883% 和 0.2886%，最终状态为 0.1694% 和 0.1678%。四例 DUT 与 CPU golden 的误差处于同一量级。 [全量诊断指标](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/dut_vs_cpu_diagnostic.json) · [通过用例对照](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/dut_vs_cpu_passed_controls.json)

## sow_08 显存阻塞

同 shape 实测 KDA 可执行，workspace 18.10 GiB，峰值分配约 32.16 GiB。GDN2 workspace 为 40.09 GiB，加上约 18.00 GiB 输入和 4.03 GiB 公开输出，总需求约 62.12 GiB，超过设备可用总容量约 61.28 GiB。GDN2 的两个 FP32 向量门增加了输入体积，当前实现还会整张转换输入布局，并分配未请求保存的辅助量。此例需要产出 DUT 后才能比较精度。 [显存分析及原始证据](../tests/atk/chunk_gdn2_fwd/MODEL_CASES_ANALYSIS_20261119.md)

## 其他实机精度回归

| 测试集 | 已验证范围 | 实际结果 |
| --- | --- | --- |
| A3 Stable 四布局与非连续输入 | BF16/FP16 × D64/D128 × BSND/BNSD/TND/NTD 连续输入 16 例，另有同四组 dtype/D 的非连续 NTD 4 例 | 20/20，220 项 CT L1 |
| A3 Stable raw-g | softplus/safe gate × BF16/FP16 × D64/D128 | 8/8，88 项 CT L1 |
| A3 Stable 额外分支 | 无初始状态 2 例，三算子选路 1 例 | 3/3，33 项 CT L1 |
| A3 C++ 前向融合 | BF16/FP16 × D64/D128，四布局各有代表例 | 各 dtype/D 的四布局检查通过，每组 44 项 |
| A3 BF16/D128 早期整算子 | C++ 四布局、Stable 定长/变长四布局及非连续 NTD | 13/13，143 项 CT L1 |
| A3 私有 Prepare | BF16/FP16 D64 各 5 例，覆盖 S0–S7 的阶段检查。两种 dtype 均另做正常执行与采数模式对比 | 两种 dtype 的阶段检查均通过，正常/采数各 60 项逐位一致 |
| A3 公开接口专项 | GVA、门 dtype、非连续初始状态及参数校验等 | 12 组契约检查通过，数值项使用 CPU FP64 混合容差 |
| CPU 标杆校验 | CPU chunk/WY 对逐 token 递推及固定版 FLA naive | 门 dtype 扩展矩阵 768 例，属于参考实现校验 |

Stable 前三行合计为 31 例、341 项，独立安装环境也有同规模结果。早期整算子、C++ 直调、阶段检查与 Stable 覆盖可能重叠。Stable 中的 `model13_noinitial` 使用独立输入，项目跑批的 sow_13 仍然等待有效 FLA 标杆。sow_27 另有 FP32 门输入的独立复测，两项输出均通过，`final_state` 也已按 FP32 复核。

[Stable 31 例明细](../fla/ops/ascendc/gdn2/docs/evidence/stable_myenv_a3_20261118.json) · [独立安装回归](../fla/ops/ascendc/gdn2/docs/evidence/stable_complete_representative_20261118.json) · [早期整算子](../fla/ops/ascendc/gdn2/docs/evidence/forward_summary_20261118.json) · [BF16/D128 融合与选路](../fla/ops/ascendc/gdn2/docs/evidence/forward_bf16_fused_routes_20261118.json) · [BF16/D64](../fla/ops/ascendc/gdn2/docs/evidence/forward_bf16_d64_20261118.json) · [FP16/D64](../fla/ops/ascendc/gdn2/docs/evidence/forward_fp16_d64_20261118.json) · [FP16/D128](../fla/ops/ascendc/gdn2/docs/evidence/forward_fp16_d128_20261118.json) · [BF16 D64 Prepare](../fla/ops/ascendc/gdn2/docs/evidence/prepare_bf16_d64_stages_20261118.json) · [FP16 D64 Prepare](../fla/ops/ascendc/gdn2/docs/evidence/prepare_fp16_d64_stages_20261118.json) · [BF16 正常/采数对照](../fla/ops/ascendc/gdn2/docs/evidence/prepare_bf16_d64_normal_vs_trace_20261118.json) · [FP16 正常/采数对照](../fla/ops/ascendc/gdn2/docs/evidence/prepare_fp16_d64_normal_vs_trace_20261118.json) · [接口契约](../fla/ops/ascendc/gdn2/docs/evidence/stable_contract_20261118.json) · [CPU 标杆矩阵](../fla/ops/ascendc/gdn2/docs/evidence/cpu_gate_dtype_matrix_20261117.json) · [sow_27 独立状态复核](../tests/atk/chunk_gdn2_fwd/runs/cannbot_gdn2_kda_quick_20261119_sow27_fp32_gates/sow_27_final_state_ct_l1_float32_recheck.json)

## 验证边界

目前已有 A3 开发期实机精度结果。项目书 27 例尚有 5 例待闭环，A2/A5 留存的是交叉构建记录，实机精度与正式 ATK 验收仍待验证。汇总以已留存的测试记录为准。
