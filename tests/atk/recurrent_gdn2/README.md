# recurrent_gdn2 精度与接口用例

单算子用例直接调用 [recurrent_gdn2.py](../../../fla/ops/ascendc/gdn2/recurrent_gdn2/op_kernel/recurrent_gdn2.py) 的公开 Python 入口，与同文件的 FP32 PyTorch 标杆逐项比对。

## 覆盖

| # | 用例 | 覆盖 |
| --- | --- | --- |
| 1 | `1_kfirst_basic_gqa_bf16` | K-first 状态、GQA、bf16 gate、use_qk_l2norm |
| 2 | `2_vfirst_basic_gqa_fp32` | V-first 状态、fp32 gate |
| 3 | `3_full_fused_softplus_null_init` | softplus、A_log/dt_bias、bw sigmoid、allow_neg_eigval、零初态 |
| 4 | `4_lower_bound_no_alog_inplace` | lower_bound sigmoid、inplace 终态 |
| 5 | `5_varlen_3d_empty_seq` | 3D 变长 + 空序列 |
| 6 | `6_mtp_2d_3bank_async` | 2D `ssm_state_indices` + `num_accepted_tokens`（3-Bank 逐步写回） |
| 7 | `7_bf16_state_zero_extra_ub` | bf16 状态 |
| 8 | `8_host_contract_validation` | Host 参数校验（4 组非法输入） |
| 9 | `9_e1_bv128_inplace_transpose_full_flags` | BV=128 长序列原地转置 + 全开关 |
| 10 | `10_e2_non_contiguous_tail_stride_d_ne_1` | 尾轴非连续（stride_d != 1） |
| — | 特性回归 | 见上述用例；`state_v_first`、`lower_bound`、`A_log`/`dt_bias`、`allow_neg_eigval` |

## 执行

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python tests/atk/recurrent_gdn2/test_recurrent_gdn2.py
```

通过标准：10 个用例均 `[PASS]`，末尾打印 `ALL 10 TEST CASES PASSED`。误差阈值：默认为 `out/ht max_abs <= 2e-2`（bf16 state 用例 `3e-2`）。
