# recurrent_gdn2

## 支持范围

GDN-2 recurrent 前向（Ascend 950，`--npu-arch 3510`，纯 Vector）。给定 `q/k/v/g/b/w` 与初始状态，逐 token 递推，输出 `out` 与终态。

- `K = V = 128`；`q/k/v/o` 为 BF16；`g/b/w` 为 BF16/FP32；`state/final_state` 为 FP32/BF16；`A_log` 为 FP32；`dt_bias` 为 FP32/BF16。
- 支持 BSND/TND、`cu_seqlens` 变长（含空序列）、`state_v_first` 两种状态布局、`ssm_state_indices`（1D/2D MTP）、`num_accepted_tokens`、`use_qk_l2norm_in_kernel`、`use_gate_in_kernel`（softplus / lower-bound）、`use_bw_sigmoid_in_kernel` + `allow_neg_eigval`。
- `q/k/v/g/b/w` 支持外层非连续（尾轴连续 `stride_d == 1`）。

- [Python 与 ACLNN 参数、步长及别名约定](docs/api.md)
- [分核策略、Stage 0 流水与 UB 分区](docs/design.md)
- [精度与接口用例](../../../../../tests/atk/recurrent_gdn2/test_recurrent_gdn2.py)
