# recurrent_gdn2

GDN-2 recurrent 前向（Ascend 950 / `--npu-arch 3510`，纯 Vector，AIV-only）。给定 `q/k/v/g/b/w` 与初始状态，逐 token 递推，输出 `out` 与终态。

## 支持范围

- `K = V = 128`；`q/k/v` 为 BF16，`g/b/w` 为 BF16 或 FP32（`b`、`w` 需同 dtype），状态为 FP32 或 BF16。
- 支持 BSND（4D）与 TND（3D，需要 `cu_seqlens`，含空序列）；`state_v_first` 两种状态布局；可选 `ssm_state_indices`（1D/2D）与 `num_accepted_tokens`。
- `use_qk_l2norm_in_kernel`、`use_gate_in_kernel`（softplus 或 `lower_bound ∈ [-5,0)`）、`use_bw_sigmoid_in_kernel` + `allow_neg_eigval`。
- `q/k/v/g/b/w` 支持外层非连续（最后一维需连续 `stride == 1`）。

## 接口与实现

- Python 入口：`fla_npu.ops.ascendc.npu_recurrent_gdn2`（短名 `recurrent_gdn2`）。
- 实现：`op_kernel/arch35/recurrent_gdn2.h`（单 kernel、单 Stage、workspace 0 B）；`op_host/` 为 OpDef / InferShape / Tiling。
- ACLNN：CANN 按 OpDef 生成的 Inner 两阶段接口（`aclnnInnerRecurrentGdn2GetWorkspaceSize` / `aclnnInnerRecurrentGdn2`）。

- [Python 与 ACLNN 接口](docs/api.md)
- [分核、UB 与 kernel 设计](docs/design.md)
- [ATK 用例](../../../../../tests/atk/recurrent_gdn2/README.md)
