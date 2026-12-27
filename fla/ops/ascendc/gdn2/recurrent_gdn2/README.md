# recurrent_gdn2

## 功能

GDN-2 recurrent 前向算子（Ascend 950 / `--npu-arch 3510`，纯 Vector、AIV-only、单 Stage、workspace 0 B）。给定 `q/k/v/g/b/w` 与可选初始状态 `initial_state`，在单核 UB 内完成逐 token 预处理（可选 Q/K L2Norm、门控 softplus 或 `lower_bound` sigmoid、`b/w` sigmoid 与 `allow_neg_eigval`）与零转置 RegBase FMA 递推，输出 `attn_out` 与可选终态。

## 输入

| 参数名 | 必选/可选 | dtype | Shape（BSND / TND） | 说明 |
| --- | --- | --- | --- | --- |
| `q` (`query`) | 必选 | BF16 | `[B, T, HK, K]` / `[T_total, HK, K]` | 查询张量，`K = 128`，尾维连续 |
| `k` (`key`) | 必选 | BF16 | `[B, T, HK, K]` / `[T_total, HK, K]` | 键张量，`K = 128`，尾维连续 |
| `v` (`value`) | 必选 | BF16 | `[B, T, HV, V]` / `[T_total, HV, V]` | 值张量，`V = 128`，`HV = HK * G`，尾维连续 |
| `g` | 必选 | BF16 / FP32 | `[B, T, HV, K]` / `[T_total, HV, K]` | 衰减门控输入，尾维连续 |
| `b` | 必选 | BF16 / FP32 | `[B, T, HV, K]` / `[T_total, HV, K]` | 擦除门控输入（与 `w` 同 dtype），尾维连续 |
| `w` | 必选 | BF16 / FP32 | `[B, T, HV, V]` / `[T_total, HV, V]` | 写入门控输入（与 `b` 同 dtype），尾维连续 |
| `initial_state` | 可选 | FP32 / BF16 | `[S, HV, K, V]` 或 `[S, HV, V, K]` | 初始状态池；`nullptr`/`None` 表示 UB 内零初始化（额外 HBM 为 0 B），内层 2D 连续 |
| `cu_seqlens` | 可选 | INT32 / INT64 | `[N + 1]` | 变长序列累积长度（3D 必传；4D 仅 `B == 1` 可传） |
| `ssm_state_indices` | 可选 | INT32 / INT64 | `[N]` 或 `[N, width]` | 状态池 slot 索引（1D/2D MTP） |
| `A_log` | 可选 | FP32 | `[HV]` | `use_gate_in_kernel=true` 且 `lower_bound==0` 时必传 |
| `dt_bias` | 可选 | BF16 / FP32 | `[HV, K]` | `use_gate_in_kernel=true` 时可选偏置 |
| `num_accepted_tokens` | 可选 | INT32 / INT64 | `[N]` | 2D MTP 接受步数（前置 `ssm_state_indices != None`） |

## 输出

| 参数名 | 必选/可选 | dtype | Shape | 说明 |
| --- | --- | --- | --- | --- |
| `attn_out` (`out`) | 必选 | BF16 | 同 `v` | 逐 token 递推输出，全维度连续 |
| `initial_state_out` | 可选 | 同 `initial_state` | 同 `initial_state` | 仅 `inplace_final_state=true` 时传入并与 `initial_state` 共享存储 |
| `final_state` | 可选 | FP32 / BF16 | `[S, HV, K, V]` 或 `[S, HV, V, K]` | 仅 `output_final_state=true && !inplace_final_state` 时输出终态 |

## 属性

- `scale`（float，默认 `1/sqrt(128)`）：`q` 缩放系数，须为有限浮点数。
- `output_final_state`（bool，默认 `false`）：是否输出终态。
- `inplace_final_state`（bool，默认 `false`）：是否原地写回 `initial_state`（为 `true` 时要求 `initial_state` 非空）。
- `use_qk_l2norm_in_kernel`（bool，默认 `false`）：是否在核内对 `q/k` 做 L2 归一化（`eps = 1e-6`）。
- `use_gate_in_kernel`（bool，默认 `false`）：是否在核内计算对数衰减门控。
- `use_bw_sigmoid_in_kernel`（bool，默认 `false`）：是否在核内对 `b/w` 做 Sigmoid。
- `allow_neg_eigval`（bool，默认 `false`）：`use_bw_sigmoid_in_kernel=true` 时仅对 `b` 乘 2。
- `lower_bound`（float，默认 `0.0` / Python `None`）：`0.0` 走 softplus；`[-5.0, 0.0)` 走下界 Sigmoid。
- `state_v_first`（bool，默认 `false`）：`false` 为 `[S, HV, K, V]`，`true` 为 `[S, HV, V, K]`。

## 支持范围

- 平台：仅 `ascend950`（dav-3510）。
- 维度：`K = V = 128`，`HK ∈ [1, 64]`，`HV = HK * G` 且 `G ∈ [1, 16]`，`totalTokens > 0`。
- 布局：4D BSND 与 3D TND（及 4D `B == 1` + `cu_seqlens`）；`q/k/v/g/b/w` 支持外层非连续（尾维 `stride == 1`），`attn_out` 全维连续，状态内层 2D 连续。
- 类型：`q/k/v/attn_out` 为 BF16；`g` 为 BF16/FP32；`b/w` 同为 BF16 或同为 FP32；状态为 FP32/BF16。

## 已知限制

- 不支持 `ascend910b`（A2/A3）与 `ascend950` 以外平台。
- `b` 与 `w` 必须同 dtype；`K`、`V` 固定为 128。
- 变长模式下允许 batch 内存在部分空序列（`cu_seqlens[i] == cu_seqlens[i+1]`），但 `totalTokens == 0`（全空 batch）在 host tiling 阶段拦截报错。

## 接口与文档

- Python 入口：`fla_npu.ops.ascendc.npu_recurrent_gdn2`（短名 `recurrent_gdn2`）。
- ACLNN 接口：`aclnnInnerRecurrentGdn2GetWorkspaceSize` / `aclnnInnerRecurrentGdn2`。
- [Python 与 ACLNN 接口](docs/api.md)
- [分核、UB 与 kernel 设计](docs/design.md)
- [ATK 用例](../../../../../tests/atk/recurrent_gdn2/README.md)
