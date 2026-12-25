# chunk_kda_fwd_fused

Ascend950 专用的 KDA 前向 chunk32 单 kernel 大融合算子（L0）。由
`aclnnChunkKdaFwdV2` 在 `chunk_size=32` 场景下路由调用（`l0op::KdaChunkForwardFused`），
不对最终用户直接暴露 aclnn 入口。

## 能力契约

- 平台：仅 Ascend950（DAV_3510）；其它 SoC 无实现，路由侧显式拒绝。
- dtype：q/k/v、attn_out 为 BF16；g/beta 为 FP32 或 BF16（两者同型，由路由侧统一）；
  a_log/dt_bias/initial_state/final_state 为 FP32。
- 形状：q/k 头连续 [H,T,K]，v [HV,T,V]，g [HV,T,K]，beta [HV,T]；K=V=128；
  HV % H == 0；a_log [HV_real] 且 HV % HV_real == 0；T > 0 任意（尾块核内钳制）。
- 布局：dense 由路由侧统一转置到头连续后传入；varlen 支持 BSND（`B=1`）、
  BNSD（`B=1`）、TND、NTD，经 cu_seqlens（int64，host ValueDepend 进 tiling）驱动，
  序列数由输入元数据决定，允许空序列；kernel 直接从 GM 读取 `cu_seqlens` 和每个任务的边界。
- 语义固定：chunk_size=32、核内 q/k L2 归一（epsilon 固定 1e-6，由 tiling 写入）、
  核内 beta sigmoid、safe_gate（lower_bound 经 sigmoid 下界）、exp2 gate。
- 状态：可选 initial_state / final_state（FP32，[任务头数,128,128] 拍平视图，
  varlen 时任务头 = 序列数 × HV）。

## Ascend950 调度

一个 block 处理同一序列的 1、2 或 3 个 value head。H1U2 对单头连续展开两步，
H2U1 和 H3U1 交错处理相邻 head。每头在 UB 常驻独立的 FP32 state。
支持 dense、变长、尾块、GVA、BF16/FP32 门控和可选的 FP32 状态读写。
详见[任务划分](../chunk_kda_fwd/docs/design.md#128-token-group-与任务划分)。

### 调度代码组织

在 [chunk32 目录](op_kernel/arch35/chunk_kda_fwd_fused/) 中，`chunk_kda_fwd_32.h` 按每个 block 分到的 head 数选择调度。
三种调度共用以下子任务，编译时通过 `Slots` 绑定各自的地址表。

| 文件 | 职责 |
| --- | --- |
| `cube_ops.h` | Cube 矩阵乘、L1 到 L0 搬运和 Fixpipe 写回 |
| `vector_ops.h`、`resident_head.h` | Vector 子任务、FP32 常驻状态与输入输出处理 |
| `data_move.h` | Vector 侧 UB 到 L1 和 GM 的搬运 |
| `schedule_sync.h` | 跨核等待和事件相位切换 |

`h1u2/`、`h2u1/`、`h3u1/` 各自维护三份文件。`layout.h` 定义 UB、L1 和 L0 槽位，
`cube_schedule.h` 和 `vector_schedule.h` 中的 `Step()` 决定子任务、预取和同步的顺序。
例如 H1U2 可将 QD、KD 提前搬到 L0A，等 state 就绪后再搬到 L0B。

## 输出

| 输出 | dtype | 说明 |
| --- | --- | --- |
| attn_out | BF16 | V2 直接写 BSND/TND，L0 也支持头连续输出 |
| final_state | FP32，可选 | 缺省时按"未请求"处理，kernel 不写 |

不提供 gk/Aqk/Akk/w/u/qg/kg/v_new/h 等中间量导出；V2 的反向保存值出口
（q_hat/k_hat/q_rstd/k_rstd/beta_eff）在本算子无意义，路由侧显式拒绝。

## 源码位置

- `op_host/chunk_kda_fwd_fused_def.cpp`：窄接口原型（默认 TilingKey）。
- `op_host/chunk_kda_fwd_fused_tiling.cpp`：契约校验与 TilingData 填充。
- `op_host/op_api/chunk_kda_fwd_fused.cpp`：`l0op::KdaChunkForwardFused`
  （Exp(a_log) 预处理 + cu_seqlens 转 tensor + 发射）。
- `op_kernel/chunk_kda_fwd_fused.cpp`：薄入口；实现位于
  `op_kernel/arch35/chunk_kda_fwd_fused/`（AIC/AIV 双角色单 kernel）。

调用链：`aclnnChunkKdaFwdV2`（chunk_size=32 分支，见
`fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp`）
→ `l0op::KdaChunkForwardFused` → `ChunkKdaFwdFused`。
