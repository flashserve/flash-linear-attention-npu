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

## 输出

| 输出 | dtype | 说明 |
| --- | --- | --- |
| attn_out | BF16 | 头连续 [HV,T,V]（路由侧负责转置回公开布局） |
| final_state | FP32，可选 | 缺省时按“未请求”处理，kernel 不写 |
| aqk/akk | BF16，可选 | 头连续 [HV,T,32]，公开 dense 输出由路由侧转成 [B,HV,T,32] |
| gk | FP32，可选 | 逐 token 的 `cumsum(gate)/ln(2)`，头连续 [HV,T,K] |
| qg | BF16，可选 | 核内归一化 q 乘逐 token 累积 gate 和公开 `scale`，头连续 [HV,T,K] |
| kg | BF16，可选 | 核内归一化 k 乘 chunk 末到当前 token 的反向累积 gate，头连续 [HV,T,K] |
| v_new | BF16，可选 | `u-w@previous_state`，由 y1/y2 L0C 随路 NZ2ND 导出，头连续 [HV,T,V] |
| h | BF16，可选 | 每个 chunk 更新前的状态，dense 为 [B,N_c,HV,K,V]，packed varlen 为 [N_c,HV,K,V] |
| q_hat / k_hat | BF16，可选 | 归一化的 q/k，按 query head 排列 [H,T,K] |
| q_rstd / k_rstd | FP32，可选 | 每行归一化因子 [H,T] |
| beta_eff | FP32，可选 | sigmoid(beta)，按 value head 排列 [HV,T] |

三条路径共用 H2U1 和 H1U2 混合调度，均不导出 `w/u`。Python 按下表选择路径。

| TilingKey | 调用条件 | 导出的中间量 |
| --- | --- | --- |
| 0 | `torch.inference_mode()` 下未请求分块状态或反向缓存 | 无 |
| 1 | `disable_recompute=True`、`return_intermediate_states=True` 或传入任一反向保存值输出张量 | `Aqk/Akk` 及调用方请求的中间量 |
| 2 | 其余情况，包括默认的训练重计算和 `torch.no_grad()` | 仅 `Aqk/Akk` |

`output_final_state` 不影响路径选择。各输出条件见 [Python 返回值](../chunk_kda_fwd/docs/api.md#返回)。

## Direct Launch

[示例](examples/test_direct_chunk_kda_fwd_fused.cpp) 依次调用三个入口。调用方按上表预分配输出缓冲区。

| 入口 | 对应 TilingKey | 中间输出 |
| --- | --- | --- |
| `chunk_kda_fwd_fused_direct` | 0 | 无 |
| `chunk_kda_fwd_fused_scores_direct` | 2 | `aqk, akk` |
| `chunk_kda_fwd_fused_export_direct` | 1 | `aqk, akk, gk, qg, kg, vNew, h`，可另存五个反向张量 |

全量导出时，若需要 `qHat, kHat, qRstd, kRstd, betaEff`，在拷贝 tiling 前设置
`plan.tiling.exportSavedValues = 1` 并提供全部五个地址。默认值为 0，这五个地址可传 `nullptr`。

## 源码位置

- `op_host/chunk_kda_fwd_fused_def.cpp`：算子原型。
- `op_host/chunk_kda_fwd_fused_tiling.cpp`：契约校验与 TilingData 填充。
- `op_host/op_api/chunk_kda_fwd_fused.cpp`：`l0op::KdaChunkForwardFused`
  （Exp(a_log) 预处理 + cu_seqlens 转 tensor + 发射）。
- `op_kernel/chunk_kda_fwd_fused.cpp`：薄入口；实现位于
  `op_kernel/arch35/`（AIC/AIV 双角色单 kernel）。

调用链：`aclnnChunkKdaFwdV2`（chunk_size=32 分支，见
`fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp`）
→ `l0op::KdaChunkForwardFused` → `ChunkKdaFwdFused`。
