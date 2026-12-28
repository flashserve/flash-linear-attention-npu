# ChunkGatedDeltaRuleFwd

## 功能

`ChunkGatedDeltaRuleFwd` 实现 Gated Delta Rule 的分块前向计算。调度在三段式路径（依次调度
`ChunkGatedDeltaRuleFwdPrepare`、`ChunkFwdH` 和 `ChunkFwdO`，三个阶段统一使用调用方传入的 `useExp2`）
与原 Phase6 kernel 之间选择，A2/A3 与 A5 都存在三段式路径；仅当形状契约不满足时才回退原 Phase6 kernel
（A2/A3 还要求未携带任何扩展开关），A 可按需输出。
新路径不支持的参数组合在 ACLNN 参数校验阶段报错。当前实现支持定长和变长序列、GVA、可选初始状态
以及可选最终状态输出。

### 路由选择

| 路径 | 设备 | 选择条件 |
| --- | --- | --- |
| 三段式路径 | A2/A3 | BF16、`K=V=128`、`chunkSize=64`、四维输入、layout `BNSD/NTD/BSND/TND`、`Hv` 能被 `Hk` 整除、变长序列无空序列。扩展开关（`useQkL2norm`、gate-in-kernel、beta sigmoid、`allowNegEigval`、`hOut`、`stateVFirst`）由该路径承载；`useExp2=true`、`allowNegEigval=true` 且未提供 `betaEffOutOptional` 均返回参数错误；契约不满足时携带任何开关直接返回参数错误 |
| 三段式路径 | A5 | BF16、`K=V=128`、`chunkSize=64`、四维输入、`Hv/Hk in [1,16]`；layout 与扩展开关不参与选择，`useExp2=true/false`、`useQkL2norm=true/false` 均支持 |
| 原 Phase6 kernel | A2/A3 | 不满足三段式路径契约、未携带任何扩展开关、layout `BNSD/NTD/BSND/TND`；`BSND/TND` 由 kernel 按 token-major 直读 |
| 原 Phase6 kernel | A5 | 不满足三段式路径形状契约（如 FP16、`V=256`、`chunkSize=128`、`Hv/Hk>16`）、layout `BNSD/NTD`；布尔开关与 aLog/dtBias 落入该回退路径时被忽略且不报错，扩展输出（q_hat/k_hat/两个 rstd/beta_eff/h）非空时仍返回参数错误 |

用于精度对比的公开算子链依次由以下算子组成：

1. `ChunkLocalCumsum`（`chunk_local_cumsum`）；
2. `ChunkScaledDotKkt`（`chunk_scaled_dot_kkt`）；
3. `SolveTri`（`solve_tri`）；
4. `RecomputeWUFwd`（`recompute_w_u_fwd`）；
5. `ChunkFwdH`（`chunk_fwd_h`）；
6. `ChunkFwdO`（`chunk_fwd_o`）。

融合 kernel（原 Phase6 kernel 与 `chunkSize=16/32` 独立 kernel）内部实现上述等价计算阶段，
不调用或链接这些公开算子的 ACLNN 实现；三段式路径中的 `ChunkFwdH`、`ChunkFwdO` 直接复用
对应公开算子。公开算子链整体只作为 ATK 精度标杆使用。

## 输入

令 `B` 为物理 batch size，`Hk` 为 q/k 头数，`Hv` 为 v 头数，`T` 为 token 数，
`K=128`，`V` 为 value 维度，`N` 为逻辑序列数。

| 名称 | 必选性 | Shape/Dtype | 说明 |
| --- | --- | --- | --- |
| `q` | 必选 | 由 `layout` 决定；FP16/BF16 | Query |
| `k` | 必选 | 与 q 同 shape/dtype | Key |
| `v` | 必选 | 由 `layout` 决定；与 q 同 dtype | Value |
| `g` | 必选 | `[B,T,Hv]`；FP32 或与 q 同 dtype | 门控值，固定为 sequence-major |
| `beta` | 必选 | 与 g 同 shape；FP32 或与 q 同 dtype | Delta 系数 |
| `aLogOptional` | 三段式路径可选 | `[Hv]`；FP32/FP16/BF16 | 开启 raw gate 时的必选参数。C64 三段式 Prepare 消费，对应 Python `a_log`。 |
| `dtBiasOptional` | 三段式路径可选 | `[Hv]`；FP32/FP16/BF16 | 开启 raw gate 时的可选偏置。提供时要求 `aLogOptional` 非空，缺省为零。 |
| `initialStateOptional` | 可选 | `stateVFirst=false` 时为 `[N,Hv,K,V]`，否则为 `[N,Hv,V,K]`；FP32 或与 q 同 dtype | 初始状态 |
| `cuSeqlensOptional` | 可选 | `[N+1]`；INT64 | 变长序列累计长度，需与 `chunkIndicesOptional` 同时提供 |
| `chunkIndicesOptional` | 可选 | `[2*Nc]`；INT64 | canonical sequence-major chunk 索引 |

四种 QKV 布局均使用四维输入：`BNSD/NTD=[B,H,T,D]`，
`BSND/TND=[B,T,H,D]`。`Hv` 必须能被 `Hk` 整除。变长模式使用物理 `B=1`，`cuSeqlensOptional` 必须从 0 开始、
以 `T` 结束且单调不降；A2/A3 三段式路径额外要求严格递增（不支持空序列）——不携带扩展开关时空序列调用
回落 Phase6 路径，携带扩展开关时返回参数错误。

## 输出

| 名称 | 必选性 | Shape/Dtype | 说明 |
| --- | --- | --- | --- |
| `oOut` | 必选 | `[B,T,Hv,V]`（BSND）；与 q 同 dtype | 前向输出固定使用 sequence-major 布局 |
| `finalStateOutOptional` | 可选 | 末两维由 `stateVFirst` 决定；与初始状态同 dtype，无初始状态时为 FP32 | 是否为空直接决定是否计算并输出最终状态 |
| `gCumsumOutOptional` | 可选 | 与 g 同 shape；FP32 | chunk 内门控累加结果；为空时使用内部临时张量 |
| `aOutOptional` | 可选 | `[B,Hv,T,chunkSize]`；与 q 同 dtype | 系数矩阵；为空时使用内部临时张量 |
| `qHatOutOptional`、`kHatOutOptional` | 三段式路径可选 | 与 q/k 相同 | L2Norm 结果 |
| `qRstdOutOptional`、`kRstdOutOptional` | 三段式路径可选 | 固定 `[B,Hk,T]`；FP32 | L2Norm rstd |
| `betaEffOutOptional` | 三段式路径可选 | 与 beta 同 shape；FP32 | 非空时启用并输出 beta sigmoid |
| `hOutOptional` | 三段式路径可选 | `stateVFirst=false` 时末两维为 `[K,V]`，否则为 `[V,K]`；与 q 同 dtype | 分块状态 |

Python 稳定入口固定返回
`(o, final_state, g_cumsum, A, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd)` 十元组。
`disable_recompute` 同时决定 g_cumsum、A 和 q_hat、k_hat、两个 rstd。为 `false` 时这六项为 None。
为 `true` 且核内做了 L2 时，q_hat/k_hat 是新分配的归一化结果，shape/layout/dtype 与输入一致，
q_rstd/k_rstd 为 FP32 `[B,Hk,T]`，不随 layout 改变。`chunkSize=64/128` 且 `true`、关闭核内 L2 时，
q_hat/k_hat 是原始 q/k 的别名，两个 rstd 为 None。BF16 `chunkSize=16/32` 不能关闭核内 L2。
旧六项解包调用需要迁移。rstd 的头数为 Hk，不扩展到 Hv；变长模式使用物理 batch/token 维度。
`output_final_state`、`use_beta_sigmoid_in_kernel` 和 `return_intermediate_states`
分别控制 final_state、beta_eff 和 h 是否为 None，这三项不看 `disable_recompute`。
h 的 shape 为 dense `[B,NT,Hv,K,V]`，带 cu_seqlens 的 packed 为 `[1,total_NT,Hv,K,V]`；
`state_v_first=True` 时末两维为 `[V,K]`。A2/A3 与 A5 三段式路径导出遵循此契约，旧融合路径仍不导出 h。
DAV_2201 的 C64 Python 入口在推理时支持 FP16、BF16、FP32 的等宽 32/60/64/100/128，
并按逻辑 K/V 和状态布局返回各分块起点。packed 各段必须非空，未传入 `chunk_indices`
时按 `cu_seqlens` 生成。推理导出在 `torch.no_grad()` 或 `torch.inference_mode()` 下调用。

`g/beta` 固定以 BSN 输入，在 ACLNN 内转为 BNS；任一输入为 FP32 时，
另一个先提升为 FP32。两个输入均为主 dtype 时：A5 保留该 dtype，后续分支支持范围不变；
A2/A3 统一提升为 FP32 计算（三段式路径与 Phase6 路径均如此）。
Python 在 C64 三段式通过 `use_gate_in_kernel=True` 启用 raw gate，并接收长度为 Hv 的
`a_log` 和可选 `dt_bias`。此时 `g` 为 logits，Prepare 在 FP32 中计算
`g_act = -exp(a_log) * softplus(g + dt_bias)`，随后按 chunk 累加。训练保留 FP32
`g_cumsum` 和原始 logits。关闭 raw gate 时输入 `g` 为已激活的 log-space 门控。

## 属性

| 名称 | 当前支持范围 | 说明 |
| --- | --- | --- |
| `layout` | 原 Phase6 路径在 A5 支持 `BNSD/NTD`、在 A2/A3 额外支持 `BSND/TND`（token-major 直读）；三段式路径支持 `BNSD/BSND/NTD/TND` | q/k/v 的输入布局；BSND/TND 输入在拼接路径内转为 head-first，o 固定输出 BSND |
| `scale` | 通常为 `K**-0.5` | Query 缩放因子 |
| `chunkSize` | `16`、`32`、`64`、`128` | 分块大小，16 仅 A2/A3 |
| `useExp2` | 三段式路径支持：A5 为 `true/false`，A2/A3 仅 `false`（`true` 报错） | 只控制门控累计和后续状态、输出阶段使用 `exp2` 或 `exp`，三个小算子均按新路径规格选择优化实现 |
| `useQkL2norm` | 三段式路径支持 `true/false`（A2/A3 与 A5） | true 时由 prepare 生成归一化 Q/K；false 时 H/O 直接使用输入 Q/K。BF16 C16/C32 必须为 true，FP32 C16/C32 必须为 false |
| `isOutL2norm` | 算子定义缺省 `false`；公开入口不单独暴露 | BF16 C16/C32 是否把 L2 结果写出，由 `disable_recompute` 决定。`true` 时写出 q_hat、k_hat 和两个 rstd |
| `allowNegEigval` | 三段式路径支持（A2/A3 与 A5） | 为 true 时必须提供 `betaEffOutOptional` |
| `stateVFirst` | 三段式路径支持 `true/false`（A2/A3 与 A5） | 控制初始状态、分块状态和最终状态的末两维采用 `[V,K]` 或 `[K,V]` |

当前未实现的扩展组合在 A2/A3 上会返回参数错误，不会静默忽略；A5 上扩展开关仅在满足
形状契约的三段式路径内生效——布尔开关与 aLog/dtBias 落入 Phase6 回退路径时被忽略且不报错，
扩展输出（q_hat/k_hat/两个 rstd/beta_eff/h）非空时仍返回参数错误。

## 支持范围

- A2（`ascend910b`）、A3（`ascend910_93`）、A5（`ascend950`）。
- 原 Phase6 路径支持 FP16、BF16，`K=128`、`V=128/256`、`chunkSize=64/128`。
- A2/A3 C64 Phase6 支持 `K=V=32/64`。Python 稳定入口将 `K=V=60/100` 对齐到 `64/128`，并按逻辑宽度裁剪输出。
- A5 三段式路径支持 `useExp2=true/false`、`useQkL2norm=true/false`、gate-in-kernel（`aLogOptional`/`dtBiasOptional`）、BF16、`K=V=128`、`chunkSize=64`、`Hv/Hk in [1,16]`。
- DAV_2201 的 Python 稳定入口支持 C64 基础 FP16/BF16 等宽 `K=V=32/60/64/100/128` 的 V-first 初态和末态。内部沿用状态布局适配，返回的 A 和累计 gate 与 K-first 合同一致。新增布局适配路径的 packed 前向要求各段非空。
- A2/A3 三段式路径支持 BF16、`K=V=128`、`chunkSize=64`、`Hv` 能被 `Hk` 整除、变长序列无空序列；`useQkL2norm`、gate-in-kernel（`aLogOptional`/`dtBiasOptional`）、beta sigmoid（`betaEffOutOptional`）、`allowNegEigval`（须提供 `betaEffOutOptional`）、`hOutOptional`、`stateVFirst` 均支持；`useExp2` 仅支持 `false`。
- DAV_2201 C64 三段式路径支持 FP16 Q/K/V 搭配核内 Q/K L2Norm、beta sigmoid 或 raw gate。三项可组合。使用自然指数，packed 各段非空。Python 稳定入口支持 `K=V=32/60/64/100/128` 及 K-first、V-first 状态。小宽度在计算前补零到 128，输出和归一化 Q/K 裁回逻辑宽度，FP32 rstd 保持 `[B,Hk,T]`。
- DAV_2201 的 C64 稳定入口对上述等宽 FP16/BF16 规格可接收 FP32 beta logits。开启 sigmoid 时返回 FP32 有效 beta，形状为 `[B,T,Hv]`。它包含 `allow_neg_eigval` 选择的倍数，且不受 `disable_recompute` 影响。
- DAV_2201 的 Python 稳定入口支持 FP16 C64 混合空段 packed 输入，至少保留一个非空段。
- A2/A3 的 C16 与 C32 共用融合核。每块独立计算门控前缀和及下三角逆矩阵，状态跨块传递。内部 32 行计算面板的无效行补零，公开 A 的形状为 `[B,Hv,T,chunkSize]`。C16 每 16 个 token 导出一次块首状态，空段不占块。
- A2/A3 C16、C32 的 o 按 BSND 写出，支持四维 BSND 和等长一维底层存储。非连续输出先写连续暂存，再按原视图回填。packed 导出块首状态时，每个向量执行单元沿序列递增维护块偏移，空段不增加偏移。
- FP32 `chunkSize=16/32` 在 A2/A3 上支持定长 BNSD/BSND、K-first、`K=V=32`。q/k 已归一化，beta 已激活，g 使用自然对数。q/k/v/g/beta 和可选初态均为 FP32。关闭核内激活、核内归一化和中间状态导出。每组核用 56 KiB 工作区，按 chunkSize 个 token 递推。仅前向不导出缓存时，Hv 必须是 Hk 的正整数倍。开启 `disable_recompute` 导出训练缓存时要求 `1 ≤ Hv/Hk ≤ 16`，保存 FP32 累计 gate 和 A，返回 q/k 别名，两个 rstd 均为空。
- BF16 `chunkSize=16` 支持 A2、A3，`chunkSize=32` 支持 A2、A3 和 A5，分别走 arch22 和 arch35 独立融合 kernel。限制为 BF16 的 q/k/v/beta/o、FP32 的 g、`K=V=128`，并且必须 `useExp2=false`、`useQkL2norm=true`、核内 beta sigmoid。`allowNegEigval` 与 `stateVFirst` 均可为 true/false；前者为 true 时使用 `2*sigmoid(beta)`。layout 支持 `BNSD/BSND/NTD/TND`：BSND/TND 的 q/k/v 在 ACLNN 转为 head-major 后进核，g/beta 由 `[B,T,Hv]` 转为 `[B,Hv,T]` 后进核，o 固定 BSND。aLog/dtBias 必须为空。稳定入口仍返回十元组。支持 MHA、GVA（`Hv` 能被 `Hk` 整除）、定长和变长，变长要求物理 `B=1`。初始状态可选，dtype 为 BF16 或 FP32：无初始状态或 FP32 初始状态时最终状态为 FP32，BF16 初始状态时最终状态为 BF16。
  A2/A3 上每条序列的每个 V 头独立维护 FP32 状态。通常每组核分配 256 KiB 工作区。当序列数乘 V 头数不超过 8、T 至少为 4096 且还有可用核时，单次 kernel 内并行准备分块、按序更新状态、并行计算输出。此时最多保留 256 个分块，额外工作区为 64 MiB，与总序列长度无关。
- 支持 MHA、GVA、定长和变长序列。
- A2/A3 使用 `arch22` 私有实现，A5 使用 `arch35` 私有实现；两套架构代码隔离维护。

### `disable_recompute`

`disable_recompute` 决定是否交出 g_cumsum、A 和 q_hat、k_hat。

- BF16 `chunkSize=16/32` 不能关闭核内 L2。`false` 时 g_cumsum、A、q_hat、k_hat 和两个 rstd 为 None；`true` 时这些都是新分配的张量。
- `chunkSize=64/128`：`false` 时同样为 None。`true` 时交出 g_cumsum 和 A；`useQkL2norm=true` 时 q_hat、k_hat 和两个 rstd 新分配，`useQkL2norm=false` 时 q_hat、k_hat 是输入 q、k 的别名，两个 rstd 为 None。

## 验证

ATK 用例和执行说明位于
[`tests/atk/chunk_gated_delta_rule_fwd`](../../../../../../tests/atk/chunk_gated_delta_rule_fwd/README.md)。
精度双标杆分别使用融合算子、上述公开算子链和 FP64 recurrence，并在相同冻结输入上比较结果。

## 归一化结果导出与反向复用

归一化沿用 prepare 的公式：`rstd = rsqrt(sum(x**2, dim=-1) + 1e-6)`，
`hat = cast(x * rstd, input_dtype)`。`chunkSize=64/128` 且 `disable_recompute=true`、关闭 `useQkL2norm` 时，hats 与原始输入共享对象及存储。`disable_recompute=false` 时 q_hat、k_hat 和两个 rstd 是 None，不是输入别名。BF16 `chunkSize=16/32` 不能关闭核内归一化，公开 hats 只在 `disable_recompute=true` 时分配。
反向传入返回的 hats/rstd 和与前向一致的归一化开关，返回的 dq/dk 对应归一化前的原始输入。

ACLNN 参数数量和顺序不变；关闭归一化时四个可选输出 descriptor 仍为空。
开启时从 prepare 的内部结果导出 hats，rstd 直接按 `[B,Hk,T]` ViewCopy，不再随 sequence-major 布局转置。
BSND/TND 的旧 `[B,T,Hk]` rstd 输出 descriptor 不再接受。
内部 prepare → H → O DAG、workspace、UB/L1 布局及同步均不变；公开输出由调用方持有。

### 直接串联示例

以下代码使用调用方准备的 BSND Q/K/V、BSN g/beta 及上游梯度 d_o，K=V=128、chunk_size=64。
示例保持 `disable_recompute=True`。`use_qk_l2norm` 可取 True 或 False；关闭核内 L2 时，返回的 q_hat/k_hat 就是原始输入。`disable_recompute=False` 时这四项为 None。

```python
from fla_npu.ops.ascendc import (
    npu_chunk_gated_delta_rule_fwd,
    npu_chunk_gated_delta_rule_bwd,
)

use_qk_l2norm = True
scale = q.shape[-1] ** -0.5
(o, final_state, g_cumsum, A, beta_eff, h,
 q_hat, k_hat, q_rstd, k_rstd) = npu_chunk_gated_delta_rule_fwd(
    q, k, v, g, beta,
    layout="BSND", scale=scale, chunk_size=64, use_exp2=True,
    use_qk_l2norm_in_kernel=use_qk_l2norm,
    disable_recompute=True, output_final_state=True,
)
torch.npu.synchronize()
print("FWD_DONE", flush=True)

(dq, dk, dv, d_beta, d_g, dh0, d_a_log, d_dt_bias) = npu_chunk_gated_delta_rule_bwd(
    q_hat, k_hat, v, g_cumsum, beta, A, d_o, scale,
    layout="BSND", chunk_size=64, use_exp2=True,
    use_qk_l2norm_in_kernel=use_qk_l2norm,
    q_rstd=q_rstd, k_rstd=k_rstd,
)
torch.npu.synchronize()
print("BWD_DONE", flush=True)
```
