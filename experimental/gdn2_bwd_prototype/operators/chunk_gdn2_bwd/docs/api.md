# chunk_gdn2_bwd 接口与支持域

> 本文记录原型直调接口。训练调用的公开接口见 [ChunkGdn2Bwd](../../../../../fla/ops/ascendc/gdn2/chunk_gdn2_bwd/docs/api.md)。

本轮已交付反向方案、唯一 CPU 标杆及 A3 直调首实现，当前进入 validation。依据用户压缩包，采用 A3 先行、A5 后移植；说明书同时含 A2/A5 与正向任务，本轮未扩成正向实现。主路径为显式 dA→J→D 标准 WY，加 Inter 和逐对求和的 intra-rest。没有引入包内明确排除的其他研究路线。

## 公开数学入口

唯一可编辑数学源为 `tests/atk/chunk_gdn2_bwd/scripts/reference.py` 中的 `gdn2_backward`。返回固定九位置 tuple：

```python
(dq, dk, dv, db, dwg, dg, dh0, dA_log, ddt_bias)
```

前七项总返回完整张量；未请求 dh0 的设备适配可不分配/不写该位置，CPU 始终返回以便验证。非 RAW 模式最后两项为 None；RAW 无 dt_bias 时仅最后一项为 None。不得把缺省 h0 的 dh0 当零：它是对假想零初态的导数，适配层决定是否返回给调用者。

| 参数 | 形状/数据类型 | 契约 |
| --- | --- | --- |
| q,k,b,g | dense `[B,T,H,DK]` 或 packed `[Ttotal,H,DK]` | 等 head；q/k 为前向保存的归一化结果，b 为 effective erase gate |
| v,wg,dO | 相同 token/head，末维 DV | wg 为已激活 write gate，dO 是完整输出梯度 |
| q,k,v,dO | BF16 主配置；FP32 验证配置 | 矩阵用值在设备端升 FP32；不改变 API 输入 |
| b,wg | BF16 或 FP32，单独 tiling dtype key | `[0,1]`；不得由 b 做除法；不自动再求 sigmoid 导数 |
| g | FP32 | `STEP/PREFIX/RAW` 三个独立 key，见下文 |
| saved A,Aqk | `[M,64,64]`，BF16 主配置或 FP32 验证 key | M 为 chunk×head 数；按 sequence→head→chunk 排列。有效尾块左上 c×c，其他区域零；A 有效对角是 1；Aqk 包含一次 scale |
| initial_state,dht | 可选 FP32 `[Bseq,H,DK,DV]` | 缺省独立解释为零，不相互绑定 |
| q_rstd,k_rstd | 可选 FP32，token/head 末尾额外一维 1 | 两项独立使能；必须来自相同前向 |
| a_log,dt_bias | RAW 用 FP32 `[H,1]`、可选 `[H,DK]` | 在 token 和 sequence 维共享，必须归约梯度 |
| scale | 有限标量，默认接口显式传入 `DK**-0.5` | CPU 函数默认 1 便于数学试验；真实 executor 必须显式传入，不能依赖该默认值 |
| cu_seqlens | packed 必需，INT32/INT64 `[Bseq+1]` | 首值 0、非递减、末值 Ttotal；允许重复边界（空序列） |
| 输出 dtype | dq/dk/dv 随 q/k/v；db/dwg 随 b/wg；dg/dh0/dA_log/ddt_bias FP32 | CPU oracle 保持 FP64，不提前舍入 golden；测试工具按策略比较 |

首设备 tiling 固定 C=64、DK=DV=128；H 为任意正整数（包括 1、2、3、4），不要求 8 的倍数。CPU 数学标杆额外支持小维度用于独立验证，不据此声称设备支持任意 DK/DV。dense 支持 T=0；packed 至少一条序列。首版不支持 GQA/GVA 的共享 head。

API 支持正 stride、末维连续的非重叠 view，所有维偏移用 64 位；dense 地址 `base+sizeof(T)*(b*sB+t*sT+h*sH+d)`，packed 为 `base+sizeof(T)*(t*sT+h*sH+d)`。输入广播/末维非连续由适配层显式拒绝或另行引入 key，不隐式启动 transpose kernel。CPU 覆盖更多 stride 只是数学验证。输出独立连续，禁止与任意输入和 workspace 别名。host 校验 shape/dtype/stride/元数据、乘法溢出与内存预算；值域由上游数据契约保证，调试模式做有限性检查，不为单 launch 热路径添加独立检查 kernel。

## 门与归一化

STEP：g 是逐 token 自然对数 decay，g≤0；每 chunk 的 G=cumsum(g) 从零重新开始。PREFIX：输入是相同 g 的 chunk 前缀缓存，首行就是 g0，逐差分解码；输出 dg 仍是对原逐步 decay 的梯度，不是对独立 G 输入的梯度。

RAW：`x=raw+dt_bias`；普通模式 `g=-exp(a_log)*softplus(x)`；safe 模式 `g=lower_bound*sigmoid(exp(a_log)*x)`，lower_bound<0。softplus 用稳定实现。设备参数共享梯度先按 chunk/head 写 FP32 partial，再以固定次序归约；不使用竞争的浮点 atomic。db/wg 的激活外置仍是这个接口的约定；若未来接口传入 raw b/wg，要增加相应 VJP key，不能复用 effective key。

guard：输入 b 已是前向 guard 后的 effective 值；db 遵守官方 identity STE，对原始 b 传回 effective-b 导数。CPU 已单独验证这种梯度契约，不重新从别的阈值构造 guard。

norm：只接受 `y=x/sqrt(sum(x²)+eps)` 及保存的 rstd，VJP 为 `rstd*(dy-y*sum(y*dy))`。不接受 `max(norm,eps)` 的截断变体伪装成相同模式。设备输出 dq/dk 在使能时对应归一化之前的 x。如果实际前向使用截断 norm，应先返回接口阶段增加分支。

不物化 `exp(-G)` 或 `K/exp(G)`。逐对 rho 仅在 i≥j 有效区域计算，先排除无效/非因果位置，再计算 exp(Gi-Gj)。尾块末行用 c-1，不能用固定 63。输入全为有限值不保证长序列 state 永不溢出；强值域应检查 state/gradient 并记录 NaN/Inf，不静默 clamp。

## 保存量与验收语义

A/Aqk 来自同一前向与相同 scale、guard、norm、gate 模式；不允许任意随机三角矩阵充当合法前向保存量。CPU `saved` 用逻辑 c×c 列表表示，executor 负责从物理 64×64 块切出有效区，这属于存储适配而非第二份数学实现。首版不新增 A 的求逆重算。

当前数学验证用精确构造的 A/Aqk，证明标准 WY 与 token recurrence 的梯度一致；BF16 输入测试并未证明 BF16 前向缓存的级联误差通过。最终必须增加实际前向→保存量→本反向的级联测试，与 CPU FP64 及 H200 三方同时比较。CPU 接受 saved 的实际舍入值用于定位缓存误差，但该诊断不能替代端到端高精度 golden。

## 明确的方案裁决和外部依赖

本文件固定可执行的设计默认值，依据用户授权及压缩包已有范围，不声称已获第三方专家验收。A3 已确认 Ascend910_9382 / CANN 9.0.0-beta.1 并执行首实现。H200 全边界基线按用户要求后补，变长列表业务解释仍需核对，分别记录在 performance-model.md 与 cases.md；它们影响最终验收，未被工程精度通过替代。
