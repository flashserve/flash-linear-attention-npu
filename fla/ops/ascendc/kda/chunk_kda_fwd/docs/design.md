# ChunkKdaFwd 设计

## 目标

1. 顶层接口对齐非 CP 的 FLA `chunk_kda_fwd`。
2. 顶层 `chunk_kda_fwd` 不新增公开算子原型；chunk=64 的 A5 快路径复用既有 `ChunkKdaFwd`
   原型和外层 kernel 入口，chunk=32 也由公开 V2 入口路由到同一个 `ChunkKdaFwd` L0。
3. A2/A3/A5 使用同一数学定义；A5 保留 regbase 双发射特化。
4. 输入 layout 与输出 layout 解耦。
5. FwdH 同时服务 KDA 与 GDN，并支持可选 scalar gate、key-wise gate 和 `state_v_first`。

## L2 调度

```text
raw g -> ChunkKdaFwd[
    gate cumsum -> Prepare/Post-WU -> FwdH -> Finalize
] -> attn_out
```

`aclnnChunkKdaFwd` 做公开 layout 的连续化和必要视图转换。A5 的 BF16、chunk=64、K=V=128
dense 对齐快路径保持单次物理 `ChunkKdaFwd` L0；A5 其他多 chunk 场景将同一个私有 L0 按
Gate/Prepare、Post-WU、FwdH、Finalize 四个阶段依次提交，使阶段间通过物理 launch 边界重置事件状态。
A2/A3 和单 chunk 场景仍使用单次物理 L0。阶段选择仅使用私有 `stage` 属性，不增加公开属性、
接口字段或独立算子原型。

## 阶段职责

### KdaGateCumsum

将 raw/已激活 gate 转为 FP32 chunk-local log2 累计值：

```text
gk = cumsum(gate) / ln(2)
```

该算子同时保留独立 L2 接口供 GDN2 调用，输入和输出固定为 BNSD/NTD。

### Prepare

只读取 `q/k/v/gk/beta` 及变长元数据，产生：

```text
Aqk, Akk, qg, qg_scaled, w_seed, u_seed
```

矩阵计算和三角求逆使用 FP32 累积；公开中间量在写回时转为 q dtype。

### Post-WU

只读取 `k/gk/w_seed/Akk/u_seed`，产生：

```text
w, u, kg, v_new_seed
```

`Akk` 的 head 循环按 `H_v` 执行，GQA 映射只在读取 q/k head 时换算，避免按 `H_k` 重复或漏算。

变长尾块中 `w_seed` 与 `w` 可复用同一段 GM。两个 AIV 按 K 维列区间独占写回，并从高行向低行
处理，保证下三角计算依赖的源行在最后一次读取前不会被原位覆盖。`u_seed` 与 `u` 使用独立存储，
仍按行区间并行。

### FwdH state propagation

读取 `kg/w/u/gk` 和可选 `initial_state`，计算 chunk 间递推：

```text
v_new = u - w @ h_prev
h_next = exp2(gk_last) * h_prev + kg^T @ v_new
```

arch35 路径复用与 `ChunkGatedDeltaRuleFwdH` 相同的数学实现；其他场景在 `ChunkKdaFwd` 内嵌
共享 FwdH 实现。独立 GDN L0 原型继续保留给其他调用方，key-wise `gk` 固定使用 `exp2`。

### Finalize

只读取 `qg_scaled/Aqk/v_new/h`，计算：

```text
attn_out = qg_scaled @ h + Aqk @ v_new
```

kernel 内直接按 BSND/TND 写出 `attn_out`。供反向使用的中间量保持 BNSD/NTD。

## 状态布局

内部递推统一使用 `[...,K,V]`。`state_v_first=true` 时，L2 在进入 FwdH 前转置 initial state。
V2 组合的内部 `hCompute` 由共享 FwdH 原生写为 NT-first，Finalize 直接消费；
公开 `hOut` 同样为 NT-first，无需 chunk/head 转置。旧融合路径的 prepare/post_wu/FwdH/Finalize
也原生使用 NT-first，导出仅在 `state_v_first` 时转换末两维。`final_state` 按序列排列，与 FLA 顶层
输出一致。

## 重计算策略

L2 不理解 autograd 重计算策略。`final_state/gk/w/u/qg/kg/v_new/h` 是相互独立的
`OPTIONAL_OUTPUT`；非空指针表示导出，空指针表示不公开该结果。单 launch 路径为隐藏输出传递
固定 ABI 占位，并由 tiling 在 kernel workspace 中承接实际中间结果。A5 四段 launch 路径将
阶段间依赖的 `gk/w/u/qg/kg/v_new/h/final_state` 和私有 `qg_scaled/u_seed` 物化为 executor 内部张量，
使后续 launch 不依赖前一 launch 的 kernel workspace。公开输出存在时直接作为内部目标使用。

Python/legacy 包装层对齐 fla-org `chunk_kda_fwd` 提交
`0f0f0c97af39343855b43bbbaddcedfda5cb9d77`：

- chunk32 和 chunk64 均返回 `Aqk/Akk`，chunk32 不导出 `w/u`。
- `disable_recompute=false` 时不保留 `w/u/qg/kg/v_new`。
- `disable_recompute=true` 或 `return_intermediate_states=true` 时保留公开 `hOut`。
- `use_gate_in_kernel=false` 或 `disable_recompute=true` 时保留 `gk`。
- `final_state` 只在 `output_final_state=true` 时创建公开输出。

内部 `hCompute` 与公开 `hOut` 是两个生命周期：`hCompute` 是 FwdH 到 Finalize 的必需
NT-first 阶段结果；`hOut` 为空时，单 launch 路径由 kernel workspace 承接，四段路径由 executor
内部张量承接。`hOut` 非空时，L2 直接导出 NT-first 张量，仅在 V-first 时交换末两维。
该规则对齐非 CP 的低层 12 返回值接口；
第 12 项 `initial_state` 由 Python 层原对象透传。

反向 L2 norm 保存值（`q_hat/k_hat/q_rstd/k_rstd/beta_eff`）不进入上述 12 项返回值，而是
组合入口尾部的 5 个独立可选输出：调用方传入张量即导出、传空即不产出，同一次调用中两种
情形的计算结果逐位一致，只有是否落公开 GM 的区别。组合路径用 `ReuseOrAlloc` 直接复用
调用方张量承载 Prepare 的对应输出，不再额外分配；未传时仍按 Prepare 档位要求分配内部
张量，保证前向链（FwdH/Finalize）可用。对应的档位约束（`none/forward/recompute/save`）
与 `ChunkKdaFwdPrepare` 的 outputMask 一致，详见 `chunk_kda_fwd_prepare/docs/design.md`。

## 模板化方案与 tiling key

`ChunkKdaFwd` 只有一个外层 `op_kernel/chunk_kda_fwd.cpp` 入口和一个私有 L0 类型。A5 实现位于
`op_kernel/arch35/*.h`，host 侧 A5 模板选择位于 `op_host/arch35/*.h`。Prepare、Post-WU、
Finalize 的内部实现头与统一 kernel 入口同属 `chunk_kda_fwd/op_kernel/`，不存在对应的独立 L0
原型或 `.cpp` 入口。A5 四段路径只是用不同私有 `stage` 属性连续调用该入口。

- `tiling key=1`：非 chunk=64、K=V=128 场景的通用模板族。
- `tiling key=2`：chunk=64、K=V=128 模板族，包括 dense、tail 和 varlen。

两个 key 是同一 L0 的编译期场景变体，不是平台编号、独立算子或独立接口。A2/A3/A5
均生成两个 key；同一个 key 内再由编译架构选择根目录通用实现或 `arch35/` 实现。host 的
`SetTilingKey` 只检查 chunk、K、V，不检查 SoC。

在 arch35 上，key2 的 dense 对齐场景使用单 launch 融合流水和 arch35 FwdH。A5 多 chunk 的
tail/varlen 以及 key1 泛化场景使用四段 launch，并在 FwdH 阶段复用共享实现。其他架构在同一
key2 下使用其对应单 launch 实现。tiling key 和私有 `stage` 均不改变公开算子原型、输出契约
或数学定义。

## chunk32：Ascend950 单 kernel 大融合

### L2 路由与 L0 边界

`chunk_size=32` 不复用上述 `ChunkKdaFwd` 外层 L0，也不经过
`ChunkKdaFwdPrepare -> ChunkFwdH -> ChunkKdaFwdFinalize` 三算子链，而是由独立 L0 算子
`ChunkKdaFwdFused`承载。公开 Python 入口选择
`aclnnChunkKdaFwdV2`，其 chunk32 分支进入
`RunChunkKdaFwd32Fused`，再由 `l0op::KdaChunkForwardFused` 单次启动
`ChunkKdaFwdFused`；V1（`aclnnChunkKdaFwd`）收到 `chunk_size=32` 明确拒绝：

```text
fla_npu.ops.ascendc.chunk_kda_fwd(chunk_size=32)
  -> aclnnChunkKdaFwdV2
  -> RunChunkKdaFwd32Fused[Dense|Varlen]
  -> l0op::Exp(A_log) + l0op::KdaChunkForwardFused
  -> ChunkKdaFwdFused（一次 mix kernel launch）
```

host 负责连续化、公开 layout 转换、g/beta dtype 统一、state 形状适配和可选输出占位。
dense BSND 将等长 batch 合成整齐 `cu_seqlens` 后走 packed varlen 直读；dense BNSD 拍平
batch/head 后保持头连续。varlen 支持 BSND（`B=1`）、BNSD（`B=1`）、TND、NTD。
`A_log` 的指数由 L0 host 的 `l0op::Exp` 完成，不是 fused kernel 内的 GM 预处理。

TilingKey 必须按实际 L0 区分：

| L0 / 路径 | TilingKey | 源码依据 |
| --- | --- | --- |
| 外层 `ChunkKdaFwd` 通用模板 | `1` | `op_host/chunk_kda_fwd_tiling.cpp` 的 `SetTilingKey(... ? 2 : 1)` |
| 外层 `ChunkKdaFwd` chunk=64、K=V=128 模板 | `2` | 同上 |
| 独立算子 `ChunkKdaFwdFused`（chunk32） | `0 / 1` | `chunk_kda_fwd_fused/op_host/chunk_kda_fwd_fused_tiling.cpp` 按导出需求选路 |

### chunk32 中间量导出

两条路径共用 H1U2 和 H2U1 调度。key 0 写回 `Aqk/Akk`。key 1 额外导出
`gk/qg_scaled/kg/v_new/h`，可选保存归一化结果和有效 beta。
只请求 `h` 或反向保存值时，host 为其余必要输出分配临时空间。

| 导出量 | 写回时机 |
| --- | --- |
| `Aqk/Akk` | AIV 对 QK 加掩码、完成整块三角求逆后，分别将两个矩阵转成 ND 写回。 |
| `q_hat/k_hat/q_rstd/k_rstd` | 归一化后复用已消费的奇数通道槽，GVA 每组仅第一个 value head 写共享结果。 |
| `beta_eff/gk/qg_scaled/kg` | 在输入槽释放前，按 value head 写回 sigmoid 结果、以 2 为底的累计门控和门控后的向量。 |
| `h` | 每个 chunk 更新前，AIV 将 FP32 state 转成 BF16 ND 快照，连续写回 GM，分列送入 L1。变长序列按此前各序列的 chunk 数之和定位。 |
| `v_new` | AIC 将 L0C 结果送往 L1 后，通过 Fixpipe 按 ND 格式写回有效行。 |

### 128-token group 与任务划分

每轮处理 4 个 32-token chunk。H1U2 对一个 head 连续处理 128 行，H2U1 对两个 head 各处理 64 行。
长度为 T 的序列分别执行 `ceil(T/128)` 或 `ceil(T/64)` 轮。每个 AIC 配两个 AIV subcore。

- 每 64 行的 q/k/g/beta 由两个 subcore 各准备 32 行。
- v 修正和 o 写回按每个 chunk 的 16 行半块分给两个 subcore。
- state 按 K 维分成两个 64 行半幅，每个 subcore 独立持有和更新 `64x128`。

host 以“一个 batch/sequence 的一个 value head”为一个任务：dense 为 `B*HV` 个，varlen 为
`nSeq*HV` 个。`blockDim=min(taskCount, aicCoreNum)`。每个 block 在同一序列内将分到的
相邻 head 两两配对执行 H2U1，剩余单头执行 H1U2。GVA 中 q/k head 由 value-head 任务号
除以 `qkGroup=HV/H` 映射；`A_log/dt_bias` 始终按真实 `HV` 寻址，batch 间共享参数。

**每条序列的 head 切法相同，轮流从不同的核开始分配。** 例如每条序列有 6 个 value head，
启动 4 个核。每个核先分到 1 个 head，多出的 2 个 head 由本轮排在前面的两个核各领 1 个。
下一条序列从核 2 开始，让上一轮只处理 1 个 head 的核优先处理 2 个。

| 序列 | H0、H1（H2U1） | H2、H3（H2U1） | H4（H1U2） | H5（H1U2） |
| --- | --- | --- | --- | --- |
| 0 | 核 0 | 核 1 | 核 2 | 核 3 |
| 1 | 核 2 | 核 3 | 核 0 | 核 1 |

一般地，`heads = hvNumReal` 是每条序列的 value head 数，`blocks = blockDim` 是启动的核数。
序列 `seq` 从核 `(seq * heads) % blocks` 开始分配。每核分到 `heads / blocks` 个 head（整除），
从起始核算起的前 `heads % blocks` 个核各多分 1 个。

Kernel 用轮询编号 `index` 实现上述轮转。以核 0 为例，它的轮询编号依次为 0、4、8。
前两个编号都属于序列 0，核 0 一次处理相邻的 H0、H1，随后用 `index += count * blocks`
跳到 8。此时 `seq = 8 / 6 = 1`，`lane = 8 % 6 = 2`，表示核 0 在序列 1 中排第三
（核 2、核 3、核 0、核 1）。前两个核已分走 4 个 head，所以核 0 处理 H4，对应的全局任务号
为 `first = 1 * 6 + 4 = 10`。

dense、TND varlen、NTD varlen 分别使用 tiling `varlenMode=0/1/2`。varlen 的
`cu_seqlens` 由 host 校验并非递减、首项为 0、末项为 `T_total`；kernel 直接从 GM 逐任务解析 `[tok0,tok1)`，所以 varlen 的 group 数不由 host 的
`nChunks` 指定。空序列不进计算流水；请求 final state 时，有 initial state 的由 host 预填
`final=initial`，无 initial state 的由 kernel 写零。

NTD varlen 不做整调用 TND 物化：q/k/v/g 以
`(head*T_total+tok0)*dim` 定位，TND 则以 `(tok0*heads+head)*dim` 定位；两者 beta 在 kernel
中都按 `[HV,T_total]` 头连续读取，TND 的 beta 由 host 先转置。公开 `attnOut` 即使输入为
NTD 也固定为 sequence-major TND `[T_total,HV,V]`。

### AIC/AIV Stage 职责

入口 `chunk_kda_fwd_fused/op_kernel/chunk_kda_fwd_fused.cpp` 调用 `arch35/chunk_kda_fwd_32.h` 中的 `Run`。
H1U2（`head1/`）和 H2U1（`head2/`）共用计算与搬运函数，各自的 `cube_schedule.h` 和
`vector_schedule.h` 决定执行顺序。下表按数据依赖列出主要操作，独立的操作可以重叠执行。

| 执行侧 | 主要函数 | 职责 |
| --- | --- | --- |
| AIV | `vec_prepare_g`、`vec_prepare_qdkd_kikr` | 计算门控前缀和、Q/K 归一化和缩放，生成供 AIC 使用的 BF16 矩阵。 |
| AIC | `matmul_dki` | 计算块内 KDKI 和 QDKI，将 FP32 结果写入 UB。 |
| AIV | `vec_tril` | 准备求逆所需的严格下三角部分，给 QK 加上因果掩码。 |
| AIV | `InvertTop`、`InvertBottom`、`ub_to_l1_mm` | 用 FP32 完成整个 32×32 单位下三角矩阵求逆，将逆矩阵转为 BF16 并搬到 L1。 |
| AIC | `matmul_kds_qds` | 用 state 快照计算 KDS 和 QDS。 |
| AIV | `vec_v_kds`、`ub_to_l1_v_kds` | 根据 KDS 和 beta 修正 V，将结果送入 L1。 |
| AIC | `matmul_y`、`matmul_iter_out` | 用逆矩阵乘修正后的 V 得到 Y，累加得到 attention 输出，并生成 FP32 state 增量。 |
| AIV | `vec_iter`、`ub_to_l1_state`、`ub_to_gm_out` | 更新 FP32 常驻 state，向 L1 提交 BF16 快照，按有效行写回输出。 |

AIC 和 AIV 按 `Fill`、`Steady`、`Drain` 三个阶段组织流水，在稳态重叠执行相邻 group 的计算与搬运。

### FP32 中间量与 BF16 cast 边界

`vec_prepare_g` 计算归一化系数，`vec_prepare_qdkd_kikr` 在 FP32 寄存器内完成
Q/K 归一化和门控变换，送往 Cube 时再转 BF16。

`InvertTop` 求左上 16×16 子块的逆并保留 FP32 结果。`InvertBottom` 复用该结果，
在 AIV 上求出左下和右下两个子块，最终按 NZ 布局写入 UB。

AIC 接收 BF16 L0A/L0B 操作数，mmad 在 FP32 L0C 累积。跨回 AIV 时，kd/ki、qd/ki 乘积和
state `score_delta` 采用 FP32 NoQuant fixpipe；attention out 与 k@state score 则在 fixpipe
边界转为 BF16。

### state、workspace 与跨核 flag 协议

每个 AIV 为每个 head 在 UB 常驻 `64x128` 的 FP32 state，未提供初始状态时清零。
递推保持 FP32，供 Cube 使用的副本单独转为 BF16。公开 state 仍是
`[N,HV,K,V]` FP32；Python 的 `state_v_first=true` 在进入 L2 前后转置，fused L2/L0 只接收
K-first。

中间量驻留 UB/L1/L0，无需 GM workspace。调度已按依赖顺序展开跨核等待。
切换任务前，`FinishTask()` 使用 flag 11 和 2 完成核组内握手，再复用 UB 和 L1。

| flag type | 方向 | 保护的资源/生命周期 |
| --- | --- | --- |
| `FIXtoMTE3_UBReady` (2) | AIC FIX → AIV MTE3 | out UB 已生成，可写 GM。 |
| `FIXtoV_UBReady` (3) | AIC FIX → AIV V | FP32 乘积/score_delta 或 BF16 score UB 已可读。 |
| `MTE1toV_UBReady` (5) | AIC MTE1 → AIV V | gamma/beta 已由 L1 送到 UB。 |
| `VtoFIX_UBRelease` (6) | AIV V → AIC FIX | AIV 已消费 fixpipe UB，可复用。 |
| `VtoMTE1_UBRelease` (8) | AIV V → AIC MTE1 | gamma/beta UB 已消费。 |
| `MTE3toMTE1_L1Ready` (9) | AIV MTE3 → AIC MTE1 | q/k 派生量、state、v_corr 等 UB→L1 已完成。 |
| `MTE3toMTE1_UBRelease` (11) | AIV MTE3 → AIC MTE1 | H1U2 在搬运结束后释放可复用的 beta 或 gamma 槽。 |
| `MTE1toMTE3_L1Release` (12) | AIC MTE1 → AIV MTE3 | L0 装载已消费 L1 tile，AIV 可覆盖。 |
| `MTE3toFIX_UBRelease` (14) | AIV MTE3 → AIC FIX | out UB 已写 GM，可复用。 |

AIC 向两个 AIV 分别 set 基础 id 与 id+16，并在反向等待两个 id；每个 AIV subcore 各 set
一次、各 wait 自己一侧。部分事件每 15 次在相邻的两个 flag id 之间切换一次。

### chunk32 验证矩阵与验收记录

| 维度 | 覆盖/约束 |
| --- | --- |
| 平台与 L0 | Ascend950；独立算子 `ChunkKdaFwdFused`，一次 mix launch。 |
| dtype | q/k/v/o BF16；公开 V2 的 g/beta 各自可为 BF16/FP32，任一 FP32 时 host 将两者统一上转 FP32；A_log/dt_bias/state FP32。 |
| layout | dense BSND/BNSD；varlen BSND(B=1)/BNSD(B=1)/TND/NTD，输出仍 TND。 |
| shape | K=V=128，T>0，128-token group 尾块，GVA `HV%H==0`；varlen 支持空序列。 |
| state | 无 state、initial/final state、dense/varlen state；Python 覆盖 K-first/V-first 适配。 |
| gate/norm | safe gate、核内 gate/L2 norm/beta sigmoid、BF16 与 FP32 g/beta；chunk32 epsilon 固定为 `1e-6`。 |
| ATK 用例 | accuracy 135（id 0–134，覆盖 layout/长序列/尾块/state、FP32 g/beta+GVA、TND/NTD varlen/空序列）；performance 2；mss 5。 |

已有验收记录为：全 FP32 q/k 准备中间计算版本在原始同精度 benchmark 下 135/135；
正常数据 T=128/1024 额外回归 4/4。T=1 不记为“全部通过”。Stable/ctypes ABI 记录为 22 passed、
122 subtests passed、1 skipped。性能 case 数和通过记录不混作 accuracy 通过数。

## 性能设计

- Prepare 的右矩阵在 L1 驻留，避免 K/K^T 重复搬运和重复转置。
- AIC 使用 L1/L0 双缓冲组织 MTE2、MTE1、Cube、Fixpipe。
- AIV 使用输入 staging ping-pong，使下一 tile MTE2 与当前 tile VEC 重叠。
- A5 VEC 路径使用 regbase 双发射；数值主计算仍保持 FP32。
- inter-sub-chunk 合并使用独立 workspace 区域，避免阻塞主 tile 流水。

性能结论只使用 `msopprof`。目标回归 case 定义在 `tests/op_cases/chunk_kda_fwd.json`。

## 验证矩阵

- 平台：A2/A3/A5。
- dtype：FP16/BF16。
- layout：BSND/BNSD/TND/NTD。
- gate：raw/已激活、safe true/false。
- Shape：`K=V=64` 或 `K=V=128`（两档且必须同档，混合档与其它取值由参数校验拒绝），
  chunk=64（通用/三算子路径）或 chunk=32（Ascend950 fused），dense/varlen/tail/GVA。
- 属性：final state、重计算策略、`state_v_first`。

## V2 chunk64 序列数限制移除（规则 V2，局部复核）

本次仅删除 CheckParams 的 seqNum<=1024 校验，Stage、tiling、workspace 与同步协议不变。V2 的 Prepare/ChunkFwdH/Finalize 使用动态序列元数据；ChunkFwdH 当前独立校验上限为 65536，本次专项验证通过至 4096，不声明无限序列支持。chunk32 的独立 1024 条限制也一并移除，varlen 元数据直接由 GM 读取。验证采用用户指定 GitCode executor，CPU FP64 golden 与同精度 control 保持不变；测试副本删除旧序列数拦截，DUT 经当前 Stable Python 包装调用；双标杆算法不变。

### SAFE_GATE score reference

The fused 32-row score group uses its first cumulative gate minus 112 in
log2 units. With gate increments in [-5, 0], the maximum within-group span
is 31 * 5 / ln(2), approximately 223.618. Centering it bounds both factor
exponents by 112, providing more amplitude headroom than an offset of 104.
The reference does not depend on future gates or tail length.
The in-kernel gate uses the validated lower_bound; with precomputed gates,
the caller supplies the increments. Outside [-5, 0] the centered-range
argument does not apply. If a factor reaches the retained 2^120 ceiling,
its FP32 amplitude headroom is about 2^8.

For SAFE_GATE scores, historical factors may naturally underflow to zero.
A lower exponent clamp would inflate small causal terms after multiplication
by the rescaled query, so only the upper exponent clamp is retained.
This does not guarantee exact preservation of very small historical terms.
The ordinary gate clamps, non-SAFE_GATE path, Cube grouping and workspace
are unchanged. The reference shift uses the existing FP32 Adds operation.
