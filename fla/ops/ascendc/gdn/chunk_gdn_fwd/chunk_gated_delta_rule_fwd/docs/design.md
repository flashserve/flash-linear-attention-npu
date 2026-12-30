# Arch35 / Arch92 Chunk64 Sparse GDN Forward Design

方案设计规则版本：V2。接口、shape、dtype 和支持范围以 [api.md](api.md) 为准。

## 1. 目标

本设计覆盖 Ascend 950 / `arch35`（`MIX_AIC_1_2`）与 Ascend 960DT / `arch92`（原生 `MIX_AIC_1_1`）的 chunk64 融合路径：BF16 Q/K/V，FP32 或 BF16 gate/beta，
`K=V=128`，`Hv/Hk` 为任意正整数，`a_log`/`dt_bias` 为空，`o` 连续；要求
`useExp2=false`。Q/K L2Norm 和 beta sigmoid 可独立开关。关闭 L2Norm 时只执行 BF16 ND 到 NZ 的重排，关闭 sigmoid 时两个阶段均直接读取 beta。公开 ACLNN ABI 和
Python 十元组返回不变；不匹配条件的调用保留 main 的 prepare/H/O 或 Phase6 分派。

调用链为 `npu_chunk_gated_delta_rule_fwd` → `aclnnChunkGatedDeltaRuleFwd` →
`l0op::ChunkGatedDeltaRuleFwdFused` → TilingKey 64。每个 `(sequence, hv)` 是一条 chain：
Producer group 计算 KKT、完整 64x64 Vector 逆、QKT 和 APrime；Consumer group 重算 W/U，
在 L0C 内融合 `U - trueW @ S`，并完成 O、状态衰减和可选导出。内部 T、normalized Q/K、
APrime 走 GM workspace。

性能目标是同条件下不劣于 main 的 A5 prepare/H/O 组合；目标模型场景、基线、测量配置和
结果按 PR 验收记录维护，不在本文重复。

## 2. Stage 0–N 完整详设

### 2.1 全局符号与任务映射

- `Nchains`：dense 为 `B*Hv`，varlen 为 `Nseq*Hv`；每个 chain 对应一个 `(sequence, hv)`。
- `chunksPerChain`：该 sequence 的 chunk 数；varlen 由 `cu_seqlens` 推导，dense 为
  `ceil(T/64)`。
- `globalPairs = ceil(chunksPerChain/2)`；pair `p` 覆盖 chunk `2p`（even lane）和 `2p+1`
  （odd lane）。AIV0 负责 even lane，AIV1 负责 odd lane。
- `Npairs = min(Nchains, AIC/2)`；`launchGroups = 2*Npairs`。chain 数超过可用 pair 时，
  同一 pair 依次处理后续 chain set；末尾空闲 pair 仍参与全局 flag generation。
- `chunkSize=64`、`K=V=128`；`B/Hk/Hv/T` 为正，`Hv % Hk == 0`。

以 `B=1, Hv=14, T=8192` 为例：`Nchains=14`，每链 128 个 chunk，`globalPairs=64`；
若 `AIC/2 >= 14`，则 `launchGroups=28`。

### 2.2 Stage 结果表

| Stage | 执行单元 | 功能 | 主要空间 |
| --- | --- | --- | --- |
| 0 | Host | tiling、launch、workspace 规划 | tiling data、GM workspace |
| 1 | Producer AIV | preprocess、L2Norm、gate ratio、inverse、QKMask | UB 248 KiB/AIV |
| 2 | Producer AIC | KKT、QKT | L1 192 KiB、L0A/B/C |
| 3 | Consumer AIV | gate/beta、Kbg/Vb、QExp、decay、状态更新、O/H 导出 | UB 224 KiB/AIV |
| 4 | Consumer AIC | W/U、QS、W@S、D、O | L1 272 KiB、L0A/B/C |
| 5 | Tail | tail T、空链、奇数 chunk、资源 drain | GM/flag |

### Stage 0：Host，tiling 与 workspace

Chunk64 固定使用 TilingKey 64、`blockDim = launchGroups` 和 `SetScheduleMode(1)`。
每对核循环复用 16 个 chunk 槽位。设 `P = launchGroups / 2`，环形缓冲共占 **768 × P KiB**，与序列长度 T 无关。

| 区域 | 偏移 (KiB) | 大小 (KiB) | 布局 |
| --- | ---: | ---: | --- |
| APrime | 0 | 128 × P | BF16 NZ |
| 内部 T | 128 × P | 128 × P | BF16 ND |
| 归一化 Q | 256 × P | 256 × P | BF16 NZ |
| 归一化 K | 512 × P | 256 × P | BF16 NZ |

按 `[chainIdx % P][chunk & 15]` 寻址。每轮由共享同一 K 头的首条活跃链写入 Q/K。换轮时，Consumer AIC 在 T 和 APrime 的 MTE1→MTE2 释放完成后通知同组 AIV。所有 AIV 通过 flag 13 汇合上述信号与 Q/K 读取，下一轮 MTE3 才能覆盖环形槽。末轮不再复用环形槽，只排空本核写入。公开 A 独立写回。

g 和 beta 沿用三段式的 BTH → BHT 转换。两者均为 BF16 时保留原类型，在 UB 内转为 FP32，其余组合在 Host 侧统一为 FP32。按需将 g_cumsum 和 beta_eff 转回 BTH。
ACLNN 按执行器实际需求申请 workspace。环形缓冲大小固定，门控转换的临时空间随 B × T × Hv 增长。

### Stage 1：Producer AIV，preprocess、inverse 与 QKMask

AIV0 拥有 even chunk，AIV1 拥有 odd chunk；每个 owner 处理完整 64 行，不做上下 32 行拆分。
pair 迭代 `i` 的稳定顺序为：

```text
AIV0: preprocess(2i+2), load(2i+4), inverse(2i),   QKMask(2i)
AIV1: preprocess(2i+3), load(2i+5), inverse(2i+1), QKMask(2i+1)
AIC:  KKT(2i), KKT(2i+1), QKT(2i), QKT(2i+1)
```

无效 chunk index 跳过。迭代 0 之前，每个 active AIV 先加载并 preprocess 自己的第一个 chunk，
再加载第二个 chunk。`preprocess` 覆盖 normalized K、gate/beta 累积 ratio 和 normalized Q；
raw K/G/beta/Q 的搬运是下一轮 preprocess 的独立 MTE2 工作。

Vector 计算语义：

```text
M      = I - L
X[row] = I[row] + sum(L[row,col] * X[col], col < row)
T      = cast_bf16(X)
APrime = QKMask(QKT)                     // BF16 NZ, 共享 gate ratio 和 causal mask
```

forward substitution 在 64-lane Vector 上分八组、每组八行完成；前面已算出的 X 行从 UB 读取。
`L` 只在构造时 clamp，QKMask 使用的共享 ratio 不 clamp。内部 T 和公开 A 的存储地址独立。

Producer 用向量比较和选择构造 64 × 64 的 FP32 单位矩阵，供前代求解使用。
Q/K 归一化交错执行相邻两行的归约、开方和除法，行内计算次序不变。
Producer 将门控范围归约结果交给标量流水后，先发射 Q 归一化和 NZ 搬运，
再读取范围并决定是否走 energy ratio 快速路径。QHat 导出需要额外的 V→MTE3
事件，确保 NZ→ND 转换完成。门控槽内偏移 384 至 447 的 64 个 FP32 保存
取负后的 beta，供前代求解使用，原始 beta_eff 仍可独立导出。每组八行按列依次
更新后续行，保持每个目标行的累加顺序。

Buffer 生命周期：

- raw K/Q、normalized K/Q 各两份，按 `pair&1` 选择。preprocess 填 `(i+1)&1`，inverse/QKMask
  消费 `i&1`；normalized K slot 同时作为 FP32 `L`，normalized Q slot 作为 FP32 `X`，两者在
  L1/GM copy 发出后死亡。
- T/APrime 使用私有 `kPUbOut` 双 slot（每 slot 16 KiB：T 前 8 KiB、APrime 后 8 KiB），不再借用
  normalized K 的死区。其 MTE3→Vector drain 在 Producer AIV 主循环的求逆之后、
  BF16 转换之前等待 pair-2 的 store。
- K/Q L1 各六个 16 KiB slot，slot 由 `ProducerL1Slot(chunk)=((chunk>>1)%3)*2+(chunk&1)` 选择；
  同一 slot 三 pair 后复用，复用前已被该 generation 的 `AivWait(kProdKkt/kProdQK)` 保护。
- Producer UB 合计 248 KiB/AIV（含 16 KiB identity）；L1 合计 192 KiB（6 K + 6 Q）。

同步：

- `kProdK=8` / `kProdQ=9`：owner AIV 在 normalized K/Q 的 UB→L1 copy 后发布 mode-4 事件；
  AIC 只等待该 owner。
- normalized K/Q 的 mode-0 generation：K 使用 10/11，Q 使用 14/15；Producer 在 pair `p` 发布，
  并在 pair `p-2` 的 drain 之后复用 ID。Consumer 在链首 prime pair 0/1，每次 wait 后在同一个
  MTE2 pipe 上返回 pair+2 的 credit。
- MTE3→Vector 输入事件 0/1 在本 chunk 的 K/Q L1 upload 后设置，只被该 chunk 的 inverse 消费；
  输出事件 2/3 在 T/APrime store 后设置，被两 pair 后的同一 slot 复用消费，链尾只 drain 最后
  一到两个未消费事件。

### Stage 2：Producer AIC，KKT 与 QKT

AIC 对每个有效 chunk 执行：

```text
KKT = K_hat @ K_hat^T                    // 64x64, FP32
QKT = Q_hat @ K_hat^T                    // 64x64, FP32
```

每个 pair 的顺序是 KKT(2i)、KKT(2i+1)、QKT(2i)、QKT(2i+1)：AIC 先等待 owner 的
`kProdK`/`kProdQ`，从该 owner 的 L1 K/Q slot 加载，MMAD 以 64x64x128 FP32 累加，FixF32 只写回
owner AIV 的 `ubKkt_`/`ubQk_`，然后向 owner 发布 `kProdKkt=1`/`kProdQK=10`。KKT/QKT 共用 L0C
区域和 `FIX_M(0)` release，pipeline 入口 prime、出口 drain。

Pair 完成和 T/APrime 交换：

- `kProdTPairDoneFlag=2` / `kProdAPairDoneFlag=4`：每个 AIV 在自己的 T/APrime UB→GM store 后
  用 mode-2 设置；一次 AIC wait 覆盖 pair 的两个 lane。AIC 在 KKT/QKT 后先等待 T pair 完成并
  发布 T mode-0 generation，再等待 APrime pair 完成并发布 APrime generation；FIX 上的 APrime
  wait 保证下一 pair 的 FixF32 不会越过两个 AIV 的消费。
- T/APrime 的 mode-0 generation 是 pair 粒度：AIC 每 pair join 一次，Producer 在 pair `p` 发布
  并在 pair `p-2` 的 drain 后复用 ID；Consumer AIC 在 even chunk 之前 join，并连续加载两个
  lane 的 T/APrime tile。T 和 APrime 在 Consumer L1 各有一份 per-lane slot，复用由独立的
  `MTE1_MTE2(0/1)` 和 `(2/3)` release 保护。
- 短链和空链仍对每个全局 generation 执行 set/join；odd chunk count 时 idle Producer AIV 也
  join mode-2，保证 AIC 的等待有对应方。

### Stage 3：Consumer AIV，Prepare

Consumer AIV 在 Producer 计算 KKT/inverse/QKT 的同时准备：

```text
Kbg = -K_hat * beta * energy
Vb  = V * beta
```

Gate/beta 使用三个 modulo-3 UB slot：prologue 加载 gate 0/1；迭代 `i` 在计算已加载的 `i+1`
之前发出 `i+2` 的加载；gate readiness 在 `i+2` 和 V MTE2 工作之前发布，因此 gate-compute wait
不覆盖更新的搬运。第三个 slot 保护 `PrepareRightDecay` 期间 gate 的生命周期。

下一 chunk 的 Q/K GM load 紧跟在 gate 准备之后，even chunk 连续发出 even/odd 对。下一 chunk 的
Vb/Kbg 在 Prepare 阶段计算；U/K/W 在两个 current Right panel 发布后上传。`QExp(i+1)` 在
Right-C2 之后、StateAdd-C1 之前计算并上传；`Decay(i+1)` 在两个 StateAdd panel 之间计算。
状态相关数据使用两个 64-column panel；`[V,K]` state 的 QS/W@S 读取 full-K 的 64-row V band，
具体 load 参数为 `mStartPosition=0/4`、`mStep=4`、`kStep=8`、`srcStride=8`、`dstStride=4`、
`ifTranspose=false`。

Consumer AIV 的 mode-4 发布：

| 事件 | ID | 含义 |
| --- | --- | --- |
| `kConsRight` / `kConsRight1` | 2 / 8 | current state 第 1/2 个 64-column panel 就绪 |
| `kConsW` | 3 | W 已写入 L1 |
| `kConsU` | 11 | U 已写入 L1 |
| `kConsS` / `kConsS1` | 10 / 0 | H 第 1/2 个 panel 就绪 |
| `kConsD` / `kConsD1` | 4 / 4 | D-C1/D-C2 已写回 UB（同一 mode-4 通道，按序） |
| `kConsP` / `kConsP1` | 6 / 9 | v_new 第 1/2 半就绪 |
| `kConsOL` | 5 | O 的 L1 结果就绪 |
| `kConsQExp` | 7 | QExp 已写入 L1 |
| `kConsTailT` | 12 | tail T padding 已清零（MTE2 顺序） |

Consumer 内部 event：V ready `{3,6}`、gate readiness `7`、V→MTE2 release `{1,2}`、
Q→MTE2 release `{3,4}`、APrime→MTE2 release `{2,3}`。

### Stage 4：Consumer AIC，Cube、状态更新与导出

Cube 语义：

```text
W      = T @ Kbg          // W = -trueW
U      = T @ Vb
VNew   = U + W @ S        // = U - trueW @ S，L0C 内累加
O      = APrime @ VNew + QExp @ S
D      = K^T @ (VNew * decay)
```

`T@Kbg` 和完整 `U=T@Vb` 在 `RunCubePrepare` 中完成，独立于 H；`T@Vb` 的 L0C accumulator 保持到
`W@S` 累加完成。QS 先于 `W@S` 发出，`APrime` 在 bank1 与 QExp 共存，因此 QS 的 A operand load
不等待 `T@Vb`，也不会覆盖 APrime。`D` 按 `[K,V]`/`[V,K]` 选择左操作数；`[V,K]` 在 D-C1 前
等待 Right-C1 和 Right-C2，D-C2 复用同一左操作数。

L0C accumulator 释放使用独立 `FIX_M` event，pipeline 入口 prime、出口 drain：

| Event ID | 保护区域 |
| --- | --- |
| 0 | `T@Vb + W@S`（U/VNew） |
| 1 | `T@Kbg`（W） |
| 2 / 5 | QS/O 的 chunk parity accumulator（`l0CQS_[0/1]`） |
| 3 | D-C1 |
| 4 | D-C2 |

MTE1→MTE2 release：T 使用 `{0,1}`，APrime 使用 `{2,3}`；每个 slot 的 LoadA 设置 release，
下一次 GM→L1 copy 只等待对应 slot。QS 的两个 GEMM 由 M pipe 保序，O 累加消费其结果，因此 QS
不额外发布 `M_MTE1`；D-C1 用 `M_MTE1(0)` 释放 B bank 给 VNew prefetch，D-C2 发布
`M_MTE1(1)` 给最终 O。

状态更新与输出：FP32 state 做 decay，BF16 mirror 按同样的 64-column 顺序更新；D-C1/C2 通过
`StateAddD64VF` 应用。O 在 `L1VNew` 两个半区就绪后整块写回。`final_state`、`h`、
`g_cumsum`、`A`、`beta_eff`、`q_hat/k_hat` 和 `q_rstd/k_rstd` 按 [api.md](api.md) 的开关和
shape 导出；默认只写 `o`/`final_state`。

### Stage 5：Tail，空链和 teardown

- 短链和空链在两个 normalized K/Q channel 上发布 dummy generation；末尾空闲 pair 仍 join 全局
  generation，因此不会出现缺少对应方的 wait/set。
- odd chunk count 的最后一个 pair 没有 odd lane，idle Producer AIV 仍 join mode-2；`LoadT` 只读
  tail 的有效行。
- tail T padding：两个 Consumer AIV 各自清零 parity 选择的 L1 T slot 的一半并发布
  `kConsTailT`；even-lane AIC 在 `PIPE_MTE2` 等待两个发布后加载该 tail。chunk 0 在 prologue
  清零；之后的 tail 在前一 chunk 的 Consumer AIV 预取开始时清零，位于 `RunAivAfterWu` 等待 current
  P/D/O 之前，不引入循环等待。
- teardown：Producer drain 最后的一到两个 output MTE3 事件；Consumer drain 最后的 T/APrime
  MTE1_MTE2 release；mode-0 credit 在最后一个 global generation 停止；L0C FIX_M、MTE1_M、
  FIX_MTE1 和 mode-4 事件在 pipeline 出口按固定顺序 drain。

### 2.3 数值顺序

KKT、QKT、gate 处理、gate ratio 和完整 inverse 保持 FP32；inverse clamp 只作用于构造 L，
QKMask 共享 ratio 不做 clamp。T 和 APrime 为 BF16；Consumer 的 W/U 及后续 Cube 使用 BF16 输入、
FP32 累加。`Kbg` 的负号只改变表示：`U + (-trueW)@S` 与 `U - trueW@S` 代数等价，避免额外的
Vector 减法。

### 2.4 Arch92（Ascend 960DT）原生 `MIX_AIC_1_1` 适配要点

Ascend 960DT 的硬件核比为 C:V = 1:1，若复用 `MIX_AIC_1_2` 会产生较高的跨核软同步开销。`op_kernel/internal/arch92/` 下提供原生 `KERNEL_TYPE_MIX_AIC_1_1` 的 key64 实现，与 `arch35` 共享同一套 Host tiling（`TilingForChunkGatedDeltaRuleFwdChunk64`）与 768 × P KiB 环形 GM workspace，核心差异如下：

- **核函数模板分支（`ASCENDC_TPL_BOOL_DECL(DUAL_CONSUMER, 0, 1)`，零 `mode=0x2`）**：
  - **`DUAL_CONSUMER = 1`（`2P+2C` 双 Consumer 模板分支）**：当 `4 * chainCount <= aicCoreNum` 且 `maxChunks >= 2` 时，Host 通过 `GET_TPL_TILING_KEY(GDN_TPL_BF16, 64, 1)` 选中 `DUAL_CONSUMER = 1` 独立核函数实例，为每条链分配 4 个核组（2 个 Producer 分担偶/奇 chunk + 2 个 Consumer 沿状态输出维二分各持半块状态与输出，`launchGroups = 4 * chainCount`，单波次执行）。两半 Consumer 间零通信，每核串行状态递推环的 Cube GEMM（6→3）、AIV Vector 行数（256→128）、`l1H` 搬运与跨核同步数（12→7）同步减半，且 `O_h` 借双缓冲 `ubO_[2]` 完全重叠于 AIV `Right64NzVF` 之后；Consumer UB 仅 `262 KiB <= 376 KiB`，L1 `192 KiB`。
  - **`DUAL_CONSUMER = 0`（单 Consumer 常规模板分支）**：当 `4 * chainCount > aicCoreNum` 或 `maxChunks == 1` 时路由至 `DUAL_CONSUMER = 0`（`3 * chainCount <= aicCoreNum` 走 `2P+1C`，其余走 `1P+1C`），避免小头数分支污染大头数热路径 icache 与寄存器分配；`chunk_gated_delta_rule_fwd_tiling_key.h` 统一基于功能组合声明模板，不按平台拆分模板选择，平台不支持的分支由 Host tiling 路由跳过。
- **Consumer AIV 状态更新融合与关键路径重排**：将 `StateAdd` 与下一 chunk 的 `StateDecay` 融合为单遍寄存器内 `StateAddDecayD64VF`（每 chunk 省去 128 KiB UB 读写），并将下一 chunk 的 `ConsumeNormalizedQ` 移至 `kConsS1` 发布之后以与 Cube `O`/`W`/`U` 重叠；全部 64/128 行热向量核采用 2× 行展开，`Inverse64VF` 合并为单 `__VEC_SCOPE__` + `LocalMemBar`。
- **376 KiB 单 AIV UB 预算**：Producer AIV 使用 `248 KiB` UB 与 `96 KiB` L1（3 槽 K/Q 缓冲）；Consumer AIV 使用 `374 KiB <= 376 KiB` UB（双缓冲 64 行 V/Q/K/Right/O、三槽 gate、单 chunk `ubD` 与完整状态无重叠），以及 `272 KiB` L1。
- **HardEvent 约束**：所有 `SetFlag`/`WaitFlag` 事件 ID 严格收敛在 `0..5`，全程保持 `--cce-auto-sync=off`。
- **Fixpipe 写回**：Consumer/Producer 所有 `FixF32Full`/`FixB16Full`/`FixB16ScaledFull` 均单次发射（`subBlockId = 0`）写回目标 AIV UB 或 L1。
