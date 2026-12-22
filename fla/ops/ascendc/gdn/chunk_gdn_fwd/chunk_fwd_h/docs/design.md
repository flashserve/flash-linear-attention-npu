# ChunkFwdH 设计

## 1. 目标与边界

`ChunkFwdH` 是独立的 Ascend C 算子，符号为 `ChunkFwdH`、`aclnnChunkFwdH` 和
`fla_npu.ops.ascendc.chunk_fwd_h`。它不复用、不修改 `ChunkGatedDeltaRuleFwdH`，也不提供
legacy `torch.ops.npu` 兼容入口。

当前支持 A2、A3、A5，固定 `K=V=128`、`chunk_size=64`，`k/w/u` 为 BF16。gate 和
state 分别支持 BF16/FP32，`state_v_first=true/false` 均由 kernel 原生处理。公开 tensor
descriptor 使用非私有 ND；输入可由 host 连续化，直接写入的输出必须连续。

## 2. 计算语义

记 `E(x)=exp(x)`，`use_exp2=true` 时为 `exp2(x)`。每个 value head、每个 chunk 执行：

```text
H_c = cast_BF16(R_c)
Pacc_c = W_c @ H_c
P_c = cast_PType(Pacc_c)  # A2 scalar-g preload 固定 FP32；其余路径随 StateT
V_new_fp32_c = fp32(U_c) - fp32(P_c)
V_new_c = cast_BF16(V_new_fp32_c)

g-only:
  V_new_g_c[i,:] = cast_BF16(E(g_last-g_i) * V_new_fp32_c[i,:])
  D_c = k_raw_c^T @ V_new_g_c
  R_next = E(g_last) * R_c + D_c

gk-only:
  D_c = kg_c^T @ V_new_c
  R_next[k,v] = E(gk_last[k]) * R_c[k,v] + D_c[k,v]
```

最终 chunk 不请求 `final_state` 时，只生成当前 `H` 和 `V_new`，跳过 Stage2/Stage3。

## A5 T01：按 chunk 分段

A5 (`DAV_3510`) 的 BNSD 输入中，g-only 要求 `HV/HK <= 16`，gk-only 保持
`HK=HV` 和 prepared Kg 契约。dense 使用 `B_eff=B`，packed 使用
`B_eff=len(cu_seqlens)-1`。查询实际 Cube 核数 AIC 后，`B_eff*HV <= AIC//2`
进入 CP，否则保留原分支。包含空序列的合法 packed 调用保留原分支；CP 处理非空序列。

CP 只有一个独立 key。通过原 V_DIM LIST 追加内部 sentinel 0 注册，现有 key 的编码保持不变；
目标 CANN 9.2.0-beta.2 构建 metadata 中 CP key 为 266。sentinel 不表示公开支持 V=0。
实际 V 仍固定为 128，CP 计划在同一入口内选择 gate/state dtype、layout、exp 和阶段。

每条逻辑序列逐 head wave（最多 8 个 head）执行 Summary → Prefix → Replay，三次启动在同一流中有序执行。
Summary 的首段从真实初态直接生成正式输出与 I1；中间段分别从零初态/真实 U 和单位初态/零 U
执行完整原递推，得到 FP32 摘要 R/M。Prefix 恢复后续初态，Replay 只处理非首段并保留原 cast。
摘要沿用 BF16 快照/right 和 FP32 rolling state，有限精度下不严格仿射，须由原普通精度及
FP64 双标杆验证。Prefix 将 FP32 乘法对象分解为 BF16 高位与残差，使用四积 FP32 累加。

分段选择比较摘要与重放的最长核工作量，并计入 Prefix 列 tile 任务轮数成本，详见第 10 节。
28 核、8 head、176 chunk 的 FP32 StateT 自动选五段，长度为 64/32/32/15/33，三阶段 blockDim 为 28/16/28。BF16 StateT 固定 S=1，保留每个 chunk 的 BF16 舍入；不使用多段仿射摘要。S=1 只执行 CP Replay，仍使用 CP key。

共享 scratch 包含摘要、初态、right、常量大小元数据和 16 MiB guard，按最大 wave 申请，
不按逻辑序列数累加。它是 ACL executor 的内部 uint8 张量，有明确的输出生产者和输入消费者。
公开 Python/aclnn 入口仍只有原三个输出。内部启动始终保留 scratch 输出槽；不使用该槽的原分支
传零长度张量，避免 nullptr 导致启动器省略输出并错移 workspace/tiling 参数。
公开 workspace 请求还包含 CANN 系统 workspace，内存验收须以完整调用的分配峰值计数。

Prefix 的共享 GM 访问关闭 L2 缓存，Summary/Replay 沿用原流水的缓存与 ready/free 协议；
Replay 维持原 ready/free 协议，非末段的最后 chunk 仍更新本段状态，但只由原序列的最后一段写 final_state。
packed 的 h 仍按原序列的 global chunk 编号写入，不暴露 segment 编号。

## 3. head round 规划

规划在 chunk 循环前完成。每个 AIC round 最多四个 head：AIV0 处理 round head 0/2，
AIV1 处理 1/3；两个 AIV 各有 local slot 0/1。

g-only 先按 `group_size=HV/HK` 划分共享 raw K 的 value-head 组：

- `HK:HV=1:3`：每轮三个 value head，一个 kg slot，只读一次 raw K。
- `HK:HV=1:2`：每轮四个 value head，两个 kg slot，各 raw K 只读一次。
- `HK:HV=1:6`：拆为 4+2 两轮；第二轮重新读取同一个 raw K，不跨 round 保留。

gk-only 每个 value head 对应自己的 prepared kg；本轮按 active head 数读取 1..4 份。
`FwdHHeadRoundPlan` 显式记录 `head -> hv -> kh -> kgSlot -> aiv -> localSlot`，Stage2 只遍历
`requiredKhCount`，不预留或加载 16 份 kg。

## 4. 分阶段实现

### S-1：FP32 初态转换

仅 `initial_state` 为 FP32 时执行 `H0=cast_BF16(initial_state)`。A2/A3 逐 tile 处理；A5
每个 head 使用一次完整 RegBase VF，并为两个 local head 分配独立 FP32 input/BF16 output
bank，以“预取当前 head、计算前一 head”的循环实现 ping-pong。全部 active H MTE3 drain
后统一发布本 phase 的 `H_READY`。

### Stage0：入口状态与第一次矩阵乘

AIC 将当前 `W[M,K]` 与 `H[K,V]` 从 GM 搬到四个 round-head L1 槽，随后执行
`P=W@H`。Stage0 不读取 kg/k_raw。tail chunk 先用 MTE2 `InitConstValue` 清零当前 W 槽，
再覆盖有效 ND 行；Cube M 取 `AlignUp(valid_tokens,16)`。

`W`、`U` 和 `g/gk` 的 GM 数据在一次算子执行中只消费一次，GM 读取使用 L2 cache bypass，
避免流式数据挤占递推数据的缓存空间。若当前 work unit 完整覆盖一个 key head 的全部
value-head consumer，则该份 `K` 只从 GM 读取一次并使用 bypass；consumer 跨 work unit 时
保留默认 L2 策略。`initial_state`、递推 `H` 和 Stage1 `right` 存在跨 AIV/AIC 的重复读取
或刚写即读关系，保留默认 L2 策略。

- A2/A3：L0C 经 Fixpipe 将对齐后的 M 行写入 P GM scratch，补齐行恒为零；AIV 再以
  MTE2 只读取 `valid_tokens` 个有效行。
- A5：L0C 经 Fixpipe 直接将有效行写入配对 AIV 的 local UB slot。

### Stage1：向量修正

AIV 读取 `U` 和 P，计算 `V_new`；g-only 同时生成带相对 gate 的 BF16 right，gk-only
直接以 BF16 `V_new` 作为 right。`V_new` 写 GM。right 必须经 MTE3 写 GM workspace，禁止
UB 直搬 L1。

A5 从 MTE2 后开始的全部向量计算由 RegBase VF 完成。g-only 的完整 chunk 先将 64 个
`exp(g_last-g_i)` 一次性向量化写入 gate-scale bank，Stage1 逐行广播该结果，不再重复执行
64 次向量 Exp；tail chunk 保留标量 gate 读取和单元素写回，避免读取 DataCopyPad 未初始化的
UB 余量。VF 只使用 `if constexpr` 模板分支和明确类型的 `for` 循环，并以两组 FP32 寄存器
覆盖 128 列。

### Stage2：第二次矩阵乘

AIC 此时才读取本 round 实际需要的 kg/k_raw，并等待每个 head 独立的 `RIGHT_READY`，把
GM ND right 搬为 L1 Cube 输入。计算 `D=k^T@right`；`state_v_first=true` 时使用等价转置式
`D_physical=right^T@k`，直接生成物理 `[V,K]`。tail chunk 对当前实际 kg/k_raw 槽和各 head
right 槽分别清零后再覆盖有效数据，Cube K 取 `AlignUp(valid_tokens,16)`。

- A2/A3：L0C 经 Fixpipe 写 D GM scratch，AIV MTE2 读取。
- A5：L0C 经 Fixpipe 直接写配对 AIV UB。

### Stage3：递推状态更新

AIV 用 FP32 算术执行 `R_next=decay*R+D`，按 StateT 保存 BF16 或 FP32 rolling state，并按需
写下一 chunk 的 H 或 final_state。A5 使用独立 RegBase VF，不调用 A2/A3 向量实现。

A2 scalar-g FP32 final-state 路径保留未量化的 `hUpdate` 作为下一 chunk 的 rolling state：首块
从 initial state 读取，后续块直接从当前 ping/pong 的 `hUpdate` 读取；因此中间 chunk 不再将
FP32 state 写入 final-state GM 槽，也不从 BF16 `H` 快照恢复递推 state。非末块仍生成下一块的
BF16 `H` 输出，末块将 FP32 state 写入 `final_state`。该路径通过 `directStateLoad` 选择，要求
`storeFinalState=true`；无初态首块继续读取预置为零的 BF16 `H`，有初态首块读取 initial state。

`directStateLoad = is_fp32 && storeFinalState && (!isInitialState || useInitialState)`。
读取 `initialState` 的分支同时要求 `directStateLoad && isInitialState`，因此必有
`useInitialState=true`。无初态首块的 `directStateLoad=false`，只读取已经预置的 `hInput`；
非首块只读取 UB 中的 `hUpdate`，不读取可选的 initial state。该选择不增加公开输入约束，
dense/varlen 和 state layout 的接口契约仍以 [API 文档](api.md) 为准。

## 5. 存储布局

历史 H 使用 chunk-major：dense `[B,C,HV,K,V]`，公开 packed `[1,total_chunks,HV,K,V]`。
矩阵基址为 `((b*C+c)*HV+hv)*K*V`，packed 为 `(global_chunk*HV+hv)*K*V`；
`state_v_first` 继续只控制矩阵内部 K/V 顺序。A2/A3/A5 的 Cube/Vector 共用
`FwdHHOffset`，初始写出、下块写出和读取同时切换，状态递推计算顺序不变。

AIC L1 固定分区：W `[0,64) KiB`，保留空洞 `[64,128) KiB`，H/right `[128,256) KiB`，
kg `[256,320) KiB`。kg 区最多四个 16 KiB slot；每个 round 只占用 `requiredKhCount` 个。

### A2 Scalar-g 主循环 UB

本节对应 [gated preload 实现](../op_kernel/arch22/chunk_fwd_h_utils.h)的两个 epilogue，
适用于 `DAV_2201`。每个 AIV 处理 `K=128` 的一半 state 行，故 FP32 state 为
`64*128*4=32768` B，BF16 H 为
`64*128*2=16384` B。V1 的 token 半片最多 32 行，BF16 U/V 为 `32*128*2=8192` B，
FP32 work 为 `32*128*4=16384` B。广播还要覆盖第二 AIV 的对齐前缀：令 `m=blockTokens`、
`a=ceil(m/2)`，AIV0 的广播行数为 `ceil(a/8)*8`，AIV1 为
`ceil((m-AlignDown(a,16))/8)*8`。枚举 `m=1..64`，最大值为 48（例如 m=57..62 的
AIV1），因此 V1 calc 最大访问 `48*128*4=24576` B，不能只按有效 token 半片的 32 行估算。
`GetBufferByByte` 只返回偏移地址及类型视图，不是独立分配，也不会限制后续指令的访问长度。
以下半开区间按实际访问量计算；所有起址均满足 32 B 对齐。KiB 表中 1 KiB = 1024 B。

| tensor / 用途 | dtype | ping 区间（KiB） | pong 区间（KiB） | 每槽最大访问量 |
| --- | --- | --- | --- | ---: |
| `calcUbTensor`，V1/V2 串行共享 | FP32 | `[0,32)` | 同一地址 | V2 32768 B；V1 广播 24576 B |
| `hUpdateUbTensor`，跨 chunk state / 本块 D | FP32 | `[32,64)` | `[96,128)` | 32768 B |
| `uUbTensor` / `vNewDecayUbTensor` / `vNewOutputUbTensor` | BF16 | `[64,72)` | `[128,136)` | 8192 B，三者按使用顺序别名复用 |
| `glastUbTensor`，V2 衰减标量 | FP32 | `[72,72+1/32)` | `[73,73+1/32)` | 标量 4 B，按 32 B 块计入区间 |
| `shareBuffer_`，V1 Broadcast | uint8 视图，内部 FP32 | `[74,75+1/2)` | 同一地址 | 1536 B；预留边界为 `[74,80)` |
| `wsUbTensor`，V1 FP32 work | FP32 | `[80,96)` | `[140,156)` | 16384 B |
| `gUbTensor`，V1 gate | FP32 | `[136,136+1/4)` | `[137,137+1/4)` | 64 个元素，256 B |
| `gLastUbTensor` / `gInputUbTensor` | FP32 / GateT | `[138,138+1/4)` | `[139,139+1/4)` | FP32 256 B；BF16 输入 128 B |
| `hUbTensor`，V2 BF16 H | BF16 | `[156,172)` | `[172,188)` | 16384 B |

GateT=FP32 时 MTE2 直接写 `gUbTensor`；GateT=BF16 时先写 `gInputUbTensor`，完成 Cast
并消费后才由 `gLastUbTensor` 覆盖该别名区。V1 的 U、带 decay 的 V、最终 V 依次使用同一
8 KiB 区，第二次 Cast 前通过 `MTE3_V(ID1/5)` 等待第一次 MTE3 读取结束；跨 chunk 的
下一次 U 装载通过 `MTE3_MTE2(ID1/5)` 等待最终 V 写回结束。V1 work、gate 和广播暂存均
不与两个常驻 `hUpdate` 区重叠。`calcUbTensor` 的跨 V1/V2 复用仍由原有 V 管线同步和
`vec1Done -> cube2Done` 链保护，不能仅由表中地址分离推断。

广播调用时固定`Broadcast<float,2,1>`，`srcShape=[r,1]`、`dstShape=[r,128]`，`r<=48`
且为 8 的倍数。末维 `128*4` 为 32 B 对齐，走 `TwoDimBroadCastLastDimAlign220`，Brcb
每输入元素生成一个 32 B 块，最大暂存 `48*32=1536` B；随后 Copy 直接写目的区，不需要非对
齐路径的额外 copy 暂存。

### A5 与通用路径

A5 的 FP32 state 路径将物理数据槽和逻辑 head slot 分开管理。每个 AIV 的静态 UB 布局为：

| 地址范围 | 用途 |
| --- | --- |
| `[0,64) KiB` | 两个 local head 串行复用的 P/D 数据槽；P 占 `[0,32) KiB`，right 占 `[32,48) KiB`，D 占整个 64 KiB |
| `[64,128) KiB` | local slot 0 的 FP32 rolling state |
| `[128,192) KiB` | local slot 1 的 FP32 rolling state |
| `[192,208) KiB` / `[208,224) KiB` | 两个 head 的 BF16 U/V_new work bank |
| `[224,226) KiB` | gate、gate-scale 和 alpha bank |

四 head work unit 中，AIV0 处理 round head 0/2，AIV1 处理 1/3。每个 AIV 的两份 64 KiB
state 分别按逻辑 local slot 0/1 绑定，并在整个 chunk 循环内常驻；仅首块读取 initial state、
末块写 final state，不再逐 chunk 经 GM workspace 回写和恢复。P 与 D 只使用物理数据槽 0，
按 `P0 -> P1 -> D0 -> D1` 的生产消费顺序串行复用，不增加 head round。

`StateBf16Slot(0)` 的 `[128,160) KiB` 地址与第二份 FP32 state 的低半区重叠，但两个生命周期
互斥：它只在“首 chunk、无 initial state”时临时生成全零 H0；该次 H0 MTE3 完成后，Stage3
才初始化两份 FP32 state。存在 FP32 initial state 时先在 `[64,192) KiB` 完成 S-1 转换，
Stage1 的 `ZERO_STATE=false`，不会访问该 BF16 地址别名。

A5 的 BF16 state 路径维持两个原始 local slot。A2/A3 使用两个 32 KiB tile local slot 和
两个 32 KiB BF16 state slot，P/D 使用每核每 round-head 独立的 GM scratch。

A5 的 `gk` 路径在 `state_v_first=true` 时，物理 state 为 `[V,K]`，所有 V 行使用
同一条 128 维 `E(gk_last)`。Stage3 在行循环前按原有指数公式计算一次，保存在一对
FP32 向量寄存器中供 128 行复用；不改变 state 更新、BF16 舍入和写回顺序。
`state_v_first=false` 仍按当前 K 行加载对应 gate，scalar-g 路径保持原有 alpha 复用。

## 6. 同步协议

A5 每个 local slot 分别维护 `P_READY/P_FREE`、`D_READY/D_FREE`、
`RIGHT_READY/RIGHT_FREE`、`H_READY`。A2/A3 mode2 是 `AIC + 2*AIV` 集合同步：每个
pair 由 AIC set/wait 一次，两个 AIV 对同一 ID 各 wait/set 一次；尾 pair 缺 head 的 AIV
执行 dummy 同步但不访问数据。ready 由真实生产 pipe 发布，free 由最后消费者发布；同一
slot/pair 的事件复用前必须完成上一代 wait。

A5 FP32 state 的两个 local head 虽然共享一个 P/D 物理槽，跨核 flag 仍按逻辑 local slot
0/1 区分，ready/free 的 ID 和 set/wait 次数均不改变。Stage1 可以在 V pipe 完成后尽早发布
`P_FREE`，因为后一个 P 只覆盖低 32 KiB；但 D 会覆盖完整 64 KiB，必须等第二个 head 的
right MTE3 读完高 32 KiB。为此，同一 AIV 的两次 `RIGHT_READY` 保持原 ID 和次数，由
`PIPE_MTE3` 在两个 Stage1 都下发后统一发布。AIC 在搬入第一个 right 前等待 local slot 0 的
`RIGHT_READY`，因此首个 D 的 Fixpipe 不会与第二个 right 的 MTE3 形成 WAR。单 head 和
BF16 state 路径仍在各自 right 写回后立即发布 ready。

A2 scalar-g FP32 final-state 的非首 chunk 在读取常驻 `hUpdate` 并计算 `decay*state` 后，
对 `EVENT_ID1 + pingpongFlag` 执行成对的 `SetFlag<V_MTE2>` / `WaitFlag<V_MTE2>`；随后才
允许 MTE2 通过 `EVENT_ID0 + pingpongFlag` 的独立 credit 链覆盖该 `hUpdate` 槽并加入本块
`D`。`pingpongFlag` 将两个物理槽映射到 ID1/ID5。ID1/ID5 这组 V→MTE2 事件不做预置，
也不跨 chunk 留存 credit；每次只在上述非首块分支产生并立即消费。V1 对相同数字 ID 使用
不同方向的事件类型（如 MTE2→V、V→MTE3），属于各自的 pipe 依赖，不替代这条 V→MTE2
读后释放握手。首块初态读取和 BF16/非 final-state 路径不产生这组事件。

该局部握手保护的是 `hUpdate` 的读后覆盖，不替代 `cube2Done/vec1Done` 对 `calcUbTensor`
跨 Stage 生命周期的保护，也不替代 ID0 对 `hUpdate` 写入及跨 chunk credit 的同步。

### A2 FP32 Final-state 逐槽生命周期

以下仅展开 `FinalStateElement=float && storeFinalState=true` 的 gated preload 路径。
每个流处理一个 sequence/value-head 的全部 chunk，`c=0..C-1`。物理槽 `s` 为 0/1，
`p=4*s`；事件键必须同时写明方向和数字 ID。同一流由 `GetStreamSlot(i)` 绑定同一 `s`，
`runningQ.head` 的变化只改变遍历次序，不把该流的 state 移到另一个 UB 槽。两个槽属于不同流，
不是同一流按 chunk 奇偶交替存放 state。V1、V2 各遍历当前有效流后才切换阶段。

记 `R_c` 为 chunk c 的入口状态，`D_c` 为本块 Cube 更新量。非首块进入 V2 时本槽保存
`R_c`；计算后保存 `R_{c+1}`。下表中的 `c` 均指该槽所属流的局部 chunk 序号：

| 状态 / 操作 | 生产者 | 消费者 / 覆盖者 | 事件及代际关系 |
| --- | --- | --- | --- |
| V1(c) 可装载 work | 启动时，或 V2(c-1) 发布 free | V1(c) 的 MTE2 | `MTE3_MTE2(0+p)` 启动 set 一次；每次 V1 wait 一次 |
| V1(c) 释放 work 读取 | V1(c) 完成最后一次 V 读取 | V2(c) 的 MTE2 装载 D | V1 set `V_MTE2(0+p)`，V2 wait；不表示已消费 `R_c` |
| 首块 R0 就绪 | 有初态时 MTE2 读 initial state；否则读取预置零 H 并 Cast | V2(0) 的 Muls | 对应 `MTE2_V(2+p)` 成对 set/wait；不读取尚未初始化的 hUpdate |
| 非首块 Rc 已消费 | V2(c) 的 Muls 读取本槽 Rc，写 calc，c>0 | 同次 V2(c) 的 MTE2 覆盖本槽 | `V_MTE2(1+p)` 在 Muls 后 set、覆盖前 wait；每个 c>0 各一次，无启动信用 |
| 本块 Dc 已写入 hUpdate | V2(c) 的 MTE2，必须同时经过上述两条 wait | V2(c) 的 Add | `MTE2_V(0+p)` 每次成对 set/wait，Add 得到 R(c+1) |
| 新 state 跨块存活 | V2(c) 的 Add 和 V pipe barrier | V2(c+1) 的 Muls，c<C-1 | 同一 AIV、同一槽、同一 V pipe 顺序；期间 V1 临时区不与 hUpdate 重叠 |
| 非末块 BF16 H 写回及 credit 回补 | V2(c) 的 Cast / MTE3，c<C-1 | 下一 Cube/V1/V2 | 保留 `V_MTE3(0+p)` 成对握手及 `MTE3_MTE2(0+p)` set；H 写回用 `V_MTE3(2+p)`，完成后 set `MTE3_MTE2(2+p)` |
| 末块 final state 写回 | V2(C-1) 的 Add / MTE3 | final_state 输出及后继换流 | `V_MTE3(0+p)` 成对后写 GM，再 set `MTE3_MTE2(0+p)`，下一 V1 或退出回收时消费 |

因此 ID0 credit 即使已经满足，也只解除一项依赖，不能使 MTE2 越过排在前面的
`WaitFlag<V_MTE2>(1+p)`。对任意 c>0，局部顺序都是
`读 R_c -> set/wait V_MTE2(1+p) -> 写 D_c -> set/wait MTE2_V(0+p) -> Add R(c+1)`。
下一 chunk 的同槽覆盖再次重复这一完整顺序。两条依赖共同约束覆盖，不要求把 work free
与 state read-done 合并成一个信用；删除其中任一依赖均需重新证明对应读者的生命周期。

首尾和空任务分支的闭环如下：

| 分支 | hUpdate / state 行为 | 事件闭环 |
| --- | --- | --- |
| 首块，无初态 | 从预置零 H 得到 R0，首个 Add 才初始化驻留槽 | 不执行 ID1/5 的 V_MTE2；初次 V2 消费预置 `V_MTE2(2+p)` |
| 首块，有初态 | MTE2 读取 FP32 initial state 到 calc | 同样不执行 ID1/5 的 V_MTE2；初态读取有 `MTE2_V(2+p)` |
| 非首普通块或非首末块 | Muls 读取本槽 Rc 后才覆盖 | 均执行一次 ID1/5 的 V_MTE2 set/wait，不因尾块缩短 token 数而省略 |
| 单 chunk | 直接由 R0 计算 final state | 首块、末块条件同时成立，不产生 ID1/5 信用 |
| T%64==1，V1 的第二 AIV 无 token 行 | V1 跳过 U/work 运算，但 V2 仍处理自己的 64 行 state | 空行 V1 消费 `MTE3_MTE2(0+p)` 并 set `V_MTE2(0+p)`，仍完成 cube1Done/vec1Done 握手 |
| 槽位换流 | 新流从 c=0 开始，不消费旧流驻留 state | 新流 V1 的 ID0 wait 经过旧流 final-state MTE3 完成；V2 从初态/零 H 重新初始化 |
| 已完成槽 / 退出 | 不再发起该槽 V1/V2 | 原有 ID0、ID2、U/g 信用分别回收；ID1/5 的 V_MTE2 已局部消费，无尾部 wait |

H 槽的 ID2 链与 state 读后释放链独立：启动预置 `V_MTE2(2+p)` 供首块消费，普通后继块
消费前块 H 写完后发布的 `MTE3_MTE2(2+p)`。末块不生成下一 H，而是回补
`V_MTE2(2+p)` 供槽位换流后的首块或退出回收；单 chunk 同样先消费、再回补。

dense/varlen 只改变该流的 chunk 数、尾块 token 数及 GM offset，不改变物理槽和上述事件配对。
已有专项插桩记录覆盖四条用例、block 0，新增的 state 读后覆盖 UB WAR 从两条降为零；原有
L0C WAW 不计入本次变更的判定。该证据不是全部 core 和分支的验收。扩展 racecheck 时需实际
记录同核两个物理槽的多 chunk、队首变化、换流、T%64==1 空行及 varlen 不等长尾块；用例中
出现这些 shape 不能代替运行时路径命中证据，也不能将历史 case 编号直接等同于当前 JSON 覆盖。

### 其他路径的流水与任务分发

Stage 内按核内 head id 统一写一套流程，`headId&1` 选择 ping/pong L0 slot。当前 slot 的
MTE2 完成即可启动该 slot 的 VEC/Cube，不等待另一 slot；Cube->Fixpipe 和 VEC->MTE3 同理。

A5 的 FP32 scalar-g 单 head work unit额外启用跨 chunk lookahead。AIC 将 W 放在 L1 slot
0/1、K 放在 slot 2/3，按 chunk 奇偶轮转；当前 right 的 GM->L1 已下发后，立即预取下一
chunk 的 W/K，使下一块 MTE2 与当前 MTE1/MMAD/Fixpipe 重叠。AIV 同样以两个独立 input
bank 轮转 U/g，在消费当前 bank 前先下发下一 bank；Work bank 由 `MTE3_MTE2` free credit
保护，gate/alpha bank 由最终 Stage3 V consumer 发布 `V_MTE2` free credit。P/D/right/state
仍使用原 local slot 和跨核 ready/free 协议，递推 H 仍严格等待上一 chunk 的 `H_READY`。

CP Summary 和 Replay 使用通用逐 chunk 流水。2026-12-11 的对照中，启用上述
lookahead 后无初态和 FP32 初态的 g-only 模型配置耗时增加，详见算子 ATK README。

A2/A3 在无初态、多 chunk 场景为第二个 chunk 的 P scratch 预置一次 free credit，因为首
chunk 没有 Stage0/P；后续 credit 由前一 chunk Stage1 产生。round 结束时 P 与 D 两条独立
scratch 链分别回收，不能用互斥分支漏掉其中一条。

跨 work unit 使用双向收口：两个 AIV 等本 unit 的 MTE3 全部完成后发布 `ROUND_DONE`；AIC 收到
完成信号并回收 P/D/right 后才回 ACK。A5 的 DONE 由 `PIPE_MTE3` 发布，DONE wait 和 ACK
使用 `PIPE_S` 作为 scalar/control gate；下一 unit 的 kg/H/W MTE2 因而不能越过 ACK，
不会与上一 unit 的未完成写回交叠。A2/A3 用 mode2 collective 完成同等的收口。

Host 将 `(sequence, value_head)` 展平为连续 head task。设有效 sequence 数为 `N`、物理 AIC
核数为 `C`，则 `totalHeadTasks=N*HV`、`headsPerCore=ceil(totalHeadTasks/C)`，实际启动核数为
`blockDim=ceil(totalHeadTasks/headsPerCore)`。第 `coreIdx` 个 AIC 处理连续区间
`[coreIdx*headsPerCore, min((coreIdx+1)*headsPerCore, totalHeadTasks))`，不再把同一 sequence
的全部 head round 绑定到一个核。核内区间跨越 sequence 边界时必须拆分 work unit；同一
sequence 内也按连续 value head 每四个一组拆分，因此每个 unit 最多四个 head。每个 head
的全部 chunk 递推仍固定在同一核并顺序执行，不依赖 block 启动顺序建立状态依赖。

A2 scalar-g 的 BF16 state 复用 gated preload，其 P workspace 固定为 FP32。
A2 scalar-g 的 FP32 state 同样使用 gated preload；当输出 FP32 `final_state` 时，`hUpdate`
按 `GetStreamSlot(i)` 绑定物理 UB 槽，同一流跨 chunk 保持槽位不变，避免调度队列索引变化时
丢失完整 rolling state。该路径避免从 BF16 H 快照恢复造成状态精度损失，其 UB
地址与 V1 临时区按前述布局分离，读后覆盖由独立 V→MTE2 事件保护。host 的 `gatedEligible`
与 kernel 的 `FwdHGatedReusable` 保持相同条件。

## 7. 变长序列

变长模式要求 BNSD 容器 `B=1`。`cu_seqlens` 从 0 开始、以 T 结束且非递减；
`chunk_indices` 若存在，必须是 sequence-major canonical `(seq_id, chunk_id)`。连续 head task
区间跨 sequence 时按边界拆为独立 work unit；同一 sequence 的不同 value head 也可分配到
不同核。state/final_state 的首维是 sequence 数，H 的 chunk 维使用全局 chunk 前缀，各 head
的 GM 输出区间互不重叠。

## 8. TilingData

`ChunkFwdHTilingData` 只保存 host 已校验并由 kernel 直接消费的数据，不在 tiling 中保存每个
head round 的展开数组。kernel 在进入 chunk 循环前，按 `kNumHead/vNumHead` 生成
`FwdHHeadRoundPlan`，因此每个 round 的 active head 数、实际 Hk 数和 head-to-kg-slot 映射
不会随 chunk 改变。

| 字段 | 语义 |
| --- | --- |
| `batch` | dense 时为逻辑 batch 数，varlen 时为 sequence 数 |
| `seqlen` | k/w/u 容器的 token 维长度 |
| `kNumHead` / `vNumHead` | Hk/Hv 数；g-only 要求 `vNumHead % kNumHead == 0` |
| `kHeadDim` / `vHeadDim` | 当前均固定为 128 |
| `chunkSize` | 当前固定为 64 |
| `useInitialState` | 是否读取 initial_state |
| `storeFinalState` | 是否生成并写 final_state |
| `isVariedLen` | 是否启用 varlen 调度 |
| `shapeBatch` | dense 的物理 batch；varlen 固定为 1 |
| `tokenBatch` | varlen 的 sequence 数；dense 固定为 1 |
| `vWorkspaceOffset` | A2/A3 P 的 GM scratch，按 FP32 slot stride 预留 `[blockDim,4,64,128]`；实际元素为 PType |
| `vUpdateWorkspaceOffset` | Stage1 BF16 right 的 GM workspace，形状为 `[blockDim,4,64,128]` |
| `kDecayWorkspaceOffset` | FP32 rolling state 的 GM workspace，形状为 `[blockDim,4,128,128]`；A5 使用每 AIV 两份常驻 state，不访问该段 |
| `hWorkspaceOffset` | A2/A3 D 的 FP32 GM scratch，形状为 `[blockDim,4,128,128]` |

workspace 的 core 维使用实际 `blockDim`，各段按 512 Byte 对齐，并在 CANN lib-api workspace
之后额外保留运行时安全区。
A5 的 P/D 走 L0C->AIV UB，不消费对应的 P/D GM scratch；为保持跨架构统一 tiling，offset
仍由 host 生成，但 A5 kernel 不访问这些地址。

## 9. 模板参数与 TilingKey

`ChunkFwdH` 的 kernel 全局入口按以下顺序声明六个编译期模板参数：

1. `D_T_G`：g/gk dtype，支持 BF16、FP32；
2. `V_DIM`：value head dim，当前仅注册 128；
3. `USE_GK`：scalar-g 或 key-gk；
4. `USE_EXP2`：exp 或 exp2；
5. `STATE_FP32`：rolling/final state 为 BF16 或 FP32；
6. `STATE_V_FIRST`：state 布局为 `[K,V]` 或 `[V,K]`。

模板声明共注册 `2 x 1 x 2 x 2 x 2 x 2 = 32` 个可达实例。host 在完成 dtype、shape、
gate 模式和 state 输出校验后，以完全相同的参数顺序调用 `GET_TPL_TILING_KEY`；kernel 直接由
对应实例构造 `GateT`、`FwdHCompilePolicy` 和 state offset，不再读取 tiling 数据做 gate mode、
指数函数、state dtype 或 state layout 的运行时分派。

state dtype 的模板选择保持运行语义优先级：存在 `initial_state` 时取 initial dtype；无 initial
但写 final state 时取 final output dtype；二者都不存在时 rolling state 固定选择 FP32。
`STATE_V_FIRST` 同时用于编译期 state 地址映射，避免热路径中的 layout 条件分支。

代码不维护手写数值 key，也不在 kernel 内使用 `TILING_KEY_IS` 做二次分派。TilingKey 数值由
目标 CANN 根据模板声明编码，只用于 host、binary metadata 和 runtime 之间的选择闭环，不作为
公开接口或跨版本稳定语义。

## 10. A5 CP 首段融合与整块递推（2026-12-10）

公开 Python/aclnn 接口不变，内部算子定义新增 scratch 输入/输出及 cp_plan 属性，需同步安装 OPP。
CP 使用独立
TilingKey；准入仍为 `B_eff*HV <= AIC/2`，短序列保留 CP key 内的单段执行。
首段融合、特殊输入摘要和整块递推参考 PR #1493，A5 沿用本平台的 VF 和同步实现。

每条原序列及最多八个 head 为一个 wave。Summary/Prefix/Replay 仍为同 stream 的三个
kernel；S=1 仅执行 Replay。首段使用真实初态执行正式递推，写 h/v_new 和下一段初态，
不生成 M0、不重算首段。中间段复用完整 128 列递推：零初态、真实 U 得 R；单位初态、
零 U 得 M。两遍顺序复用同一 AIC/AIV 流水与 UB state。中间段的 Stage1 VF
直接生成 Stage2 的右矩阵，省去临时 v_new 的 BF16 转换和 UB 写入。
最后一段仅重放。gk-only 的右矩阵等于 v_new。首段和 Replay 的 Cube 等待 Stage1
发布 right ready 后直接读取 v_new，中间段的摘要递推将右矩阵写入每核 scratch。

摘要阶段一组对应一个非尾段，重放阶段一组对应一个非首段。每组先分配 ceil(HV/2) 个
AIC，余核在摘要时优先给前组，把双 head 拆成单 head。重放时尾段接替摘要首段的核数，
中间段沿用各自的摘要核数，使按双 head 安排的短段在两个阶段都保持较小的工作量。
AIC/AIV 使用相同映射，一个 AIV 持有一个完整 head，CG=2 时两个 AIV 各自处理一个 head。
host 在合法 S 与阶段预算比例中比较 `max(summary_work)+max(replay_work)+prefix_cost`，
其中首段准备一次、中间段准备两次、非首段重放一次，并计入每核 head 数；切点按 chunk
对齐，以有界 33 项数组传递。每段至少八个 chunk，无法切分时取 S=1。
Prefix 成本按 `2.5*ceil(wave_heads*4/AIC)*(S-2)` 个 chunk 当量估计，外加固定启动成本。
28 核模型的切点为 `[0,64,96,128,143,176]`，三阶段分别使用 28/16/28 个 AIC。

Summary 四 Stage 的 L1/L0/UB 地址及 ready/free 沿用原 arch35 递推，rolling state 驻 UB。
M 递推在 Stage1 VF 的寄存器中使用 FP32 的 `+0.0 - P`，省去清零 U 的 UB 写入和等待。
单位初态生成、cast、加减、gate、状态更新及 Prefix 分解均调用 VF。
中间段的 h 暂用于递推输入，Replay 覆盖该段全部正式 h/v_new；首段输出不再覆盖。
两遍之间使用原 ROUND_DONE/ACK 完成所有 MTE3 写回后复用事件及本地数据。

摘要 GM 按 `(中间段*wave_heads+head)*2*65536` 保存 FP32 M/R，使用实际物理 KV/VK。
初态每段/head 预留 65536 字节，按原 StateT 保存。Prefix 每项持有 32 个连续物理列/行：
KV 计算 `M @ I_tile`，VK 计算 `I_tile @ M_physical`，避免标量转置。
Prefix UB 字节区间为结果 [0,16384)、state [32768,49152)、R [49152,65536)、
转换暂存 [65536,81920)、BF16 高位 [98304,131072)、低位 [131072,163840)、
M [163840,229376)，其余区域空闲；结果经消费后才发布下一轮输入。
Prefix 的 M/R/raw 在 MTE2 复用前等待 V_MTE2 和必要的 MTE3_MTE2；
加法至初态转换之间使用 PIPE_V 屏障，种子写回以 MTE3_S 收口后进入下一段。
FP32 乘法保留 BF16 高位/残差分解，Prefix 四积 FP32 累加，不能整体单次转 BF16。

Summary 使用原 BF16 快照/right 舍入，有限精度下摘要不严格仿射。BF16 state 首段保持
原舍入；后续摘要、边界及完整输出必须使用固定 acceptance_200_20 用例和原阈值验证。
workspace 有界、按 wave 复用，保留 16MiB scratch 预算，总量不得超过 200000000 字节。
性能在精度、50 次确定性和 sanitizer 内存门禁全部通过后才测，固定模型
B=1/HK=4/HV=8/T=11264/K=V=128/BT=64，gk 模式 HK=HV=8。
采用 5 次预热、20 次采样，统计每次公开调用全部目标 kernel 的 Task Duration(us) 之和。


修订说明（2026-12-12）：包含空序列的 packed 调用合法，cu_seqlens 非递减；整次调用沿用普通路径。BF16 状态的 CP 固定 S=1，逐 chunk 舍入不变；多段摘要只用于 FP32 状态。四段性能属于旧版本，当前五段数据须关联修订源码及本轮验证记录。
