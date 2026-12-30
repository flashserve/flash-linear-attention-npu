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

普通路径未请求 `final_state` 时，最后一个 chunk 只生成 `H` 和 `V_new`，跳过 Stage2/Stage3。

第 3～6 节描述普通扫描。A2 的 CP 路径复用上述逐块递推，分核、精度、存储和同步的
差异见[第 10 节](#10-a2-cp-时间轴切分)。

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
直接以 BF16 `V_new` 作为 right。A2/A3 的 KEY_GK 路径在等待本组 `P_READY` 前先取得
本地页 0 的 `IoFree`，搬入 U 首片。若需要执行 Stage3，同时把最后一行 G 放入本组独立的
`gateRaw_`。下一组可在上一组开始消费前预取这两份输入。P 仍等通知后读取，页 0 的
`IoReady` 覆盖该组首片的所有输入。没有 P 的首块也遵守相同的页所有权。

A2/A3 的 KEY_GK 只经 MTE3 写一份 `V_new`，在原来的 MTE3 位置发布 `RIGHT_READY`。
AIC 按物理 batch、全局 value head 和 chunk 起始 token 从这个输出读回 right。
尾块仍先清零 L1 并仅加载有效行。`RIGHT_FREE` 的时序不变。其余路径保留原 right 写回。

arch22 的分块路径 `ConsumeStage1Head` 在 FP32 state 无初态时写出全零的首块 H。
每个 head 在 `raw_[slot]` 的 buf 0 中只生成一次 BF16 零块，经一次 `V_MTE3` 同步后，
MTE3 重复读取该块，按每次 8 行或 16 行写满 128 行。整组搬运只消费一次
`IoFreeEvent(slot, 0)`，最后一次搬运后才通过 `MTE3_MTE2` 归还，供后续装载复用。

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

A2/A3 的 KEY_GK 仍等本组 `D_READY` 后读取 D 首片。对第 i 片，若还有下一片，
先在另一页等 `IoFree` 并提交第 i+1 片的 MTE2，再等本页的 `IoReady` 并计算第 i 片。
首片消费 Stage1 保留的 G 尾行。每片沿用原有 V 到 MTE3 的交接和用完后的页释放。
对逻辑布局为 `[K,V]` 的 FP32 常驻状态，非首块的乘法直接读上一块写回的状态。
首块初态处理、递推状态写回的 `Adds(0)`、BF16 快照转换和终态写出顺序保持不变。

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

变长模式要求 BNSD 容器 `B=1`。`cu_seqlens` 从 0 开始、以 T 结束且非递减。
A2 只用非空序列计算 CP 链数与最短扫描长度。普通路径仍按原始序列数分核。
空序列没有 chunk 和 token，递推为恒等映射。
若请求末态，在 CP、gated 或通用扫描开始前，由每个 AIC 组的第一个 AIV
按原序列编号轮转处理，逐 head 原样复制物理初态或补零。临时 UB 至多 64 KiB，
写回完成后才交给扫描器复用。该步骤与非空序列写回区间互斥，无需跨核同步。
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
| `batch` | dense 时为逻辑 batch 数。变长时普通路径为原序列数，A2 CP 为非空序列数 |
| `coreTaskBounds` | 普通扫描可存分核边界。A2 变长 CP 时按非空序列顺序存放原序号和全局 chunk 前缀，`coreBoundCount=0` |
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
| `vUpdateWorkspaceOffset` | Stage1 BF16 right 的 GM workspace，A2/A3 KEY_GK 仅保留空间并直接使用 V_new，形状为 `[blockDim,4,64,128]` |
| `kDecayWorkspaceOffset` | FP32 rolling state 的 GM workspace，形状为 `[blockDim,4,128,128]`；A5 使用每 AIV 两份常驻 state，不访问该段 |
| `hWorkspaceOffset` | A2/A3 D 的 FP32 GM scratch，形状为 `[blockDim,4,128,128]` |
| `cpSegments` | CP 段数，普通路径为 0 |
| `cpWorkspaceOffset` | CP 专用区域相对用户 workspace 的字节偏移，位于 D scratch 之后，按 512 B 对齐 |

workspace 的 core 维使用实际 `blockDim`，各段按 512 Byte 对齐，并在 CANN lib-api workspace
之后额外保留运行时安全区。
A5 的 P/D 走 L0C->AIV UB，不消费对应的 P/D GM scratch；为保持跨架构统一 tiling，offset
仍由 host 生成，但 A5 kernel 不访问这些地址。

## 9. 模板参数与 TilingKey

全局入口和 `GET_TPL_TILING_KEY` 共用九个模板参数，顺序为 `D_T_G`、`V_DIM`、
`USE_GK`、`USE_EXP2`、`STATE_FP32`、`STATE_V_FIRST`、`STORE_FINAL`、`DENSE_T16`、`USE_CP`。
`V_DIM` 始终表示物理维度 128。Host 仅在 `DAV_2201` 上且 CP 计划成立时设置 `USE_CP=1`。
设备入口通过 `FwdHKernelTraits` 统一生成 `CompilePolicy`，A2 的 `RunFwdHTyped`
通过 `if constexpr (USE_CP)` 分派到 CP 或普通扫描。

| 路径 | `USE_CP` | `STORE_FINAL` | `DENSE_T16` | 模板组合数 |
| --- | --- | --- | --- | ---: |
| 普通扫描 | 0 | 用户是否请求末态 | 按定长单 slot 条件选择 | 128 |
| FP32 state CP | 1 | 1 | 1 | 16 |
| BF16 state CP | 1 | 1 | 0 | 16 |

两条 CP 路径均需计算内部段状态，因此 `STORE_FINAL` 固定为 1。原始
`tiling.storeFinalState` 仍控制空序列补写和末段的公开末态输出。

state dtype 的模板选择保持运行语义优先级：存在 `initial_state` 时取 initial dtype；无 initial
但写 final state 时取 final output dtype；二者都不存在时 rolling state 固定选择 FP32。
`STATE_V_FIRST` 同时用于编译期 state 地址映射，避免热路径中的 layout 条件分支。

代码不维护手写数值 key，也不在 kernel 内使用 `TILING_KEY_IS` 做二次分派。TilingKey 数值由
目标 CANN 根据模板声明编码，只用于 host、binary metadata 和 runtime 之间的选择闭环，不作为
公开接口或跨版本稳定语义。

## 10. A2 CP 时间轴切分

当独立的 `(sequence, value head)` 递推链较少、每条链较长时，CP 沿 chunk 边界切段，
用空闲核并行扫描不同段。段内保持顺序递推，段间通过前缀计算传递状态。

### 准入与分核

Host 仅在 `DAV_2201` 上调用 [PlanCpArch22](../op_host/chunk_fwd_h_tiling_processor.h)。
设 `C` 为可用 AIC 数，`A` 为非空序列数（定长时为 B），`L=A*HV` 为链数，
`N_min` 为最短非空序列的 chunk 数，`J` 为段数。g 和 gk 使用相同的准入条件。

```text
0 < L ≤ floor(C/2) 且 N_min ≥ 80 且 (10*L ≤ 3*C 或 N_min ≥ 128)
Q = A * ceil(HV/2)
J = min(floor(N_min/16) - 1, floor(C/Q))       # FP32 state
J = min(floor(N_min/16) - 1, 1 + floor(C/L))   # BF16 state
J ≥ 3，blockDim = min(C, (J-1)*L)
```

变长时要求 L0 提供有效的逐序列 chunk 计数表。`coreTaskBounds` 最多容纳 16 条非空
序列的映射。摘要与段入口按非空序列编号 `seq` 寻址，公开初态和末态按原序号寻址。
每段的 `h` 起点为全局 chunk 前缀加上段起始块号。L0 内部采用 BSND 时，仅 `k` 改用
BSND 寻址，token 步长为 `HK*128` 个元素，`w/u/g/gk` 保持 head-major 布局。

准入失败时沿用普通分核，scalar-g 走 gated preload，gk 走通用扫描。命中时设置
`SetScheduleMode(1)`，按第 9 节的 TilingKey 分派。[设备调度](../op_kernel/arch22/chunk_fwd_h_cp.h)
按每条序列自身的 chunk 数 `N` 计算 `q=floor(N/(J+1))`。首段长 `2q`，中间段各长
`q`（`J=5` 时为 `q-2`），尾段接收余量和可能的非整块。

摘要与重算各分 `J-1` 组，组号 `r` 从 0 开始，分别处理段 `r` 和 `r+1`。

- **FP32 state** 每组先分 `Q` 个 AIC，每核处理同一序列的一个或两个连续 head。
  余核用于把双 head 拆为单 head，摘要优先扩首组，重算优先扩尾组。每个 AIV
  至多处理一个 head，定长与变长扫描内部均使用 T16。
- **BF16 state** 每组分 `L` 个 AIC，每核处理一条链，`core=r*L+seq*HV+hv`。
  [混合精度扫描](../op_kernel/arch22/chunk_fwd_h_cp_mixed_vec.h) 中，两个 AIV 各负责最多
  32 个 token 和 64 行物理状态。尾块中没有有效 token 的 AIV 仍参与同步和状态更新。

以 g-only 的 `C=20, B=1, HK=4, HV=8, T=11264` 为例，`N=176`，`L=8`，`Q=4`。

| StateT | 段长（chunk） | blockDim | 摘要各组 AIC 数 | 重算各组 AIC 数 |
| --- | --- | ---: | --- | --- |
| FP32 | 58 / 27 / 27 / 27 / 37 | 20 | 8 / 4 / 4 / 4 | 4 / 4 / 4 / 8 |
| BF16 | 88 / 44 / 44 | 16 | 8 / 8 | 8 / 8 |

### 段摘要、前缀与重算

忽略舍入，固定 K、W 和门控后，每段对入口状态的作用是仿射变换。记 `S_p` 为段 `p`
的入口状态，`Scan_p(S,U)` 为从状态 S 开始、使用输入 U 扫描该段得到的末态。

```text
B_p = Scan_p(0, U_p)               # 零初态下的输入贡献
M_p = Scan_p(I, 0)                 # 单位阵初态、零 U 下的状态变换
S_{p+1}   = M_p @ S_p + B_p        # KV
S_{p+1}^T = S_p^T @ M_p^T + B_p^T  # VK，按物理顺序计算
```

1. **摘要阶段**从用户初态或零开始扫描段 0，直接输出 `h/v_new` 并保存 `S_1`。
   中间段 `1..J-2` 并行计算，各段先求 `B_p` 再求 `M_p`，不写 `v_new`。尾段无需摘要。
2. **前缀阶段**由前 `L` 个 AI Core 各负责一条链，按 `p=1..J-2` 依次计算下一段入口。
   [MergeCpFp32](../op_kernel/arch22/chunk_fwd_h_cube.h) 关闭 HF32，使用 FP32 输入和累加，
   将 `128×128` 的乘积分为四个 `64×64` 输出块，Fixpipe 写回 GM。同核的两个 AIV
   分别处理物理行 `[0,64)` 和 `[64,128)`，用 FP32 加上对应的 `B_p` 并写回下一段入口。
   KV 和 VK 布局均按连续地址平分，两个 AIV 始终处理同一条链。
3. **重算阶段**从各段入口（seed）并行扫描段 `1..J-1` 的真实输入，写本段 `h/v_new`。
   仅尾段在请求时写公开末态。即使未请求末态，段内扫描也执行最后一块的 Stage2/Stage3。

| StateT | 首段与重算 | 中间段摘要 | 前缀乘法与段入口 |
| --- | --- | --- | --- |
| FP32 | FP32 递推 | FP32 递推 | Cube 直接读取 `M[p]` 和 `seed[p]`。AIV 将加法结果写入 FP32 `seed[p+1]`，供下一轮和重算读取 |
| BF16 | 初态扩为 FP32，段内按 FP32 递推，H 和公开末态写回 BF16 | P 与递推状态均为 FP32 | 首段直接输出 FP32 的 `S_1`，前缀结果以 FP32 供下一轮和重算读取 |

两条路径的摘要均将 H 和 right 舍入为 BF16，段变换只近似满足仿射关系。
BF16 state 的 CP 路径与普通扫描的逐块状态舍入不同。误差可能随段长和门控放大，
影响 `h`、`v_new` 和 `final_state`。

### 存储与同步

令 `F=L*128*128*4` 字节，表示所有链各存一份 FP32 矩阵的大小。下表各区从
`cpWorkspaceOffset` 起顺序排列，每槽按 `seq*HV+hv` 索引。仅 FP32 state 路径在末尾
另预留 16 KiB 零 U，BF16 state 路径直接在 UB 中生成零值。

| StateT | 各区大小（按地址递增） | 槽号与复用 |
| --- | --- | --- |
| FP32 | `M/B/seed` 各 `J*F`，单位阵 `F`，乘积 `F` | 各槽按段号 `p` 索引。摘要暂用本段 `h` 存快照，重算时覆盖。前缀结束后 `B[p]` 可接收丢弃的段末态 |
| BF16 | `M/B` 各 `(J-2)*F`，FP32 seed `(J-1)*F`，单位阵和乘积各 `F` | 段 p 的摘要和入口按 `p-1` 索引。另复用每核 kDecay 区的前 64 KiB，交替存放两份 BF16 H 快照 |

[Host Tiling](../op_host/chunk_fwd_h_tiling_processor.h) 按实际启动的 `blockDim` 计算公共
workspace。每核预留 4 个 head 槽，P、right、kDecay 和 D 分别占 128、64、256 和
256 KiB，合计 704 KiB。BF16 state 复用的 H 快照已计入 kDecay 区。

下式以字节为单位，`W_lib` 为平台返回的 `GetLibApiWorkSpaceSize()`，
`AlignUp512` 表示向上对齐到 512 字节。公共区前和 CP 专用区后各预留 16 MiB。

```text
W_common = blockDim * 704 * 1024
cpWorkspaceOffset = AlignUp512(W_lib + 16 * 1024 * 1024 + W_common)
W_cp = (3*J + 2) * F + 16 * 1024    # FP32 state
W_cp = (3*J - 3) * F                # BF16 state
workspaceSize = cpWorkspaceOffset + W_cp + 16 * 1024 * 1024
```

BF16 state 路径的扫描每个 AIV 使用 120 KiB UB，摘要的两次扫描间使用 ID 8
完成 DONE/ACK 后复用私有 H。两条路径的前缀同步方式相同。

扫描和前缀分时复用片上空间。前缀每个 AIV 使用 64 KiB UB，半片乘积和 `B_p` 各占
32 KiB，加法结果覆盖 UB 中的乘积。前缀矩阵乘使用 128 KiB L1、各 32 KiB L0A/L0B 和 16 KiB L0C。

段内 mode 2 的 P、D、right 和 H 分别使用 ID 0、2、4、6。前缀每轮使用同核 mode 2 双向同步。
AIC 在 Fixpipe 写完全部乘积后发送 ID 9，两个 AIV 各等待一次再读取乘积。
两个 AIV 在 MTE3 写完各自的半片入口后分别发送 ID 10，AIC 等待两者完成后才可读取
下一段入口并复用乘积区。最后一轮也完成配对，避免遗留信号。

所有启动核在常量初始化、段摘要和前缀结束后各执行一次 `SyncAll<false>()`，共 3 次。
未分配前缀任务的核跳过局部同步，仍参加全核同步。重算按段重新分核，须等所有链的入口
写回且 `B_p` 读取结束后才能开始。
