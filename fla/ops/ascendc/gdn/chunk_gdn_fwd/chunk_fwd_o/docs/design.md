# ChunkFwdO A6 差异设计

方案设计规则版本：V2

## 1. 目标

接口见 [api.md](api.md)。以 A5 134524a6 为基线，按用户提供的三 head 详设和 a6_chunk_fwd_o.drawio 实现 arch92，两条路径均保留与 arch35 对应的文件层级。
本次不设性能验收目标。用户提供的 A6 1:1、UB→L1、Stage3 两次 VF 方案是本次架构输入，替代通用参考的 1:2 和 GM 中转映射。

## 2. Stage 详设

以下优化路径资源与公式来自用户详设；兼容路径差异及稳定性分析见末尾。

### 优化路径原始设计

## 1. 核心改动一览

| 项目 | A5 arch35 | A6 arch92 方案 |
| --- | --- | --- |
| 核配比 | 32 AIC : 64 AIV，MIX 1:2 | 64 AIC : 64 AIV，MIX 1:1 |
| 单 AIV UB | 248 KB，TBuf 248 KB | 物理 384 KB，按当前 arch92 Prepare 的 376 KB 可用预算设计 |
| 工作项 | 两个 AIV 分担同一 chunk 的一组 hv，组长上限为 4（GVA=3 时为 3） | 按 (chunk, hv) 连续均分，单 AIV 处理整包。每包最多 3 个 hv，不跨 chunk，包内槽号从 0 开始 |
| L0C→UB | 整块 FP32 ND 发往 owner subblock | 整块 FP32 ND 发往唯一 AIV；消除 owner 路由 |
| UB→L1 | owner AIV 将整块 A_prime 从 ND 按 16 列条带写入 L1 Nz | 单 AIV 生产完整 A_prime，直接写对应 L1 槽；保留 Cube 所需的布局重排 |
| UB / L1 布局覆盖范围 | 248 KB/AIV；352 KB/AIC | **313.5 KB/AIV；264 KB/AIC** |
| 同步 | 两个 AIV 都参加 mode 0x2 握手 | 1:1 mode 0x4；QK/QH 分别发 ready，Stage3 两次 VF 独立等待，Stage 5 结束后归还整组 UB |

## 2. 数学依赖与 Stage 划分

设 `c` 为全局 chunk，`r` 为轮内 head，`hv=hvBase+r`，`hk=hv/GVA`（整数除法）。有效行 `1≤m≤64`。Q/K 为 BF16 [m,128]，来自 hk。H 为 BF16 逻辑 [128,128]，V 为 BF16 [m,128]，g 为 [m]，来自 hv。所有 Cube 累加为 FP32。

### 2.1 基础公式

对一个 chunk 和一个 value head，`H` 是进入该 chunk 时的状态快照，`V` 是当前块的 value 输入（GDN 前向由 `chunk_fwd_h` 提供 `v_new`）。公式中的 `g[i]` 表示第 i 个 token 的 FP32 gate 值。`E(x)` 在 `use_exp2=true` 时表示 `2^x`，实现为 FP32 `Exp(x × ln2)`，否则为 FP32 `Exp(x)`。

```text
Stage 1  gate_o[i] = E(g[i])
         gate_A[i,j] = E(g[i] − g[j])
Stage 2  A_raw = Q @ Kᵀ
         O_s_raw = Q @ H
Stage 3  A_prime = BF16(causal(A_raw ⊙ gate_A))
         O_s_prime = gate_o ⊙ O_s_raw
Stage 4  O_l = A_prime @ V
Stage 5  O = BF16((O_s_prime + O_l) × scale)
```

`causal(X)` 仅保留 `0 ≤ j ≤ i < m` 的元素，其余置零。`⊙` 表示逐元素乘，`gate_o ⊙ O_s_raw` 按行广播，对应 `O_s_prime[i,:] = gate_o[i] × O_s_raw[i,:]`。`BF16` 表示舍入到最近的 BF16 值，恰好居中时取偶数。

`O_s_prime` 是由历史状态 H 得到的贡献，`O_l` 是用因果权重 A_prime 聚合当前块 V 得到的贡献。S5 在两路贡献相加后统一乘 scale。

### 2.2 各 Stage 的职责

| Stage | 单元 | 做什么 | 公式与写出 | 依赖 |
| --- | --- | --- | --- | --- |
| Stage1 gate | Vector | 准备两类门控权重。`gate_o` 用于历史状态项，`gate_A` 用于块内 token 对。 | `gate_o[i] = E(g[i])`；有效域内 `gate_A[i,j] = E(g[i] − g[j])` | g 到 UB；与 S2 独立 |
| Stage2 原始矩阵 | Cube | 计算块内 Q/K 原始得分，以及当前 Q 对历史状态 H 的投影。 | `A_raw = Q @ Kᵀ`，FP32 [64,64]；`O_s_raw = Q @ H`，FP32 [64,128]；两者 Fixpipe 转 ND 到 UB | Q/K/H 到 L1；核内同一 (chunk, hk) 跨包共享 Q/K |
| Stage3 门控 | Vector | 给两路结果施加门控。块内得分裁成因果下三角并转 BF16，历史项按行缩放。 | `A_prime = BF16(causal(A_raw ⊙ gate_A))`；`O_s_prime = gate_o ⊙ O_s_raw`，FP32 原位 | `A_prime` 等 `A_raw` 和 `gate_A`；`O_s_prime` 等 `O_s_raw` 和 `gate_o` |
| Stage4 块内输出 | Cube | 用因果得分对当前块的 V 加权求和，得到块内贡献。 | `O_l = A_prime @ V`，逻辑 FP32 [m,128]，Fixpipe 转 ND 到 UB | 本 head A_prime 和 V |
| Stage5 合成 | Vector | 合并块内贡献和历史贡献，统一乘 scale，转换并写出最终 O。 | `O = BF16((O_s_prime + O_l) × scale)`，加法和缩放为 FP32，BF16 O 从 UB 写 GM | 本 head O_s_prime / O_l |

## 3. 流水伪代码与同步闭环

以下是指令下发语义。PIPE_S 等待在下发端阻塞，其他 Wait 放到表内目标 pipe。每个 ready 绑定工作项和本地槽。跨核使用 mode 0x4，表中的 13 个候选 flag ID 在仓内 arch92 Prepare 使用的 0–15 范围内，落地时按目标 SDK 校验。

| 同步资源 | 数量与方向 | 用法和回收点 |
| --- | --- | --- |
| G_READY | 3 个 MTE2_V | 每 head 每组搬 g 后置位，S1 consume。下组 g scratch 的 MTE2 覆盖另受下述 G_FREE 约束 |
| G_FREE | 3 个 V_MTE2 | 初始化空闲；S1 完成读 g 后发出，下组 MTE2 等待后写入；退出逐槽 drain |
| QK ready/free | 每方向 3 个 MTE2_MTE1 / MTE1_MTE2 | Q/K 作为一对。第一个引用产生 ready，最后一次 QH MTE1 读完归还，期间按 MTE1 FIFO 供同 hk 的其他 GEMM 使用 |
| HV ready/free | 每方向 3 个 MTE2_MTE1 / MTE1_MTE2 | 同 r 的 H 和 V 顺序使用同一事件。H 被 QH MTE1 读完 → V MTE2；V 被 AV MTE1 读完 → 下组 H MTE2 |
| L0A/B 与 L0C | 每方向 2 个 M_MTE1、MTE1_M、M_FIX、FIX_M | AB 同槽轮换，Cube 读完释放 AB；Fixpipe 读完释放 C。初始化 AB/C free，退出收齐 |
| A_RAW_READY | 3 个跨核，FIX → V，候选 ID 0–2 | A_raw 写完，S3 的 A_prime VF 可读取 |
| OS_RAW_READY | 3 个跨核，FIX → V，候选 ID 3–5 | O_s_raw 写完，S3 的 O_s_prime VF 可原位更新 |
| APRIME_UB_READY / O_UB_READY | 各 3 个 V_MTE3 | 前者保护 A_prime，后者保护压缩 O，按独立事件分配 |
| APRIME_READY | 3 个跨核，MTE3 → MTE1，候选 ID 6–8 | A_prime 所有条带写 L1 完成。MTE1 等本 head 该信号以及本地 V ready |
| OL_READY | 3 个跨核，FIX → V，候选 ID 9–11 | 本 head O_l 写 UB 完成 |
| ROUND_DONE | 1 个跨核，MTE3 → S，候选 ID 12 | 每个非空轮次最后一个 O 写回之后发布；AIC 在下一组首个 S2 或退出时消耗 |

## 4. UB 分配与生命周期

A6 Vector 用 `AscendC::TOTAL_UB_SIZE` 和 `AscendC::TOTAL_L1_SIZE` 初始化 UB 和 L1 的 TBuf。单位 KB，1 KB=1024 B，区间右开。每行按 `base+r*stride` 定位，所有槽基址按 256 B 对齐。容量用满块，尾组只使用 `r<n`。未写入的静态槽空闲，空闲时仍保留地址。

| 数据 / 物理布局 | 单 head KB | Head 0 | Head 1 | Head 2 | 写入 → 最后消费 / 复用 |
| --- | ---: | --- | --- | --- | --- |
| gate_o，FP32 [64] | 0.25 | [0,0.25) | [0.25,0.5) | [0.5,0.75) | S1 → S3 的 O_s_prime VF |
| gate_A，FP32 ND [64,64] | 16 | [0.75,16.75) | [16.75,32.75) | [32.75,48.75) | S1 → S3 的 A_prime VF |
| gScratch，FP32 [64]，支持 BF16 输入 | 0.25 | [48.75,49) | [49,49.25) | [49.25,49.5) | S1 MTE2 → S1 VF；G_FREE 后重填 |
| O_s_raw → O_s_prime，FP32 ND [64,128] | 32 | [49.5,81.5) | [81.5,113.5) | [113.5,145.5) | S2 的 QH Fixpipe → S3 的 O_s_prime VF 原位改写 → S5 VF |
| A_raw，FP32 ND [64,64] | 16 | [145.5,161.5) | [161.5,177.5) | [177.5,193.5) | S2 的 QK Fixpipe → S3 的 A_prime VF |
| O_l → O，FP32 ND [64,128] → BF16 | 32 | [193.5,225.5) | [225.5,257.5) | [257.5,289.5) | S4 Fixpipe → S5 VF；O 从各槽起点写低 16 KB，MTE3 搬出后可覆盖 |
| A_prime，BF16 ND [64,64] | 8 | [289.5,297.5) | [297.5,305.5) | [305.5,313.5) | S3 的 A_prime VF → MTE3 搬入 L1 完成 |

O_l→O 的原址压缩沿行内 64 元素 tile 正向执行。每个 tile 先读各 256 B 的 O_s_prime/O_l，再把 128 B BF16 写到基址的紧凑前缀，写区末地址不超过当前 tile 的已读末地址，后继 tile 未读 FP32 不被覆盖。保留单 VF 内 load-before-store，核对编译后访问序。

每 head **104.5 KB**，三份 **313.5 KB**。物理余量 **70.5 KB**。生成 A_prime 的 FP32 乘积和 g 的 BF16→FP32 扩展结果只驻留在 VF 寄存器中。S1 读取 gScratch 后由 G_FREE 允许后续轮次重填该槽。

## 5. L1、L0 与数据搬运

### 5.1 L1 地址

| 对象 / 物理布局 | 单份 KB | slot 0 | slot 1 | slot 2 | 生产 → 最后消费 |
| --- | ---: | --- | --- | --- | --- |
| Q BF16 packed [64,128] | 16 | [0,16) | [16,32) | [32,48) | MTE2 按不同 hk 读一次 → 最后一次 QH MTE1 |
| K BF16 packed [128,64] | 16 | [48,64) | [64,80) | [80,96) | MTE2 按不同 hk 读一次 → 最后一次 QK MTE1；与 Q 一起释放 |
| H BF16 packed [128,128] | 32 | [96,128) | [128,160) | [160,192) | S2 MTE2 → 本 head QH MTE1 |
| A_prime BF16 zN [64,64] | 8 | [192,200) | [200,208) | [208,216) | S3 MTE3 → 本 head AV MTE1 |
| V BF16 packed [64,128] | 16 | [216,232) | [232,248) | [248,264) | S4 MTE2 → 本 head AV MTE1 |

Q/K 使用 `hk % 3` 选择 L1 槽和对应的事件。单包最多覆盖三个连续 hk，因此不同 hk 不会在包内冲突。同一核组内相同 (chunk, hk) 跨包保留该槽，切换 chunk 或复用槽位前由 MTE1_MTE2 保护。H/A_prime/V slot 是轮内的 r。L1 分配 **264 KB**，以仓内 arch92 Prepare 记载的 512 KB 为预算，连续余量 **248 KB**。全部基址按 8 KB 对齐。AIC MTE1 消费的是按 CATLASS tag 定义的 A/B packed tile。A_prime 的 16 列 zN 条带排布须与 S4 的 L1A→L0A 视图逐地址对齐。

L0A/B/C 各自按 slot 0/1 轮转，字节偏移为 `slot*stride`。单份有效 tile 大小与槽间距分别如下，单位为 KiB（1024 B）；槽间距以 [chunk_fwd_o_common.h](../op_kernel/arch92/chunk_fwd_o_common.h) 的 `CHUNK_FWD_O_L0_{A,B,C}_BYTES` 为准。

| 资源 | 单份最大有效 tile | 槽间距 stride | slot 0 预留区间 | slot 1 预留区间 | 双槽预留量 / Resource 分配量 |
| --- | ---: | ---: | --- | --- | ---: |
| L0A | 16（Q） | 32 | [0,32) | [32,64) | 64 |
| L0B | 32（H） | 32 | [0,32) | [32,64) | 64 |
| L0C | 32（QH/AV） | 128 | [0,128) | [128,256) | 256 |

当前 CATLASS `Resource<Ascend960DT>` 按架构容量分配 L0A/B/C，分别为 64/64/256 KiB。有效 tile 小于槽间距时，剩余空间仍属于该槽的预留区，不能据有效数据量将其视为未分配空间；例如 L0C slot 1 的起点为 128 KiB。L0 的预留区与 UB/L1 地址预算分别计算。

### 5.2 GM 搬运与 workspace

| 对象 | 单核在一个 chunk 内的流量（n 个 hv、d 个不同 hk、m 行） | 路径 |
| --- | ---: | --- |
| Q/K | 读 `d*m*512 B` | 本核每 hk 各读一次，MTE2 转 packed L1，同组复用；QK GEMM 仍按 hv 下发 |
| H | 读 `n*32768 B` | MTE2 按 hv 读一次，K/V 视图由 state_v_first 确定 |
| V | 读 `n*m*256 B` | MTE2 按 hv 读一次，先提交下一 head 的 V |
| g | 读 `n*m*sizeof(GT) B` | AIV MTE2 按 hv 读一次 |
| O | 写 `n*m*256 B` | AIV MTE3 按 token 行写，单行 256 B，行间 gap 为 `(HV−1)*256 B` |
| 内部中间结果 | 0 B GM 中转 | A_raw/O_s_raw/O_l：L0C→UB；A_prime：UB→L1；O_s_prime 留 UB |
| varlen 元数据 | 每核组的 AIC、AIV 各解析一次当前 chunk 的索引 | chunkOffsets 取索引对，cu_seqlens 取相邻边界 |

图示满块（n=3、d=1、g 为 FP32）的 GM 张量流量为 224.75 KB，S2/S4 合计 6,291,456 MAC，三 head 的 Fixpipe 传输共 240 KB，A_prime 的 UB→L1 共 24 KB。A5 的 Q/K/H/V/g L2 Cache hint 策略作为第一版基线。按用户确认，host 与 A5 一致预留 `aicCoreNum * CHUNK_FWD_O_APRIME_WORKSPACE_BYTES`，即每 AIC 64 KiB，`aPrimeWorkspaceOffset=0`；kernel 不访问该预留区，A_prime 仍直接从 UB 搬入 L1，GM 中转流量为 0 B。总 workspace 为这笔预留加平台返回的系统 workspace。

## 6. GVA、分核与 N 选择

```text
GVA = HV / HK，HV % HK == 0，GVA ∈ [1,16]
N = 3
Nwork = chunkNum * HV
C = blockDim = aicCoreNum
q, r = divmod(Nwork, C)
begin = coreIdx * q + min(coreIdx, r)
end = begin + q + (coreIdx < r)
task = begin
while task < end:
    c, hvBegin = divmod(task, HV)
    hvEnd = hvBegin + min(HV - hvBegin, end - task)
    task += hvEnd - hvBegin
    if chunkLen(c) == 0: continue
    for hvBase in range(hvBegin, hvEnd, N):
        count = min(N, hvEnd - hvBase)
        for hv in range(hvBase, hvBase + count):
            hk = hv // GVA
            loadQK = hv == hvBegin or hv == hk * GVA
            releaseQK = hv + 1 == hvEnd or hv + 1 == (hk + 1) * GVA
```

AIC/AIV 用同一 1:1 逻辑 coreIdx 和 blockDim。按用户确认，host 与 A5 一致直接使用 `SetBlockDim(aicCoreNum)`，不按 AIV 核数或工作项数缩减。工作项不足时，无任务的核不进入工作项循环，只完成本地事件初始化与收尾。定长按 batch×chunk 网格展开，变长按元数据 pair 顺序展开，H 选择全局 chunk 对应的快照。零长度 sequence 无合法 chunk 工作项。零工作沿 host 原有空输入约定完成；只对具有正 m 和 n 的工作项进入 Stage 和握手。

图中 S1 和 S5 的 Vector 计算各占一格，S3 的两个 VF 分格。第一轮 Head 0 在 t5 生成 A_prime，t6 原位更新 O_s_prime，同时 MTE3 开始搬运 A_prime。其他 head 采用相同依赖。A_prime 的四次连续条带搬运合为一个 MTE3 格。Q、K 的 GM→L1 搬运分别画格，同一次 GEMM 的 L1→L0A 和 L1→L0B 搬运顺序执行，在 AIC MTE1 合为一格。图示配置取定长 B=1、T=4160、HK=1、HV=3、BT=64、K=V=128、g FP32、`use_exp2=true`、`state_v_first=false`、BSND。共 65 个满块、195 个 hv 任务。64 个核组中前 3 个各处理 4 个 hv，其余各处理 3 个。Core 0 处理 chunk 0 的三个 hv 和 chunk 1 的首个 hv。图中三 head 共用一份 Q/K 的部分对应 chunk 0。

Host 的 `chunkNum` 和 `vNumHead` 均为 `int64_t`。两侧从 task 到 chunk 编号、变长索引对下标、token 起点和 GM 元素偏移都用有符号 64 位计算。有效行数最多 64，包内槽号为 0～2。任务总数超过 2³² 时仍按原区间公式分核。

### 6.1 Q/K 槽位与核组边界

各 AIC 的 L1 和本地事件相互独立。`Init` 在每个 AIC 上为 Q/K 的 0～2 和 H/V 的 3～5 各置一次 `MTE1_MTE2`（free）。H 与 V 按包内槽号顺序复用同一个事件，A_prime 使用独立的跨核 flag 6～8。第 5.1 节中各张量的物理区间互不相交。

本核首次访问 (chunk, hk) 时等待 free，MTE2 写 Q/K 后发布 `MTE2_MTE1`（ready），MTE1 在首次读取前消费 ready。后续 hv 按 MTE1 的顺序复用，仍各自计算 QK。最后一个本地 hv 的 QH 读完 Q 后归还 free，退出时逐槽收齐。即使核组边界切开一个 hk，两侧也各自从自己的 free 开始。

以 HK=4、HV=16 为例，假设同一核组处理完整的 chunk 0 及 chunk 1 的开头。表中 V 编号在每个 chunk 内从 0 开始。

| chunk / 包 | hv | hk → Q/K 槽 | 搬入与释放 |
| --- | --- | --- | --- |
| 0 / 0 | V0～V2 | 0 → 0 | V0 搬入，包末保留 |
| 0 / 1 | V3～V5 | 0 → 0，1 → 1 | V3 释放槽 0，V4 搬入槽 1 |
| 0 / 2 | V6～V8 | 1 → 1，2 → 2 | V7 释放槽 1，V8 搬入槽 2 |
| 0 / 3 | V9～V11 | 2 → 2 | V11 释放槽 2 |
| 0 / 4 | V12～V14 | 3 → 0 | V12 等槽 0 的 free，覆盖旧 HK0 |
| 0 / 5 | V15 | 3 → 0 | 单 head 尾包，V15 释放槽 0 |
| 1 / 0 | V0～V2 | 0 → 0 | V0 等槽 0 的 free，重新搬入新 chunk 的 HK0 |

例如 GVA=4 且本核负责 V0～V7 时，三包依次为 [V0,V1,V2]、[V3,V4,V5]、[V6,V7]。V3 读完释放 HK0，V4 加载 HK1，V6 继续复用 HK1，V7 读完释放。若本核只负责 V2～V4，则 V2 加载 HK0，V3 释放 HK0，V4 加载并释放 HK1。

### 6.2 空块、尾包与 UB 复用

- AIC 和 AIV 先推进 task，再同时跳过有效行数为 0 的块。空块不产生包，不操作 Q/K 事件，也不改变上一包的待收信号。正常变长输入中，空序列不生成索引对。
- 每个非空包只处理 `slot < count`。S1 读完 gScratch 后通过 `gFree_` 允许下一次 MTE2 重填，下一次 S1 等 `gReady_`。门控结果由同一 Vector 管线上的 S3 消费。gScratch 与 S5 正在搬出的 O 不重叠。
- 每包最后一笔 O 搬出后，AIV 在 MTE3 上发一次 `ROUND_DONE`，包括 1、2 个 head 的尾包。AIC 在下一非空包首次 S2 的 L1→L0 前消费，防止新一包的 Fixpipe 提前覆盖 UB。换 chunk 不额外收发。若本核共有 P>0 个包，包间等待 P−1 次，退出再等 1 次。P=0 时两侧均不收发。
- 例如本核依次处理 4 个 hv、空块、1 个 hv，分包为 3+1、0、1。共发布 3 次，第二包、跨空块后的首包和退出时各消费一次。

### 6.3 典型分核结果

| B / T / HK / HV，BT=64 | 64 个核组下的分配 | 每核包数 | 全部核组 Q/K 逻辑加载对数 |
| --- | --- | ---: | ---: |
| 1 / 262144 / 2 / 4 | 每核 64 个完整 chunk，共 256 个 hv | 128 | 8192 |
| 4 / 512 / 2 / 8 | 每核半个 chunk，共 4 个 hv，按 3+1 分包 | 2 | 64 |
| 1 / 8192 / 8 / 32 | 每核 2 个完整 chunk，共 64 个 hv，每个 chunk 分成 10 个满包和 1 个双 head 包 | 22 | 1024 |
| 1 / 512 / 2 / 8 | 每核 1 个 hv，每个 hk 分给 4 个核组 | 1 | 64 |

三槽占用 313.5 KiB UB，四槽需要 418 KiB，超过物理预算。连续均分使每核的 hv 任务数最多相差 1。包数和有效行数仍可能不同，跨核切分 hk 会增加 Q/K 搬运量。实际收益需在 A6 测量。

## 7. 实现位置与验收

| 位置（算子目录及公共测试入口） | 实现内容 |
| --- | --- |
| `op_host/chunk_fwd_o_def.cpp`、host/kernel CMake 与打包 | 注册 `ascend960dt`，接入 arch92 编译和相应 CATLASS 版本 |
| `op_host/chunk_fwd_o_tiling.cpp`、`chunk_fwd_o_tiling_processor.h` | 识别 A6，按 BSND/TND 和形状/dtype 组合校验，设置 taskGroupSize=3、blockDim 与系统 workspace。核对 arch92 平台枚举和 AIC/AIV 可用核数 |
| `op_kernel/chunk_fwd_o_tiling_key.h`、`chunk_fwd_o.cpp` | A6 的可选 key 使用 MIX_AIC_1_1，task type 与 host key 一致；`__NPU_ARCH__==9201` 走显式 arch92 入口 |
| 新 `op_kernel/arch92/chunk_fwd_o_{common,cube,vector}.h` | UB/L1 地址、按 hv 计算的 QK/QH/AV、整 tile Fixpipe、S1/S3/S5 VF（S3 两次 VF）、五组跨核语义 flag 和本地 HardEvent 生命周期 |
| `tests/atk/chunk_fwd_o/` 及 Torch 调用 | 对齐 CPU/DUT 的 E、输出布局与 dtype，增加 A6 组合、尾块和跨工作项复用回归 |
| `python3 tests/pta/check_a6_head_packs.py`（从算子目录运行） | A6 上逐 head 独立调用，再与整包输出逐元素零容差比较。覆盖核组切分同一 hk、跨 hk 包、单/双 head 尾包、槽位回绕和变长空序列。该检查仅验证调度一致性 |


### 兼容路径差异

保持 A5 的 Cube1 QK、Vec1 gate/mask、Cube2 QH、Cube3 AV、Vec2 输出调度，以及原有 workspace 字段和计算方式。
ArchTag 改为 Ascend960DT，跨核信号 mode=0x4，单 AIV 处理整块。V128 的 L0C→UB 使用 NO_SPLIT。
UB 基础区 [0,71) KiB 不变，四个工作槽改为 64 KiB，依次为 V ping [71,135)、H ping [135,199)、V pong [199,263)、H pong [263,327)。
Vec1 scratch 为 A FP32 [327,343)、out FP32 [343,359)、out B16 [359,367)；Vec2 scratch 为 FP32/B16 ping [327,343)/[343,351)，pong [351,367)/[367,375)。
Vec1/Vec2 串行共享 scratch，最高地址 375 KiB，小于 376 KiB 可用预算；连续空闲 1 KiB。
Vec1/Vec2 每段最多 32 行，单 AIV 最多四段；段号映射为 rowStart=stage*32，末段 min(32,m-rowStart)。
Vec1 在下一段搬入前等待前段 MTE3 结束；Vec2 在覆盖输出前等待前段 MTE3，最后一段才归还工作槽。
V256 仍经 GM workspace，按原有 16 行 tile 处理，不新增 dtype、layout 或维度。
L1/L0 保留 A5 分配及 block_mmad 容量断言。所有兼容路径 ready 在 PIPE_S 消费以保留 A5 下发顺序，set 保留原生产 pipe，mode 改为 0x4。

### 稳定性与复用审查

优化路径只在有效因果域计算 gate_A：无效差值在 Exp 前置零，Exp 后置零；S3 在乘法前屏蔽无效 A_raw，避免 padding 的 NaN/Inf 传播。
有效域不改变 A5 的指数、舍入和累加顺序；任意有限 g 并不保证指数有限，输入值域沿用现有用例，不能宣称全值域精度。
gScratch 的 BF16 输入先加载到寄存器再扩展到 FP32，扩展结果只驻留寄存器，尾行显式归零；每槽 V_MTE2 free 防止下一工作项提前覆盖。
本核当前 chunk 内该 hk 的最后一次 QH 读完 L1 后，MTE1 发布 Q/K free。H/V 顺序复用同一事件，退出时回收 L0A/B/C 和 L1 的 free 事件。
AIC 和 AIV 分别按第 6 节的双层循环调度。外层依次解析核内连续区间涉及的 chunk 并跳过空块。内层按 `taskGroupSize` 递增 `hvBase`，最后一包截到本核的 `hvEnd`。AIV 在本包最后一笔输出写回后由 MTE3 发布 `ROUND_DONE`。AIC 可以在等待前发起下一包首个 H 的搬运，遇到本核新的一组 (chunk, hk) 时也可搬入 Q/K。AIC 在下一包首个 S2 的 L1→L0 前或退出时消费该信号。

兼容路径最后按实际使用过的 streamId 收回 vec2Done，不能假定单任务使用 slot 0；scheduler 初始 currStage=1。公共 block_mmad 的 CopyL0CToDst 选择为 9201 补齐，3510/2201 保持原分支。
