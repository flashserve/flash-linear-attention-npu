# KDA RecoverSSM A2 A3 A5 详细设计

方案设计规则版本：V2

## 1. 目标与结构

设计依据为 [Python 与 ACLNN 接口](api.md)。A2/A3 与 A5 共享一个融合 Stage 的输入和写回语义，根据芯片架构选择行分片、UB 布局与向量实现。

### 1.1 完整接口语义

Verify 按批内行 b 产生归一化 key、逐列衰减系数 decay 和已应用 beta 的 correction。上游生成提交计划。D 为层数，B 为请求数，P 为物理块容量，R 为记录容量且 R≥B。层 d 的源状态取 state[src]，src=state_indices[b]；输入缓存取记录行 b。各层按 hv 对应 hk=hv//(HV//HK)，在 FP32 中按 token 顺序更新：

```text
X[0] = state[d][src,hv]
X[t+1,v,j] = X[t,v,j]*decay[d][b,hk,t,j] + correction[d][b,hv,t,v]*normalized_key[d][b,hk,t,j]
```

普通模式使用 commit_lens，忽略四个可选向量。对齐模式要求四个可选向量全部提供。卷积始终用 T=commit_lens[b]；状态普通分支读 state_commit_lens[b]，边界分支读 boundary_commit_lens[b]。对每个有效请求仅一个分支取 T，另一个取零；L=boundary_recovery_lens[b] 仅在有效边界分支使用。重放到 L 时保存 X[L]，继续到 T 时保存 X[T]，转换为状态 dtype 写回。卷积从提交前的源窗口 [T-1,T-1+F) 和有效的 [L-1,L-1+F) 复制到对应目标的 [0,F)。

空请求、源块或最终块号≤null_block_id 时跳过。有效目标和源均须在 [0,P) 内；跨请求写范围互斥并避开其他请求的源块。源可与目标重合。边界和最终目标相同仅在 L=T 时合法，同址窗口与状态只需写一次。

#### 输入存储类型

| 逻辑输入 | Python 参数 | 每层逻辑形状 | 存储 dtype |
| --- | --- | --- | --- |
| `initial_state` | `state` | `[P, HV, V, K]` | BF16 / FP32 |
| `conv_state` | `conv` | `[P, C, W]` | FP16 / BF16 |
| `correction` | `correction` | `[R, HV, S, V]` | FP32 |
| `normalized_k` | `normalized_key` | `[R, HK, S, K]` | BF16 |
| `decay` | `decay` | `[R, HK, S, K]` | BF16 |

状态池和卷积池的 dtype 独立选择，共四种组合。同一列表内所有层的 dtype 必须一致。边界和最终状态按 `initial_state` 的 dtype 写回，卷积窗口按 `conv_state` 的原始位模式复制。

## 2. Stage 0 完整详设

### 2.1 计算图、Stage 与分核

```mermaid
flowchart LR
    Verify[Verify] --> Cache[correction normalized_key 和 decay]
    Meta[上游请求元数据] --> Load[任务校验和输入搬运]
    Initial_state[源 initial_state] --> Load
    Cache --> Load
    Load --> Replay[串行 FP32 状态递推]
    Replay -->|第 L 步| Boundary[边界快照]
    Replay -->|第 T 步| Final[KDA 最终快照]
    Replay --> Compact[并行卷积历史整理]
    Meta --> Compact
    ConvState[源卷积状态] --> Compact

    Meta --> Compact
    ConvState[源卷积状态] --> Compact
    Compact --> Output[卷积最终历史与可选边界历史]
```

`D` 为层数，`B` 为请求数，`H` 为每层 head 数，`P` 为状态块容量，`S` 为每块缓存 token 容量，`T=commit_len` 为重放长度，`L=boundary_recovery_len` 为边界前缀长度。固定 `K=V=128`，value head `h` 访问 `hk = h // (HV // HK)` 的 normalized_key、decay。一个逻辑工作项对应 `(d,b)`，KDA 状态递推和卷积历史整理在该任务内并行推进。

A2、A3、A5 均采用 Vector-only launcher，AIC 空闲。A2/A3 每个逻辑工作项由两个 AIV 协同完成，分别处理 initial_state 的 V 行区间 `[0,64)` 和 `[64,128)`，对应的逻辑 boundary_state 槽也按相同区间分置于两个 AIV 的本地 UB。两个 AIV 各自按 head 顺序完成负责的 KDA 行，并分担不重叠的卷积通道片。A5 每个逻辑工作项由一个 AIV 完成全部 128 行和全部卷积通道。该分工由 UB 峰值决定：单 AIV 在 A2/A3 上容纳不下完整状态双缓冲及 65536 B boundary_state。

```text
Nwork = D*B
groups = min(floor(availableAiv/2), Nwork)   # A2/A3
blockDim = 2*groups
group = aivId/2
work = group + iteration*groups, work < Nwork
if D >= groups:
    d, b = work % D, work / D
else:
    d, b = work / B, work % B
aivLane = aivId % 2                       # A2/A3
v in [64*aivLane, 64*(aivLane+1)), k in [0,K)

# A5
blockDim = min(availableAiv, Nwork)
work = aivId + iteration*blockDim, work < Nwork
d = work/B
b = work % B
if S <= 8 and D >= blockDim and Nwork > blockDim:
    b = (b + d) % B
v in [0,128), k in [0,K)
```

这段伪代码把层和请求组成融合任务。总任务数 `Nwork=D*B`，任务编号 `work` 从 0 到 `Nwork-1`。A2/A3 在层数不小于 group 数时，把同一请求的连续层分派给不同 group，避免短请求和长请求长期固定在不同核上。其余情况下按请求号先递增；每个任务处理该层的全部 `H` 个 head。卷积历史整理使用相同的 `(d,b)`，可与这些 head 的 KDA 重放并行执行。

- **A2/A3**：两个相邻的 block 组成一个 group，`aivId/2` 得到 group 编号，`aivId%2` 得到组内 AIV 编号。组内 AIV 0 负责状态行 `[0,64)`，AIV 1 负责 `[64,128)`。每个 AIV 以 `groups` 为步长处理后续任务，所以 AIV 数量少于任务数时仍能覆盖全部任务。
- **A5**：一个 block 对应一个 AIV。AIV 以 `blockDim` 为步长处理任务，负责完整的状态行 `[0,128)`。上面的 work 公式枚举候选任务。FindNextWork 从本 AIV 的起始编号或当前 work 加 blockDim 开始，沿同一步长跳过无效或空请求，返回下一有效 work，或在遍历结束时返回 Nwork。所有支持的 dtype 组合均按上述尺寸条件决定是否按层循环平移请求编号，分散各 AIV 长期处理同一组接受长度的情况。每层仍遍历全部请求一次；初态预取和卷积整理都使用平移后的请求元数据。在这条路径上，初态读和最终、边界状态写设置 `CACHE_MODE_DISABLE`，用于流式访问状态池。
- `blockDim` 是启动的逻辑 block 数。A2/A3 每个 group 启动 2 个 block，因此 `blockDim=2*groups`；A5 每个任务最多启动一个 block。
- `k` 是 K 维列下标，范围为 `[0,K)`。它与行下标 `v` 一起定位当前状态矩阵中的元素。

KDA 对每个 token 的递推为 读取缓存的逐列 decay，然后令 `X[t+1,v,k]=X[t,v,k]*decay+correction[t,v]*normalized_key[t,k]`。`t` 按序从 0 递增到 `T-1`。处理完第 `L` 个 token 时保存边界状态，处理完第 `T` 个 token 时保存最终状态。并行的卷积路径将源块中最终窗口 `[T-1,T-1+F)` 复制到最终目标的 `[0,F)`；有边界快照时，还将 `[L-1,L-1+F)` 复制到边界目标的 `[0,F)`。

work 和地址用 64 位计算，除法向下取整。必传请求数组始终存在且 B 至少为 1；设备按各请求的 commit_len 跳过空请求的读写，全零批仍可启动 kernel。A2/A3 的 `blockDim=2*groups`，两个相邻 block 属于同一逻辑工作项；每个 AIV 处理 `floor(Nwork/groups)+(groupId<Nwork%groups)` 项，波数为 `ceil(Nwork/groups)`。A5 的 `blockDim=min(availableAiv,Nwork)`，按单 AIV grid-stride 分派。参考用例 D=2、B=2 时有 4 个融合工作项。S=0 时所有合法请求均为 T=0 的空请求。T=0 时跳过 KDA 与卷积写入，避免访问负的 T-1 窗口。Stage 依据 SoC 和 initial_state dtype 选择行分工及转换路径，并按卷积布局选择搬运路径。

| Stage | 类型及执行单元 | 功能 | 主要空间 |
| --- | --- | --- | --- |
| 0 | Vector；A2/A3 每工作项 2 个 AIV，A5 每工作项 1 个 AIV | 双缓冲重放 KDA initial_state，写 boundary_state 和 final_state，并整理卷积窗口 | A2/A3 每 AIV 静态分配 148736 B；A5 每 AIV 静态分配 226560 B，目标 UB 上限 248 KiB |


### 2.2 Stage 0 数据流与资源

#### Stage 0 KDA 重放与卷积整理
每个 AIV 有两个 live initial_state 槽，A2/A3 每槽容纳本核负责的 64×128 FP32 行片，A5 每槽容纳完整 128×128 状态。跨请求的源与写目标互斥由接口契约保证。A5 在当前工作项最后一个 head 的首批 token 就绪后，将下一有效工作项 head 0 的初态预取到另一个 live 槽。查找时先读取接受长度，空请求直接跳过。AIV 同时保留下一项的编号、该模式使用的请求字段和状态层基址。进入下一项后，首个 head 直接使用预取槽，等待 MTE2 完成，再按状态 dtype 解码。

normalized_key、decay 和 correction 使用双缓冲 token 输入槽。A2/A3 每槽容纳 16 个 token；A5 每槽容纳 8 个 token。每个 token 读取预计算的 decay，逐行广播 `correction[t,v]`，更新负责的 V 行及完整 128 列。按输入槽容量分批加载并递推，循环复用输入槽，不限制总 token 数。A2/A3 对单个 token 使用 Brcb 将 64 个 correction 行系数各自广播到一个 32 B 块。两组 64 列的向量指令沿 64 行重复，先用 Mul 就地计算衰减后的状态，再用 MulAddDst 将校正系数与 key 的乘积累加到 live 状态。A2/A3 到达第 L 步即写回边界状态，待 MTE3 读完后继续更新 live 槽。A5 在第 L 步将快照保存在 UB，当前 head 重放完成后先写边界，再写最终状态。L=T 时两个目标接收同一状态。

Commit 直接加载 Verify 写出的两个独立缓存，将两个 BF16 向量扩展为 FP32，衰减系数在同一 head 的各 V 行复用。端到端精度比较应使用相同的预计算缓存及其实际存储精度。

任一 dtype 组合的请求的接受长度能放进一个输入槽时（A2/A3 为 1–16，A5 为 1–8），以 head 为单位交替使用两组 live、normalized_key、decay 和 correction 槽。Vector 递推当前 head 时，MTE2 可以向另一组槽预取下一个 head。A2/A3 每个 token 的末轴连续向量各用一次 DMA。A5 在三个缓存的末轴及相邻 token 都紧密排列时，每个缓存用一次 DMA 搬入整批。其余布局按各自实际步长逐 token 寻址。A2/A3 每个 token 搬本核的 64 行 correction，A5 搬全部 128 行。当前 head 最终状态的写回可以延续到下一 head，MTE3→MTE2 保护 live 槽复用。A2/A3 的 FP32 边界直接从 live 槽写回。A5 各 head 共用一个 boundary_state 槽。复制新快照前等待上一份快照写完，当前 head 的全部 token 重放完成后才发出快照写回。工作项末尾统一等待写回。A5 以最后一个 head 实际使用的槽决定下一项的起始槽，支持奇数、偶数 head 以及短、长请求交替。

状态、correction 和 normalized_key、decay 分别按自身元素宽度搬入对应槽。BF16 输入在 MTE2 完成后展开为 FP32。对 BF16 状态，A2/A3 在边界步及最终步分别将 64×128 行片舍入到 boundary_state 槽，再按目标步长写回。A5 在边界步逐行舍入并保存到该槽，写出边界后再将最终的 128×128 状态转换到该槽。MTE3→V 保护该槽复用，跨槽长请求也采用相同的写回方式。

A5 对一个 UB token 批次调用一次向量函数。外层按重放顺序遍历 token，每步加载当前 key 和 decay 的两段 64 列向量，供 128 行共用。进入行循环前决定该步是否保存边界快照。每行从 UB 读取 FP32 工作状态，广播该行的 correction，依次执行 Mul 和 MulAddDst，写回 live 槽。边界步同时按状态池 dtype 写入边界槽。相邻 token 通过向量存储到向量加载的本地内存屏障传递 FP32 状态。

A2/A3 每个工作项由两个 AIV 按通道分片，A5 由一个 AIV 处理全部通道。PCW 的时间 stride 为 1、当前请求无边界快照，且本 AIV 的全部最终窗口按每通道 32 B 对齐后能放入 4096 B 卷积 UB 时，采用整窗口预取。首个 head 的第一批 KDA 输入就绪后发出卷积 MTE2，随后重放该 head；当前工作项的所有 head 重放结束后，通过 MTE2→MTE3 交接窗口，写回最终块，并以 MTE3→MTE2 保护卷积 UB 复用。紧密 PWC（通道步长为 1、时间步长为 C）在重放后检查窗口大小。若全部输出窗口能同时放入卷积 UB，组内 AIV 0 负责完整窗口搬运；有边界时最终窗口与边界窗口各用 2048 B，在任何 GM 写回前读齐两者。无边界时最终窗口可用全部 4096 B。其余请求在 KDA 重放后按下文的窗口分片方案整理卷积。KDA 输入的下一 token 批（如有）仍通过双缓冲预取。

对每个合法请求，使用同一组 `src,dst,boundary,T,L`。每块的元素偏移为 `block*blockStride[d]+c*channelStride[d]+u*tokenStride[d]`，字节地址由当前层逻辑首地址加该偏移乘元素字节数得到。源窗口上界为 `T-1+F<=W`，边界窗口同理。仅访问有效通道和历史位置，目标块的历史窗口以外保留原字节。

同一 AIV 按时间从小到大遍历该通道片的 `[0,F)`，时间片大小由布局和元素字节数决定。每批默认先搬运最终窗口，再搬运有效边界窗口。若最终目标与源块重合且边界有效，则先搬运边界窗口，再搬运最终窗口。每个窗口片段完成 MTE2 后交给 MTE3 写回。复用卷积时间片 UB 前须等待对应 MTE3 完成。源窗口偏移 `T-1` 和有效的 `L-1` 均非负，当前批写回的最大时间下标小于下一批的任何源时间下标，因此允许一个目标与源块重合。下一批读取前完成当前目标片写回。时间连续的布局按通道逐段搬运，通道连续的布局按时间逐行搬运。连续轴满足 DMA 条件时使用 DMA，未对齐区间、尾片或连续轴 stride 非 1 时按有效元素复制。GM 写回按实际长度执行，避免覆盖相邻通道或历史位置。

#### GM 地址与容量

Host 遍历五个 aclTensorList，从每层描述符读取该视图的 shape、dtype、逻辑首地址和全部元素步长。D 取列表长度，B 取 state_indices 的长度，F=conv[d].shape[2]-correction[d].shape[2]+1。五组动态输入按层索引提供页地址，每组共用的 stride 由第 0 层写入 tiling。workspace 计量见 [当前方案](design2.md)。workspace 上限为 209715200 B。

对任一列表 x 的第 d 层，逻辑坐标 i 的字节地址为 base(x[d]) + element_size(x[d]) × Σ i[a]·stride(x[d],a)。逻辑首地址已包含视图偏移。state 和 conv 的第一轴取物理块号；correction、normalized_key 和 decay 的第一轴取批内行号 b。同一列表各层的各轴元素步长须与该列表第 0 层完全一致；不同列表可采用不同步长。物理 PWC 的卷积页以转置后的逻辑 PCW 视图进入列表。

#### Stage 0 统一 UB 分配

各槽位按 32 B 对齐。请求字段保存在标量寄存器中。状态 UB 使用独立于 GM 的行距。卷积有独立的 4096 B 窗口，MTE2 与 MTE3 交替使用，可与向量重放重叠。

#### A2/A3，每个 AIV 处理 64 行

状态递推和 FP32 快照使用 544 B 的 UB 行距。行尾的 32 B 使相邻行的起始 bank group 逐行递进，向量读写使用 17 个搬运块的 repeat stride。两个输入批次中的 normalized_key、decay 槽均从槽首后 256 B 开始，槽容量向 512 B 对齐。BF16 系数的展开方法延续原来的分段 Cast。

| UB 地址区间（B） | 槽位 | 大小（B） | 生命周期 |
| --- | --- | ---: | --- |
| `[0,8704)`、`[8704,17408)` | normalized_key、decay 槽 0 | 各 8704 | MTE2 搬入，Vector 读取后复用 |
| `[17408,21504)` | correction 槽 0 | 4096 | Vector 读取后复用 |
| `[21504,30208)`、`[30208,38912)` | normalized_key、decay 槽 1 | 各 8704 | 与槽 0 交替 |
| `[38912,43008)` | correction 槽 1 | 4096 | 与槽 0 交替 |
| `[43008,94208)`、`[94208,145408)` | 两个工作状态槽，每槽 34816 B FP32，长缓存 BF16 时追加 16384 B 原始输入 | 各 51200 | 两个槽交替处理 head，最后一次读取或写回结束后复用 |
| `[145408,180224)` | 快照槽 | 34816 | FP32 在此重放后缀，BF16 在此保存紧凑快照。短缓存 BF16 的两个半槽随工作状态槽复用 |
| `[180224,184320)` | 行广播 scratch | 4096 | 重放期间复用 |
| `[184320,188416)` | 卷积窗口 | 4096 | MTE3 完成后复用 |
| `[188416,189440)` | 非连续向量搬运槽 | 1024 | 单次暂存最多 32 个 DMA 块 |

表中地址按最大分配列出。FP32 以及短缓存 BF16 不需要两个追加的 BF16 输入区，后续区域紧排，峰值为 156672 B。长缓存 BF16 峰值为 189440 B。Host 根据状态 dtype 和缓存长度选择预算，再加 2048 B guard，两个准入门槛分别为 158720 B 和 191488 B。BF16 状态在互不相交的紧凑输入区与带填充的 FP32 区之间直接 Cast。每次 Cast 处理 64 列，通过源、目的各自的行距遍历 64 行。

#### A5，每个任务使用一个 AIV

同一 VF 使用 544 B 的 FP32 工作行距。normalized_key 和 decay 按 BF16 读取到寄存器并转换，correction 按 FP32 读取。共享快照区后移一个 32 B 块，作为 FP32 的边界快照或 BF16 路径的单个 FP32 工作状态。BF16 初值和两个写回快照使用每个 ping/pong 槽内的紧凑视图，行距保持 256 B。

| UB 地址区间（B） | 槽位 | 大小（B） | 生命周期 |
| --- | --- | ---: | --- |
| `[0,4128)`、`[4128,8256)` | normalized_key、decay 槽 0 | 各 4128 | MTE2 搬入，VF 读取后复用 |
| `[8256,12352)` | correction 槽 0 | 4096 | VF 读取后复用 |
| `[12352,16480)`、`[16480,20608)` | normalized_key、decay 槽 1 | 各 4128 | 与槽 0 交替 |
| `[20608,24704)` | correction 槽 1 | 4096 | 与槽 0 交替 |
| `[24704,94336)`、`[94336,163968)` | 工作状态槽 0、1 | 各 69632 | 当前与下一 head 交替。BF16 每槽只需 65536 B |
| `[163968,233632)` | 共享快照区，首 32 B 用于错开起点 | 69664 | VF 保存快照或递推状态，最后一次消费后复用 |
| `[233632,237728)` | 卷积窗口 | 4096 | MTE3 完成后复用 |
| `[237728,238752)` | 非连续向量搬运槽 | 1024 | 单次暂存最多 32 个 DMA 块 |

A5 FP32 路径峰值分配 238752 B。BF16 路径的后续区域随两个紧凑槽前移，峰值为 230560 B。Host 加 2048 B guard 后的准入门槛分别为 240800 B 和 232608 B。两类芯片都在状态列连续时用行搬运指令将 GM 和 UB 的行距分别编码，搬运长度只包括逻辑元素。状态列非连续时，A5 优先配置双向 DMA loop mode，超出指令步长范围再逐行搬运。A2/A3 沿用按行的通用 stride 路径。空缓存和无效请求在读写状态前跳过。

卷积暂存使用独立 4096 B UB，并按布局和元素大小决定每次处理的历史位置数。FP16 和 BF16 卷积元素均占 2 B，令 `eConv=2`，通道片宽度为 `Nc<=16`。

| 物理布局 | 时间片上限 `Utile` | UB 行组织 |
| --- | --- | --- |
| `[P,C,W]` | `4096/(16*eConv)=128` | 每通道一行，行距 256 B，单槽覆盖最多 `16*256=4096` B |
| `[P,W,C]` | `4096/(16*eConv)=128` | 每个历史位置一行，行距 `pitch=16*eConv` B，最多 `floor(4096/pitch)` 行 |

设 `c'` 和 `u'` 分别为片内通道和历史下标。卷积槽的字节偏移在 PCW 下为 `256*c'+eConv*u'`，在 PWC 下为 `pitch*u'+eConv*c'`。PWC 通道尾片只访问 `Nc*eConv` B。每次先读齐所选窗口时间片，再写回目标前缀，等待写回完成后才复用槽。请求字段和地址保存在标量寄存器中。


### 2.3 搬运与吞吐估算

下表按 Stage 0 的一个有效 `(d,b)` 工作项统计逻辑流量，含该层全部 H 个 head。初始使用默认 L2 策略，实际 GM 流量由 profiling 确认。

| 张量 | 读 | 写 | 批量与驻留 |
| --- | ---: | ---: | --- |
| source initial_state | `H*eState*V*K` B | 0 | 读取该层全部 head 的完整状态 |
| normalized_key | `eKey*H*K*T` B | 0 | 每个有效 token、每个 head 读取 K 个元素，载入 FP32 UB 后计算 |
| decay | `eDecay*H*K*T` B | 0 | 每个有效 token、每个 head 读取 K 个元素，载入 FP32 UB 后计算 |
| correction | `eCorrection*H*V*T` B | 0 | 每个有效 token、每个 head 读取 V 个元素，载入 FP32 UB 后计算 |
| boundary_state | 0 | `H*eState*V*K` B 或 0 | 有效边界写回该层全部 head |
| final_state | 0 | `H*eState*V*K` B | 写回该层全部 head |

每个元素的字节数为 `eKey=eDecay=2`、`eCorrection=4`。BF16 状态的 `eState=2`，FP32 状态的 `eState=4`。一个融合任务依次处理 H 个 head；每个 head 读取 T 个 token，每个 token 有 K 个 normalized_key、decay 元素和 V 个 correction 元素。

单融合任务更新 `H*T*V*K` 个状态元素，每元素两乘一加。A2/A3 两个 AIV 共同完成同一任务的互斥 V 行片；A5 单 AIV 完成全量行。A2/A3 是否对 normalized_key、decay 产生重复物理读取取决于各 AIV 的缓存复用及 L2 命中，性能以设备 profiling 为准。

下表按 Stage 0 的一个有效 `(d,b)` 统计 `conv_state` 的逻辑搬运量，汇总该层和请求的全部通道片。设 `F=W-S+1`，FP16 和 BF16 的卷积元素宽度均为 `eConv=2` B。

| conv_state 窗口 | GM 读（B） | GM 写（B） | 搬运区间 |
| --- | ---: | ---: | --- |
| 最终窗口 | `C*F*eConv` | `C*F*eConv` | 从源块的 `[T-1,T-1+F)` 写到最终块的 `[0,F)` |
| 边界窗口 | `C*F*eConv` | `C*F*eConv` | 有效边界时从源块的 `[L-1,L-1+F)` 写到边界块的 `[0,F)`，无边界时读写均为 0 |

每个 `(d,b)` 的卷积数据读写合计为 `2*C*F*eConv` B，有有效边界时为 `4*C*F*eConv` B。两种物理布局的逻辑字节数相同。整次调用对所有有效的 `(d,b)` 求和，得到 Stage 0 的卷积数据搬运量。Stage 0 总逻辑搬运量为 KDA 与卷积两部分之和，用该总量除以融合 kernel 的设备耗时估算逻辑搬运吞吐。

用 `msprof` 的 `op_summary` 记录融合 Stage 0 kernel 的 `Task Duration(us)`。调用链总耗时另行记录。

### 2.4 元数据、同步与验证

上游计划按当前模式提供三个必需请求向量及四个可选向量；调用方传入五组逐层张量。Host 将五组共享步长、公共维度、请求向量步长、align_mode 和 null_block_id 写入 tiling。AIV 用 ListTensorDesc::GetDataPtr(d) 从对应组取逻辑首地址，按工作项 (d,b) 和本组共享步长寻址，F 由 W、S 计算。

`blockDim`、TilingKey 和序列化 tiling data 由同一次 host tiling 产生。直调验证采用同一组结果。绝对 GM 偏移用 64 位计算，请求元数据字段为独立 INT32 数组。


Stage 0 在本 AIV 内使用 MTE2→V 等待输入就绪。FP32 状态直接搬入带填充的 UB 行。A2/A3 分段展开 BF16 系数，按行 Cast BF16 状态。A5 在 VF 中将 BF16 系数和初值转换为 FP32。输入槽消费结束后用 V→MTE2 释放。写回之前等待 MTE2 完成，后续搬入等待仍在使用的 MTE3 槽位释放。A2/A3 的两个 AIV 分别处理互斥的状态行和卷积通道。

V→MTE3 发布 boundary_state 或最终状态写回数据，MTE3→S 等待 DMA 完成。A5 的 BF16 状态快照在 boundary_state 槽中舍入后写回。FP32 状态按 FP32 写回，FP16 或 BF16 卷积窗口按原 dtype 搬运。卷积窗口使用独立时间片，由 MTE2 填充后交给 MTE3 写回。MTE3 完成后释放卷积时间片供下一窗口复用。卷积时间片与 KDA 输入槽地址独立，可在 KDA Vector 运算期间预取；复用前须完成当前卷积写回。

同一 stream 先完成寻址表上传，再执行一个融合 Stage 0 kernel。每个卷积时间片须在源窗口就绪后启动写回，并在写回完成后复用 UB。调用方在 Stage 0 kernel 之后记录整次提交的完成 event。KDA 和卷积整理共用请求校验结果，跳过空请求或非法记录，地址计算前核对 T、L 及源和目标块范围。

验收采用同一份 Verify 缓存、请求数组及两类初始状态。对同输入的 NPU 最终及边界快照分别与 CPU golden 比较，要求 MARE≤5、MERE≤1.5、RMSE≤1.5 同时成立。卷积历史、未写块和窗口外区域逐位比对。用例覆盖两种状态 dtype 与两种卷积 dtype 的四种组合，以及两种卷积布局、通道与历史尾片、同请求源目标别名、L=T、空计划及 T=8/9/16。A2/A3 验证同一任务的两个 AIV 行片互斥且完整覆盖所有 head，A5 验证单 AIV 完整覆盖。两种分工均覆盖工作项数少于、等于和超过可用 group 数。设备时间线确认卷积 MTE2/MTE3 与 KDA Vector 时间重叠，并分别验证卷积时间片复用等待和源目标别名顺序。

新接口定向用例需包括 R≠P 且 state_indices[b]≠b、跨层步长一致且 storage offset 不同、请求向量非连续、普通模式省略可选项、对齐混批、L=T 同址写以及无效哨兵。对缺少对齐向量、R<B、normalized_key 或 decay 缺失、形状不符、任一列表的跨层单轴 stride 不同及 F≤0 验证 Host 报错。旧接口结果不能替代这些用例的验收。
