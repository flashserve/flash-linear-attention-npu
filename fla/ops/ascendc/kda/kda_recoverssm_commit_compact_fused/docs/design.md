# KDA RecoverSSM A2 A3 A5 详细设计

方案设计规则版本：V2

## 1. 目标与结构

Group Commit 按同一份请求元数据原位提交两类状态。单个 Stage 在同一任务内重放 token、写回 KDA initial_state 并整理卷积历史；计算和搬运共用一个 kernel、任务元数据和联合规划的 UB。

调用链为 Verify 与上游请求元数据生产 → Python Stable-ABI 或 aclnn → host descriptor 校验及 tiling → 融合提交 Stage → 状态消费者。Verify 写出 correction、normalized k、log-decay g 后即可提交。每层 initial_state 与缓存保持独立基址，Kernel 以逐层 base address 和 block stride 访问。Group Commit 在同一 stream 上执行融合提交 Stage。A2/A3 与 A5 共用接口语义和状态递推公式，kernel、tiling 和同步按各自 AIV 分工设计。状态输出沿用原位 ref 语义。

### 1.1 完整接口语义

本节描述 A2、A3 和 A5 共用的接口 `kda_recoverssm_commit_compact_fused`。上游 Verify 生成 FP32 或 BF16 校正向量、归一化 key 和逐列 log-decay，提交计划阶段将接受长度和块映射整理为五个请求数组。Commit 消费这些数据并原位更新各层 initial_state。同一次 Group Commit 随后在同一 stream 上整理卷积状态。

```python
kda_recoverssm_commit_compact_fused(
    initial_state, conv_state, correction, k, g,
    state_indices, commit_lens, final_state_indices,
    boundary_state_indices=None, boundary_recovery_lens=None, *, conv_state_layout,
)  # returns (initial_state, conv_state)
```

#### 参数、形状与存储布局

两个边界参数同时省略或同时为 `None` 时，Python 适配层在算子执行设备上生成 INT32 常量 `-1` 和 `0`，分别广播为长度为 B 的只读边界索引和边界恢复长度。ACLNN 仍校验原始请求描述符。此时只写最终状态和最终卷积历史。Python 只收到一个边界张量时，将缺参信息传给 ACLNN，由 ACLNN 通过 errmsg 指出缺少的参数并返回 161002。ACLNN 直调需要五个请求张量：仅一个边界指针为空时返回 ACLNN_ERR_PARAM_INVALID，两个均为空时返回 ACLNN_ERR_PARAM_NULLPTR。

`D` 是层数，`P` 是每层状态块容量，`H=HV` 是每层状态和 correction 的 head 数，`HK` 是打包 K/G 的 head 数，`S` 是每块缓存的 token 容量，`B` 是请求数。状态矩阵采用 V-first，`V` 是行数，`K` 是列数。每组相邻的 `HV/HK` 个 value head 共用一个 key head 及其逐列 gate。要求 `HK>=1` 且 `HV % HK == 0`。当前支持范围为 `D,P,H >= 1`、`B >= 1`、`S >= 0` 和固定 `K=V=128`。不设固定 token 重放长度上限，两个 token 输入槽循环处理所有 token，实际 T 受输入缓存容量、INT32 元数据和地址可表示范围约束。

| 参数 | 形状及 dtype | 含义 |
| --- | --- | --- |
| `initial_state` | 长度为 D 的张量列表，每项 `[P,HV,V,K]`，FP32 或 BF16 | 按层提供可写状态池，每个块、每个 head 对应一张 `[V,K]` 矩阵 |
| `conv_state` | 长度为 D 的张量列表，每项逻辑形状 `[P,C,W]`，FP32 或 BF16 | 各层可写卷积状态池，C 为通道数，W 为历史缓存长度 |
| `correction` | 长度为 D 的张量列表，每项 `[P,HV,S,V]`，FP32 或 BF16 | Verify 已应用 beta 的校正向量 |
| `k` | `[D,P,HK,S,K]` 视图，FP32 或 BF16 | 每个 token 的归一化 key |
| `g` | `[D,P,HK,S,K]` 视图，FP32 或 BF16 | 每个 token 的逐列 log-decay |
| `state_indices` | `[B]`，INT32 | 每个请求的源状态块 |
| `commit_lens` | `[B]`，INT32 | 每个请求的有效重放长度 T |
| `final_state_indices` | `[B]`，INT32 | 第 T 步状态的目标块 |
| `boundary_state_indices` | `[B]`，INT32 | 边界快照目标块，无边界时使用无效块哨兵 |
| `boundary_recovery_lens` | `[B]`，INT32 | 从源块重放到边界所需的长度 L，无边界时为 0 |

所有输入张量位于同一设备，支持 ND、NCHW、NCDHW 和 NCL 基础格式。initial_state 和 conv_state 要求 requires_grad=False，可写视图内部的不同元素必须对应不同存储位置。两类状态池互相独立，可写区域还须与缓存及请求元数据分离。按层提供的列表使用相同层顺序，同类张量跨层 shape 和 dtype 一致，各轴 stride 可逐层不同。调用层提取各层首地址和块 stride，准备设备端寻址表。k 和 g 的 dtype 相同，均为 FP32 或均为 BF16。S>0 时两者共享按 token 排列的 `[k | g]` 存储，g 的首元素在 k 的首元素后 K 个元素处。S=0 时没有缓存元素需要寻址。D 来自列表长度，P/HV/V/K 来自 initial_state 的层张量形状，S 来自缓存形状，B 来自请求数组长度。

卷积状态统一按逻辑 `[P,C,W]` 寻址。`conv_state_layout` 取 `PCW` 时物理轴序为 `[P,C,W]`，取 `PWC` 时为 `[P,W,C]`。所有层共享 P、C、W 和物理轴序。C 和 W 的范围均为 [1, 2147483647]。保留窗口长度 F=W-S+1 必须大于零，S>W 时 ACLNN 返回 161002。Python 适配层按物理轴序读取各层卷积视图的实际 stride。

#### 重放与写回

对每条有效请求，在每层每个 value head `hv` 上从源块取出 FP32 初态 `X[0]`，读取该源块从 token 0 开始的前 T 项缓存。Verify 已在 k 和 g 中完成归一化和门控，Commit 接口只需要缓存值。

```text
hk = hv // (HV // HK)
decay[t,j] = exp(g[hk,t,j])
X[t+1,v,j] = X[t,v,j] * decay[t,j] + correction[hv,t,v] * k[hk,t,j]
```

最终目标块接收 `X[T]`，有效边界目标块接收 `X[L]`。CPU 标杆按目标平台选择修正项的舍入方式。A2/A3 使用分别舍入的 FP32 乘法和加法。A5 的所有状态类型先将旧状态乘衰减舍入为 FP32，再将修正项乘积与衰减后的状态相加。标杆用 FP64 保存这项乘积及求和中间值，再转回 FP32。两处输出按 initial_state dtype 写回，BF16 使用最近偶数舍入。保存边界后，仍用 FP32 递推状态继续计算。L=T 时两个目标写入同一时刻的状态。未写块逐位保留。

上游将接受数量限制在非负值、请求实际 query 长度和 speculative window 内。合法块号属于 `[0,P)`，有效长度满足 `0 <= T <= S`，S 不设固定上限。存在边界时须满足 `1 <= L <= T`，且边界与最终目标不同。同一请求的源块可与其中一个目标重合。多个请求可共享只读源块，各自写入范围必须互斥，并避开其他请求的源块。调用方负责保证这些跨请求约束及输入值域。

`T=0` 的请求跳过 KDA 写回及卷积历史整理，因此不计算 `T-1` 窗口偏移。其余有效请求从同一请求的源卷积块复制历史窗口。对每一层、通道 `c∈[0,C)` 和历史位置 `u∈[0,F)`，按逻辑轴序 `[P,C,W]` 写回。

```text
conv_state[dst, c, u]      = conv_state[src, c, T-1+u]
conv_state[boundary, c, u] = conv_state[src, c, L-1+u]  # 仅在边界有效时执行
```

`src`、`dst`、`boundary` 分别是源块、最终目标块和边界目标块，`T` 和 `L` 分别是提交长度和边界长度。两条公式右侧均取本请求写回前的源值。每批逐个搬运有效窗口。若一个目标与源块重合，该窗口在本批最后搬运。

## 2. Stage 0 完整详设

### 2.1 计算图、Stage 与分核

```mermaid
flowchart LR
    Verify[Verify] --> Cache[correction normalized k 和 log-decay g]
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

`D` 为层数，`B` 为请求数，`H` 为每层 head 数，`P` 为状态块容量，`S` 为每块缓存 token 容量，`T=commit_len` 为重放长度，`L=boundary_recovery_len` 为边界前缀长度。固定 `K=V=128`，value head `h` 访问 `hk = h // (HV // HK)` 的 K/G。一个逻辑工作项对应 `(d,b)`，KDA 状态递推和卷积历史整理在该任务内并行推进。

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

KDA 对每个 token 的递推为 `decay=exp(g[t,k])`，然后令 `X[t+1,v,k]=X[t,v,k]*decay+correction[t,v]*k[t,k]`。`t` 按序从 0 递增到 `T-1`。处理完第 `L` 个 token 时保存边界状态，处理完第 `T` 个 token 时保存最终状态。并行的卷积路径将源块中最终窗口 `[T-1,T-1+F)` 复制到最终目标的 `[0,F)`；有边界快照时，还将 `[L-1,L-1+F)` 复制到边界目标的 `[0,F)`。

work 和地址用 64 位计算，除法向下取整。请求数组始终存在且 B 至少为 1；设备按各请求的 commit_len 跳过空请求的读写，全零批仍可启动 kernel。A2/A3 的 `blockDim=2*groups`，两个相邻 block 属于同一逻辑工作项；每个 AIV 处理 `floor(Nwork/groups)+(groupId<Nwork%groups)` 项，波数为 `ceil(Nwork/groups)`。A5 的 `blockDim=min(availableAiv,Nwork)`，按单 AIV grid-stride 分派。参考用例 D=2、B=2 时有 4 个融合工作项。S=0 时所有合法请求均为 T=0 的空请求。T=0 时跳过 KDA 与卷积写入，避免访问负的 T-1 窗口。Stage 依据 SoC 和 initial_state dtype 选择行分工及转换路径，并按卷积布局选择搬运路径。

| Stage | 类型及执行单元 | 功能 | 主要空间 |
| --- | --- | --- | --- |
| 0 | Vector；A2/A3 每工作项 2 个 AIV，A5 每工作项 1 个 AIV | 双缓冲重放 KDA initial_state，写 boundary_state 和 final_state，并整理卷积窗口 | A2/A3 每 AIV 静态分配 148480 B；A5 每 AIV 静态分配 230400 B，目标 UB 上限 248 KiB |


### 2.2 Stage 0 数据流与资源

#### Stage 0 KDA 重放与卷积整理
每个 AIV 有两个 live initial_state 槽，A2/A3 每槽容纳本核负责的 64×128 FP32 行片，A5 每槽容纳完整 128×128 状态。跨请求的源与写目标互斥由接口契约保证。A5 在当前工作项最后一个 head 的首批 token 就绪后，将下一有效工作项 head 0 的初态预取到另一个 live 槽。查找时先读取接受长度，空请求直接跳过。AIV 同时保留下一项的编号、五个请求字段和状态层基址。进入下一项后，首个 head 直接使用预取槽，等待 MTE2 完成，再按状态 dtype 解码。

k、g 和 correction 使用双缓冲 token 输入槽。A2/A3 每槽容纳 16 个 token；A5 每槽容纳 8 个 token。每个 token 计算 `decay=exp(g)`，逐行广播 `correction[t,v]`，更新负责的 V 行及完整 128 列。按输入槽容量分批加载并递推，循环复用输入槽，不限制总 token 数。A2/A3 对单个 token 使用 Brcb 将 64 个 correction 行系数各自广播到一个 32 B 块。两组 64 列的向量指令沿 64 行重复，先用 Mul 就地计算衰减后的状态，再用 MulAddDst 将校正系数与 key 的乘积累加到 live 状态。到达第 L 步时写回边界快照；通用重放路径直接从 live 写出 FP32 状态，或将 BF16 快照转换到 boundary_state 槽后写回。第 T 步完成后写最终状态。L=T 时两个目标接收同一状态。

A2 和 A5 的所有 dtype 组合均使用平台原生 Exp 计算每个 token 的 128 个 gate 衰减因子，供该 head 的全部 V 行复用。A5 先以 FP32 计算 state × decay，所有状态类型均通过 MulAddDst 在 FP32 中融合累加 correction × k。conv 的 dtype 只影响卷积历史池。BF16 输入扩展仍使用 scratch 的低地址区。

任一 dtype 组合的请求的接受长度能放进一个输入槽时（A2/A3 为 1–16，A5 为 1–8），以 head 为单位交替使用两组 live、k、g 和 correction 槽。Vector 递推当前 head 时，MTE2 可以向另一组槽预取下一个 head。k/g 的 token 步长为 256 且 correction 的 token 步长为 128 时，三组输入各用一条 DMA。A2/A3 每个 token 只搬本核的 64 行 correction，A5 搬连续的全部 128 行。其它步长按实际视图逐 token 搬运。当前 head 最终状态的写回可以延续到下一 head，MTE3→MTE2 保护 live 槽复用。FP32 状态的各 head 共用一个 boundary_state 槽，L<T 时先等待上一份快照写完，再复制当前状态并异步写回；L=T 时直接从 live 槽写两个目标。工作项末尾统一等待写回。A5 以最后一个 head 实际使用的槽决定下一项的起始槽，支持奇数、偶数 head 以及短、长请求交替。

状态、correction 和 K/G 分别按自身元素宽度搬入对应槽。BF16 输入在 MTE2 完成后展开为 FP32。对 BF16 状态，边界和最终快照均在已有 boundary_state 槽整块舍入，再按目标步长写回。A2/A3 每核转换 64×128 个元素，A5 转换 128×128 个元素。MTE3→V 保护该槽复用，跨槽长请求也采用相同的写回方式。

A5 每个 token 调用一次向量函数，将 128 列拆成两个 64 元素 FP32 寄存器向量。key 和 exp(g) 在行循环外准备一次，跨 128 行复用。每行直接从 UB 广播一个 correction 系数，在寄存器中先计算状态与衰减因子的乘积，再用 MulAddDst 累加 correction 与 key 的乘积，写回 live 状态。边界快照和最终写回沿用上述时序。

A2/A3 每个工作项由两个 AIV 按通道分片，A5 由一个 AIV 处理全部通道。PCW 的时间 stride 为 1、当前请求无边界快照，且本 AIV 的全部最终窗口按每通道 32 B 对齐后能放入 4096 B 卷积 UB 时，采用整窗口预取。首个 head 的第一批 KDA 输入就绪后发出卷积 MTE2，随后重放该 head；重放结束时通过 MTE2→MTE3 交接窗口，写回最终块，并以 MTE3→MTE2 保护卷积 UB 复用。紧密 PWC（通道步长为 1、时间步长为 C）在重放后检查窗口大小。若全部输出窗口能同时放入卷积 UB，组内 AIV 0 负责完整窗口搬运；有边界时最终窗口与边界窗口各用 2048 B，在任何 GM 写回前读齐两者。无边界时最终窗口可用全部 4096 B。其余请求在 KDA 重放后按下文的窗口分片方案整理卷积。KDA 输入的下一 token 批（如有）仍通过双缓冲预取。

对每个合法请求，使用同一组 `src,dst,boundary,T,L`。每块的元素偏移为 `block*blockStride[d]+c*channelStride[d]+u*tokenStride[d]`，字节地址由当前层逻辑首地址加该偏移乘元素字节数得到。源窗口上界为 `T-1+F<=W`，边界窗口同理。仅访问有效通道和历史位置，目标块的历史窗口以外保留原字节。

同一 AIV 按时间从小到大遍历该通道片的 `[0,F)`，时间片大小由布局和元素字节数决定。每批默认先搬运最终窗口，再搬运有效边界窗口。若最终目标与源块重合且边界有效，则先搬运边界窗口，再搬运最终窗口。每个窗口片段完成 MTE2 后交给 MTE3 写回。复用卷积时间片 UB 前须等待对应 MTE3 完成。源窗口偏移 `T-1` 和有效的 `L-1` 均非负，当前批写回的最大时间下标小于下一批的任何源时间下标，因此允许一个目标与源块重合。下一批读取前完成当前目标片写回。时间连续的布局按通道逐段搬运，通道连续的布局按时间逐行搬运。连续轴满足 DMA 条件时使用 DMA，未对齐区间、尾片或连续轴 stride 非 1 时按有效元素复制。GM 写回按实际长度执行，避免覆盖相邻通道或历史位置。

#### GM 地址与容量

Python 适配层按列表顺序提取每层张量的逻辑首地址和元素步长，通过 Stable 将七张 INT64 设备表作为输入传给 ACLNN。令 `D` 为层数，各表的形状由跨层步长决定。

| 设备输入表 | 形状 | 每层内容 |
| --- | --- | --- |
| `stateBases` | `[D]` 或 `[D,5]` | 各层 P/HV/V/K 步长相同时只传首地址，共用第 0 层参考张量的步长。任一轴步长跨层不同时，每行传首地址和四个步长。 |
| `correctionBases` | `[D]` | correction 首地址。 |
| `correctionBlockStrides` | `[D]` 或 `[D,4]` | 各层 H/S/V 步长相同时只传各层的 P 步长，其余三轴沿用第 0 层参考张量。否则每行传 P/HV/S/V 四个步长。 |
| `convBases`、`convBlockStrides`、`convChannelStrides`、`convTokenStrides` | 各 `[D]` | 四张表依次给出卷积状态首地址，以及块、通道、时间步长。 |

所有表均为 `[D]` 时，有效数据为 `7 × D × 8` 字节。典型用例 `D=128` 时为 7168 B（7 KiB）。若 state 和 correction 均使用二维表，每层保存 14 个 INT64，`D=128` 时为 14 KiB。以上只统计表内有效数据。kernel tiling 单独设置 `workspace[0] = 0`，申请量为 **0 B**。调用 ACLNN 的一方按 `GetWorkspaceSize` 返回的大小准备执行所需工作区。[ACLNN 参数](api.md) · [Host tiling](../op_host/kda_recoverssm_commit_compact_fused_tiling.cpp)

以 `eX` 表示浮点张量 X 的元素字节数，BF16 为 2，FP32 为 4。k 和 g 各自传入逻辑首地址，host 分别读取两个视图的五轴元素步长并写入 tiling。

| 对象 | 地址计算 | 有效区域及容量 |
| --- | --- | --- |
| initial_state | `baseInitialState[d] + state_index[b]*initialStateBlockStride[d] + h*initialStateHeadStride[d] + v*initialStateVStride[d] + k*initialStateKStride[d]` | 每层独立 `[P,HV,V,K]`；A2/A3 每 AIV 读取 64×K 行元素，A5 读取 V×K |
| correction | `baseCorrection[d] + state_index[b]*correctionBlockStride[d] + h*correctionHeadStride[d] + t*correctionPosStride[d] + v*correctionDimStride[d]` | 每层独立；A2/A3 每 AIV 读取 T×64 个元素，A5 读取 T×128；FP32/BF16 输入均转换到 FP32 UB |
| k / g | 对 x=k 或 g，`offset = d*sD + p*sP + hk*sH + t*sT + col*sK` | 五个元素步长分别来自该视图。 |
| conv_state | `elementOffset = p*convBlockStride[d] + c*convChannelStride[d] + u*convTokenStride[d]` | 每层逻辑形状为 `[P,C,W]`，每个有效目标块写回 `C*F*eConv` B。 |

上表中的张量 stride 和 k/g 的 `offset` 都以元素为单位。要得到字节地址，需将元素偏移乘以对应元素字节数 `eX`，再加张量逻辑首地址。initial_state、correction 和 conv_state 的 `base...` 各自是第 `d` 层张量的逻辑首地址；首地址已包含 view 的 storage offset，不要再次累加。

- **请求元数据**：每个数组独立存放 B 个 INT32，读请求 b 的字节地址为 `arrayBase + 4*b*arrayStride`。先读 `commit_lens[b]`。长度为零时立即跳过该请求；有效长度才继续读取源块、目标块和边界长度。它们都是元数据数组索引，不是缓存 token 下标。
- **initial_state**：`state_index[b]` 是源状态块号，`h` 是 head，`v` 是状态行，`k` 是连续 K 列的下标。乘 stride 的四项分别跨状态块、head、V 行和 K 列。若 initial_state 连续为 `[P,HV,V,K]`，stride 依次为 `[H*V*K,V*K,K,1]`。该元素的字节地址为 `baseInitialState[d] + elementOffset*eState`。
- **correction**：`t` 是从源缓存块开始的本地 token 序号，范围为 `[0,T)`。若 correction 连续为 `[P,HV,S,V]`，其物理 dtype 可为 FP32 或 BF16，计算时转换为 FP32，stride 为 `[H*S*V,S*V,V,1]`。连续布局中，一个 token 的 V 个 correction 值相邻。每个工作项对每个 token 读取完整 V 个值。
- **k/g**：每个视图独立寻址。紧密拼接缓存的步长为 `[P*HK*S*2K,HK*S*2K,S*2K,2K,1]`。

**conv_state 寻址**

设 `p`、`c`、`u` 分别为层内块号、通道下标和时间下标。元素的 GM 字节地址为 `baseConv[d] + elementOffset*eConv`。`baseConv[d]` 是第 `d` 层卷积张量的逻辑首地址，已包含 storage offset。`eConv` 是卷积状态的元素字节数。Python 适配层从每层卷积视图提取实际 stride，紧密连续时取值如下。

| 物理布局 | block stride | channel stride | token stride | 连续布局的元素偏移 |
| --- | --- | --- | --- | --- |
| `[P,C,W]` | `C*W` | `W` | `1` | `(p*C+c)*W+u` |
| `[P,W,C]` | `W*C` | `1` | `C` | `(p*W+u)*C+c` |

Python 适配层对 PCW 按轴 `(0,1,2)` 提取块、通道、时间 stride，对 PWC 按轴 `(0,2,1)` 提取。在紧密连续的 PWC 布局中，Stage 0 的卷积整理每个位置搬运当前通道片的 `Nc` 个连续元素，相邻位置的行首相隔 `C` 个元素。

对同一层和通道，设 `i` 是写回历史前缀的位置，范围为 `[0,F)`，其中 `F=W-S+1`。将下表的块号和下标代入同一个地址公式。

| 操作 | 块号 `p` | 下标 `u` |
| --- | --- | --- |
| 读最终窗口 | `src` | `T-1+i` |
| 写最终窗口 | `dst` | `i` |
| 读有效边界窗口 | `src` | `L-1+i` |
| 写有效边界窗口 | `boundary` | `i` |

#### Stage 0 统一 UB 分配

本节将同一 Stage 的常驻槽和可重叠搬运槽一起核算。所有分配起点按 32 B 对齐，请求元数据放在标量寄存器。Vector 输入槽统一存 FP32，FP32 输入直接搬入；BF16 输入在槽内从高地址向低地址展开，末段借用 scratch 避免覆盖源值。k 与 g 共享缓存且 dtype 相同。卷积时间片使用独立 4096 B UB，在 KDA Vector 运算期间可由 MTE2 预取，避免覆盖 k 输入槽。

#### A2/A3，每个 AIV 处理 64 行

boundary_state 的逻辑总容量为 65536 B，分成两个本地 32768 B 行片。每个 AIV 固定使用一个 4096 B 卷积时间片，和 token 输入槽分离。

| UB 地址区间（B） | 槽位 | 大小（B） | 生命周期 |
| --- | --- | ---: | --- |
| `[0,8192)` | k 输入槽 0，FP32[16,128] | 8192 | 搬入 16 个 token 的 k，Vector 消费后释放 |
| `[8192,16384)` | g 输入槽 0，FP32[16,128] | 8192 | 与 k 槽 0 配对 |
| `[16384,20480)` | correction 输入槽 0，FP32[16,64] | 4096 | 本 AIV 负责 64 行，消费后释放 |
| `[20480,28672)` | k 输入槽 1，FP32[16,128] | 8192 | 槽 0 计算时预取下一批 |
| `[28672,36864)` | g 输入槽 1，FP32[16,128] | 8192 | 与 k 槽 1 配对 |
| `[36864,40960)` | correction 输入槽 1，FP32[16,64] | 4096 | 槽 0 计算时预取下一批 |
| `[40960,73728)` | live initial_state 槽 0，FP32[64,128] | 32768 | 短重放处理偶数 head，从 head 0 开始。长重放在 stateSlot 为 0 时用此槽逐个处理当前任务的 head。 |
| `[73728,106496)` | live initial_state 槽 1，FP32[64,128] | 32768 | 短重放处理奇数 head，可在前一 head 计算时预取。长重放在 stateSlot 为 1 时用此槽逐个处理当前任务的 head。 |
| `[106496,139264)` | boundary_state，FP32[64,128] | 32768 | 第 L 步快照，写回完成后释放 |
| `[139264,143360)` | Vector scratch，FP32[8,128] | 4096 | KDA 递推期间复用 |
| `[143360,147456)` | 卷积时间片 | 4096 | 独立槽，可与 KDA Vector 运算并行搬运 |
| `[147456,148480)` | 非连续向量搬运槽 | 1024 | 单次暂存最多 32 个 DMA 块，按元素位模式收集或分散 |

每个 A2/A3 AIV 静态分配 148480 B。Host 加上 2048 B 保护空间，准入门槛为 150528 B。BF16 initial_state、correction、k 和 g 均在对应 FP32 UB 槽原位展开，不分配转换暂存。输入槽双缓冲最多暂存 32 个 token，T 更长时循环复用。
#### A5，每个任务使用一个 AIV

boundary_state 在本地 UB 占 65536 B。A5 使用两个各容纳 8 个 token 的输入槽。卷积时间片使用独立的 4096 B UB，保持与 KDA 输入和 Vector 运算并行。

| UB 地址区间（B） | 槽位 | 大小（B） | 生命周期 |
| --- | --- | ---: | --- |
| `[0,4096)` | k 输入槽 0，FP32[8,128] | 4096 | 搬入一批 8 个 token 的 k |
| `[4096,8192)` | g 输入槽 0，FP32[8,128] | 4096 | 与 k 槽 0 配对 |
| `[8192,12288)` | correction 输入槽 0，FP32[8,128] | 4096 | 搬入同批 token 的 correction |
| `[12288,16384)` | k 输入槽 1，FP32[8,128] | 4096 | 槽 0 计算时预取下一批 |
| `[16384,20480)` | g 输入槽 1，FP32[8,128] | 4096 | 与 k 槽 1 配对 |
| `[20480,24576)` | correction 输入槽 1，FP32[8,128] | 4096 | 槽 0 计算时预取下一批 |
| `[24576,90112)` | live initial_state 槽 0，FP32[128,128] | 65536 | 当前任务的初始状态和递推状态 |
| `[90112,155648)` | live initial_state 槽 1，FP32[128,128] | 65536 | 下一任务初态，随后交换槽角色 |
| `[155648,221184)` | boundary_state，FP32[128,128] | 65536 | 第 L 步快照，写回完成后释放 |
| `[221184,225280)` | Vector scratch，FP32[8,128] | 4096 | KDA 递推期间复用 |
| `[225280,229376)` | 卷积时间片 | 4096 | 独立槽，可与 KDA Vector 运算并行搬运 |
| `[229376,230400)` | 非连续向量搬运槽 | 1024 | 单次暂存最多 32 个 DMA 块，按元素位模式收集或分散 |

A5 静态分配 230400 B。Host 加上 2048 B 保护空间，准入门槛为 232448 B。静态分配低于 248 KiB（253952 B）的 UB 上限，余 23552 B 给编译器及平台临时空间。BF16 initial_state、correction、k 和 g 均在其 FP32 UB 槽内原位转换，不分配专用转换槽。数据先载入槽的低地址，再从高地址向低地址分段扩展成 FP32，每次 Cast 的源和目标区间互不重叠。低地址剩余的至多 64 个 BF16 元素先复制到已有 scratch，再转换到槽首。两个 8-token 输入槽总共可暂存 16 个 token，T 更长时循环复用，不限制重放长度。A2/A3 至少需要两个可用 AIV，Host 在不足两个时返回平台资源错误。Host 仍须按目标平台编译资源报告核对 UB 预算并保留 2 KiB guard。
卷积暂存使用独立 4096 B UB，并按布局和元素大小决定每次处理的历史位置数。令 `eConv` 为元素字节数，BF16 为 2，FP32 为 4，通道片宽度为 `Nc<=16`。

| 物理布局 | 时间片上限 `Utile` | UB 行组织 |
| --- | --- | --- |
| `[P,C,W]` | `4096/(16*eConv)`，BF16 为 128，FP32 为 64 | 每通道一行，行距 256 B，单槽覆盖最多 `16*256=4096` B |
| `[P,W,C]` | `4096/(16*eConv)`，BF16 为 128，FP32 为 64 | 每个历史位置一行，行距 `pitch=16*eConv` B，最多 `floor(4096/pitch)` 行 |

设 `c'` 和 `u'` 分别为片内通道和历史下标。卷积槽的字节偏移在 PCW 下为 `256*c'+eConv*u'`，在 PWC 下为 `pitch*u'+eConv*c'`。PWC 通道尾片只访问 `Nc*eConv` B。每次先读齐所选窗口时间片，再写回目标前缀，等待写回完成后才复用槽。请求字段和地址保存在标量寄存器中。


### 2.3 搬运与吞吐估算

下表按 Stage 0 的一个有效 `(d,b)` 工作项统计逻辑流量，含该层全部 H 个 head。初始使用默认 L2 策略，实际 GM 流量由 profiling 确认。

| 张量 | 读 | 写 | 批量与驻留 |
| --- | ---: | ---: | --- |
| source initial_state | `H*eState*V*K` B | 0 | 读取该层全部 head 的完整状态 |
| k | `eKG*H*K*T` B | 0 | 每个有效 token、每个 head 读取 K 个元素，载入 FP32 UB 后计算 |
| g | `eKG*H*K*T` B | 0 | 每个有效 token、每个 head 读取 K 个元素，载入 FP32 UB 后计算 |
| correction | `eCorrection*H*V*T` B | 0 | 每个有效 token、每个 head 读取 V 个元素，载入 FP32 UB 后计算 |
| boundary_state | 0 | `H*eState*V*K` B 或 0 | 有效边界写回该层全部 head |
| final_state | 0 | `H*eState*V*K` B | 写回该层全部 head |

其中 `eKG` 是 k/g 的共同元素字节数，FP32 为 4、BF16 为 2；`eCorrection` 是 correction 元素字节数，FP32 为 4、BF16 为 2。一个融合任务依次处理 H 个 head；每个 head 读取 T 个 token，每个 token 有 K 个 k/g 元素和 V 个 correction 元素。

单融合任务更新 `H*T*V*K` 个状态元素，每元素两乘一加，另有 `H*T*K` 次指数计算。A2/A3 两个 AIV 共同完成同一任务的互斥 V 行片；A5 单 AIV 完成全量行。A2/A3 是否对 k/g 产生重复物理读取取决于各 AIV 的缓存复用及 L2 命中，性能以设备 profiling 为准。

下表按 Stage 0 的一个有效 `(d,b)` 统计 `conv_state` 的逻辑搬运量，汇总该层和请求的全部通道片。设 `F=W-S+1`，`eConv` 为每个卷积状态元素的字节数（BF16 为 2，FP32 为 4）。

| conv_state 窗口 | GM 读（B） | GM 写（B） | 搬运区间 |
| --- | ---: | ---: | --- |
| 最终窗口 | `C*F*eConv` | `C*F*eConv` | 从源块的 `[T-1,T-1+F)` 写到最终块的 `[0,F)` |
| 边界窗口 | `C*F*eConv` | `C*F*eConv` | 有效边界时从源块的 `[L-1,L-1+F)` 写到边界块的 `[0,F)`，无边界时读写均为 0 |

每个 `(d,b)` 的卷积数据读写合计为 `2*C*F*eConv` B，有有效边界时为 `4*C*F*eConv` B。两种物理布局的逻辑字节数相同。整次调用对所有有效的 `(d,b)` 求和，得到 Stage 0 的卷积数据搬运量。Stage 0 总逻辑搬运量为 KDA 与卷积两部分之和，用该总量除以融合 kernel 的设备耗时估算逻辑搬运吞吐。

用 `msprof` 的 `op_summary` 记录融合 Stage 0 kernel 的 `Task Duration(us)`。调用链总耗时另行记录。

### 2.4 元数据、同步与验证

| 数据 | 生产方 | 消费方及用途 |
| --- | --- | --- |
| D/P/H/S/B/K/V、块步幅、Stage blockDim | host tiling | `Init` 建立地址和任务范围，`Process` 按 grid-stride 迭代 |
| KDA initial_state dtype、卷积布局和历史长度 | 参数校验与 Stage tiling | 选择 AIV 分工、initial_state 转换路径和卷积搬运路径，K=V=128 固定 |
| k 和 g 的逻辑首地址与五轴步长 | 两个输入视图 | Host 分别下发两套步长，kernel 依坐标计算偏移。 |
| initial_state 和 correction 的首地址及 P/HV/V/K 或 P/HV/S/V 步长 | 适配层从张量列表生成设备表，host 从第 0 层参考张量提取共用步长 | AIV 按层编号取首地址，再按表格式取逐层或共用步长 |
| 卷积首地址、块/通道/时间 stride、C/W/F | Python 适配层生成逐层地址和步长表，host tiling 下发 C/W/F | 融合 Stage 按层读取寻址表并按通道分片 |
| state_indices、commit_lens、final_state_indices、boundary_state_indices、boundary_recovery_lens | 上游元数据生产方 | AIV 按 request index 读取，确定源状态、无固定上限的重放长度和两个写回位置 |

`blockDim`、TilingKey 和序列化 tiling data 由同一次 host tiling 产生。直调验证采用同一组结果。绝对 GM 偏移用 64 位计算，请求元数据字段为独立 INT32 数组。


Stage 0 在本 AIV 内使用 MTE2→V 等待输入就绪。FP32 initial_state、correction、k 和 g 直接搬入各自 FP32 UB 槽；BF16 值搬入对应槽的低地址，再由 Vector 从高地址向低地址原位扩展，避免覆盖尚未读取的值。输入槽消费结束后用 V→MTE2 释放以供下一批复用。A2/A3 两个 AIV 处理互斥的 initial_state 行和卷积通道区间，因此任务数据不需要跨 AIV 交换。

V→MTE3 发布 boundary_state 或最终状态写回数据，MTE3→S 等待 DMA 完成。BF16 状态输出在 boundary_state 槽内整块转换，MTE3 完成后才复用。卷积窗口使用独立时间片，由 MTE2 填充后交给 MTE3 写回。MTE3 完成后释放卷积时间片供下一窗口复用。卷积时间片与 KDA 输入槽地址独立，可在 KDA Vector 运算期间预取；复用前须完成当前卷积写回。

同一 stream 先完成寻址表上传，再执行一个融合 Stage 0 kernel。每个卷积时间片须在源窗口就绪后启动写回，并在写回完成后复用 UB。调用方在 Stage 0 kernel 之后记录整次提交的完成 event。KDA 和卷积整理共用请求校验结果，跳过空请求或非法记录，地址计算前核对 T、L 及源和目标块范围。

验收采用同一份 Verify 缓存、请求数组及两类初始状态。用 CUDA commit 和 compact 的实测输出验证 KDA 最终和边界快照，按写回 dtype 和标杆绝对值应用[分段容差](api.md#7-标杆与精度)，等于分界值时使用相对误差。卷积历史、未写块和窗口外区域逐位比对。用例覆盖两种卷积布局、通道与历史尾片、同请求源目标别名、L=T、空计划及 T=8/9/16。A2/A3 验证同一任务的两个 AIV 行片互斥且完整覆盖所有 head，A5 验证单 AIV 完整覆盖。两种分工均覆盖工作项数少于、等于和超过可用 group 数。设备时间线确认卷积 MTE2/MTE3 与 KDA Vector 时间重叠，并分别验证卷积时间片复用等待和源目标别名顺序。
