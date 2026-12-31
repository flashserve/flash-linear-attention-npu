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

普通模式与对齐模式共用 `state_commit_lens`（T = `state_commit_lens[b]`），普通模式忽略三个边界可选向量。对齐模式要求三个边界可选向量全部提供：普通状态行令 `boundary_commit_lens[b] = 0`，边界分支行令 `boundary_commit_lens[b] = T` 并读取 `L = boundary_recovery_lens[b]`。重放到 L 时保存 X[L]，继续到 T 时保存 X[T]，转换为状态 dtype 写回。卷积从提交前的源窗口 [T-1,T-1+F) 和有效的 [L-1,L-1+F) 复制到对应目标的 [0,F)。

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
    Compact --> Output[卷积最终历史与可选边界历史]
```

`D` 为层数，`B` 为请求数，`H` 为每层 head 数，`P` 为状态块容量，`S` 为每块缓存 token 容量，`T=commit_len` 为重放长度，`L=boundary_recovery_len` 为边界前缀长度。固定 `K=V=128`，value head `h` 访问 `hk = h // (HV // HK)` 的 normalized_key、decay。一个逻辑工作项对应 `(d,b)`，KDA 状态递推和卷积历史整理在该任务内并行推进。

A2、A3、A5 均采用 Vector-only launcher，AIC 空闲，且均以 **2 个 AIV 为一个工作组**协同处理同一逻辑工作项（分别负责 `initial_state` 的 V 行区间 `[0,64)` 和 `[64,128)`，并分担不重叠的卷积通道片）。

```text
Nwork = D*B
maxGroups = floor(availableAiv/2)
groups = min(maxGroups, Nwork)
blockDim = 2*groups
group = aivId/2
aivLane = aivId % 2
v in [64*aivLane, 64*(aivLane+1)), k in [0,K)
```

这段伪代码把层和请求组成融合任务。总任务数 `Nwork=D*B`，任务编号 `work` 从 0 到 `Nwork-1`。

- **A2/A3**：两个相邻 block 组成一个 group（`aivLane=0/1` 分别负责状态行 `[0,64)` 与 `[64,128)` 及对应卷积通道片），按整任务 `(layer, request)` 分派。`Nwork <= groups` 时单组单任务直达；常规规模下优先预扫描有效请求表做紧凑调度（`requests <= 256`）并错开起始偏移，减少多核对同一 block 的 HBM 热点争抢；超大规模回退到按层/请求轮转分派。
- **A5**：同样采用 2-AIV/group 协同（`64 行/AIV`，每行 512 B 无填充）。`BuildActiveRequests` 对 `requests <= 256` 预扫描有效请求表并按组错开起始偏移；`S <= 8` 且 `D >= groups` 且 `Nwork > groups` 时开启跨任务 `streamStates` 预取。Host Tiling 读取平台 L2 容量，按 `总 State 流量 > l2Bytes / 2` 统一计算 `canBypassStateL2`，小工作集保留 L2 命中、大工作集关闭 State L2 缓存。
- `blockDim` 是启动的逻辑 block 数，A2/A3 与 A5 均满足 `blockDim = 2 * groups`。
- `k` 是 K 维列下标，范围为 `[0,K)`。它与行下标 `v` 一起定位当前状态矩阵中的元素。

KDA 对每个 token 的递推为读取缓存的逐列 decay，然后令 `X[t+1,v,k]=X[t,v,k]*decay+correction[t,v]*normalized_key[t,k]`。`t` 按序从 0 递增到 `T-1`。处理完第 `L` 个 token 时保存边界状态，处理完第 `T` 个 token 时保存最终状态。并行的卷积路径将源块中最终窗口 `[T-1,T-1+F)` 复制到最终目标的 `[0,F)`；有边界快照时，还将 `[L-1,L-1+F)` 复制到边界目标的 `[0,F)`。

work 和地址用 64 位计算，除法向下取整。必传请求数组始终存在且 B 至少为 1；设备按各请求的 state_commit_len 跳过空请求的读写，全零批仍可启动 kernel。参考用例 D=2、B=2 时有 4 个融合工作项。S=0 时所有合法请求均为 T=0 的空请求。T=0 时跳过 KDA 与卷积写入，避免访问负的 T-1 窗口。Stage 依据 `GetCurNpuArch()`（`DAV_2201` / `DAV_3510`）和 `initial_state` dtype 选择行分工及转换路径，并按卷积窗口尺寸选择 Bulk1D 或常规 PCW 搬运路径。

| Stage | 类型及执行单元 | 功能 | 主要空间 |
| --- | --- | --- | --- |
| 0 | Vector，A2/A3 与 A5 均按每工作项 2 个 AIV（`64 行/AIV`） | 双槽解耦重放 KDA 状态，写回边界和最终状态，并行整理卷积窗口 | 实际 UB 开销见下方按平台和 dtype 列出的布局 |


### 2.2 Stage 0 数据流与资源

#### Stage 0 KDA 重放与卷积整理
A2/A3 与 A5 均采用 **64 行/AIV**（`RowsPerAiv = 64`）、每槽容纳 **8 个 token**（`TokenTile = 8`）的输入双缓冲，并将输入状态槽、独立终态输出槽与边界快照槽解耦：

- **A5（`arch35`）**：配置 2 个只读输入状态槽（`statePool_`）+ 2 个独立终态输出槽（`finalPool_`）+ 2 个边界快照槽（`boundaryPool_`）+ 2 组输入系数槽（`kPool_/gPool_/cPool_`）+ 独立卷积区（FP32 `28 KiB` / BF16 `56 KiB`），五组 UB 槽的 `MTE2`/`V`/`MTE3` 流水同步统一使用 A5 硬件 `Mutex`（`get_buf`/`rls_buf`，10 个 `MutexID`）。`statePool_` 仅保存输入初态，VF 结束即解锁释放，使下一头 State 与 `k/g/c` 同步预取，与 `MTE3` 写回彻底解耦；`Head 0` 提交数据搬入后立即并发搬运/写回卷积窗口，入口使用 Wave 0/Wave 1 `dc_preload` 与 `ICachePreLoad(7)` 隐藏冷读开销。每个 UB token 批次调用一次 `UpdateStateBatch` VF，按左右半行（64 列）每轮 4 行寄存连续重放，批内不经 UB 往返。
- **A2/A3（`arch22`）**：
  - FP32 模式配置 2 个输入/边界槽（`state0_/1_`）+ 2 个独立终态输出槽（`final0_/1_`）+ 独立拆分的 `k0_/g0_/k1_/g1_` 与 `c0_/c1_` 系数槽 + `8960 B` 错位 `Brcb` 临时区 + `16 KiB` 卷积区。重放段（`ReplaySegment`）采用后缀累积衰减合并，将段内 `T` 次整矩阵 `VMUL` 缩减为 1 次 `VMUL + T` 次 `VMLA`；带边界时前缀原位更新 `state0_/1_` 并立刻异步发射 `Boundary` `MTE3` 与下一头预取，后缀写入独立 `final0_/1_` 与 `Boundary` `MTE3` 并发执行。
  - BF16 模式配置 1 个 FP32 工作槽（`state0_`）+ 2 个紧凑输入槽（`boundary_` 双半槽）+ 2 个紧凑终态槽（`final0_/1_`）+ 2 个紧凑边界槽（`bndPacked_` 双半槽）+ `22 KiB` 卷积区；每次 `CastState<true, true>` 后均带 `PipeBarrier<PIPE_V>()`，确保跨 head 复用 `state0_` 无 WAR 冒险。
- **尾轴连续与 PWC 通用步长搬运与对齐保护**：所有缓存与请求向量均由 Host `ReadLayerStrides` + `CheckTensorList` 校验为 ND 格式、非负步长且各层 shape 与每维 stride 完全一致（不要求整张张量连续：`state`/`correction`/`normalized_key`/`decay` 与请求向量要求尾轴 `stride[-1] == 1`；`conv` 逻辑维度 `[P, C, W]` 支持 `W` 轴 `stride == 1` 的 PCW 或 `C` 轴 `stride == 1` 的 PWC 视图）。状态行与系数 token 在连续且 32 B 对齐时走零开销 1D `DataCopy` 快路径；非连续行/token 在行距 32 B 对齐且未超 16-bit stride 上限时走 2D `DataCopy`；其余非对齐场景走 2D `DataCopyPad` 或逐行 `TransferVector` 回退。卷积按布局走三条路径：PWC（`convChannelStride == 1 && convTokenStride != 1`）按通道连续块走 1D/2D `DataCopy`（非对齐退化为 2D `DataCopyPad` / 逐槽 `TransferVector`）；PCW 短历史（`prefix * 2 < 32 B`、`W <= convChannelStride <= 32` 且跨块不重叠）走 Bulk1D + `Gather` 批量搬运（按 `(ch - 1) * bulkWidth + history` 截断尾通道避免越界并逐位保留 `[F, convChannelStride)` 填充区）；其余 PCW 走 `LoadConvChunk`/`StoreConvChunk` 双缓冲并发搬运。

#### GM 地址与容量

Stable-ABI 调用 CMake 生成的内部 Inner ACLNN 接口，按 GE 顺序传入五个 aclTensorList，复用 state、conv 列表作为原位输出。D 取列表长度，B 取 state_indices 的长度。Host tiling 逐层校验五组列表内所有层（`layer 0 .. D-1`）的 format、dtype、shape 与各维 stride 完全一致，校验 `conv` 满足 PCW（`stride[-1] == 1`）或 PWC（`stride[1] == 1`）、其余输入满足尾轴 `stride[-1] == 1` 且寻址范围不溢出 `uint64_t`；将 15 个非尾轴及 `conv` 时间轴 stride 写入 `CommitTiling`，内核按层提取逻辑首地址并按各维 stride 精确寻址。工作区仅保留运行时所需空间，上限为 200 MiB。S=0 时工作区为 0，内核直接返回。

对任一列表 x 的第 d 层，逻辑坐标 i 的字节地址按 `CommitTiling` 中保存的各维元素 stride 计算（尾轴 stride 恒为 1）。逻辑首地址已包含视图偏移。state 和 conv 的第一轴取物理块号；correction、normalized_key 和 decay 的第一轴取批内行号 b。

#### Stage 0 统一 UB 分配

各槽位按 32 B 对齐。请求字段保存在标量寄存器中。Host `CommitUbBytes(a5, bf16, slots)` 与 kernel 实际 `InitBuffer` 逐项严格一致，并附加 `2048 B` `UbGuard`。

#### A2/A3，每个 AIV 处理 64 行（`T=8`，峰值均为 194,304 B / 准入 196,352 B）

FP32 工作态与终态槽行距为 544 B（行尾 32 B 错开 bank group，`repeat stride = 17` 块）；`k0_/k1_`（各 6400 B，+256 B 偏移落 BG 8）与 `g0_/g1_`（各 6400 B，基址天然落 BG 8）各自存放 FP32 展开区与末尾 2048 B BF16 原始输入，互不重叠；`scratch_` 为 2240 个 float（8960 B）ping-pong 错位 `Brcb` 缓冲。

| 槽位 | FP32 模式大小（B） | BF16 模式大小（B） | 生命周期 |
| --- | ---: | ---: | --- |
| `k0_/g0_/k1_/g1_`（4 × 6400 B） | 25600 | 25600 | MTE2 搬入 BF16，Vector `Cast` 后重放消费 |
| `c0_/c1_`（2 × 2048 B） | 4096 | 4096 | 与 `k/g` 同槽交替 |
| `state0_`（及 FP32 `state1_`） | 69632 | 34816 | FP32 双输入/边界槽；BF16 单 FP32 工作槽 |
| `final0_/final1_` | 69632 | 32768 | 独立终态输出双槽（FP32 各 34816 B；BF16 各 16384 B） |
| `boundary_`（BF16 双紧凑输入槽） | 0 | 32768 | BF16 双缓冲紧凑初态 MTE2 接收区 |
| `bndPacked_`（BF16 双紧凑边界槽） | 0 | 32768 | BF16 独立边界打包与 MTE3 写回双槽 |
| `scratch_`（错位 ping-pong `Brcb`） | 8960 | 8960 | 重放期间复用 |
| `conv_`（独立卷积区） | 16384 | 22528 | Bulk1D/Gather 或双缓冲卷积搬运 |
| **合计（+2048 B Guard 准入）** | **194304 (196352)** | **194304 (196352)** | 严格落在 192 KiB（196608 B）UB 内 |

#### A5，每个 AIV 处理 64 行（`T=8`，512 B 无填充行）

A5 `UpdateStateBatch` 在寄存器内直接解包并重放，状态行距为 512 B 无填充（FP32 每槽 32768 B，BF16 每槽 16384 B）；`statePool_`、`finalPool_`、`boundaryPool_` 均配置 2 个独立槽位，消除输入预取与终态/边界写回之间的槽位耦合。

| 槽位 | FP32 模式大小（B） | BF16 模式大小（B） | 生命周期 |
| --- | ---: | ---: | --- |
| `kPool_/gPool_/cPool_`（各 2 × 2048 B） | 12288 | 12288 | 2 组输入系数双缓冲，VF 结束即通过 `Mutex` 释放 |
| `statePool_`（2 槽只读输入状态） | 65536 | 32768 | 仅保存输入初态，VF 结束即释放复用 |
| `finalPool_`（2 槽独立终态输出） | 65536 | 32768 | 保存终态快照并由 MTE3 写回，`Mutex` 保护复用 |
| `boundaryPool_`（2 槽边界/跨批工作区） | 65536 | 65536 | 保存双槽 boundary 快照（BF16 长窗另用槽 0 暂存跨批 FP32 状态） |
| `conv_`（独立卷积区） | 28672 | 57344 | Bulk1D/Gather 或 PCW 提前并发搬运 |
| **合计（+2048 B Guard 准入）** | **237568 (239616)** | **200704 (202752)** | 严格落在 256 KiB UB 内 |

### 2.3 搬运与吞吐估算

下表按 Stage 0 的一个有效 `(d,b)` 工作项统计逻辑流量，含该层全部 H 个 head。实际 GM 流量还取决于 L2 命中情况。

Host `TileCommit` 读取平台 L2 容量 `l2Bytes`，在估算总 State 读写流量超过 `l2Bytes / 2` 时将 `canBypassStateL2` 置 1，否则置 0。大工作集关闭 State 的 L2 缓存以减少写分配与脏行驱逐，小工作集保留 L2 命中收益。A2/A3 仅在 `stateRowStride == KeyDim` 且地址满足 32 B 对齐时叠加 L2 bypass 偏移；A5 仅在 `stateRowStride * sizeof(State)` 满足 64 B 半 cache line 对齐时通过 `SetL2CacheHint(CACHE_MODE_DISABLE)` 关闭 State L2 缓存，非 64 B 对齐行保留 L2 写合并。

本算子的 `op_host/CMakeLists.txt` 仅对 `ascend910b3` 和 `ascend910_9391` 添加编译标志 `-DL2_CACHE_HINT`，供 Ascend C 的 `SetL2CacheHint` 生成读取地址偏移。没有地址偏移时仍按原地址读取。该标志由构建目标决定，无运行时参数，不改变布局、数值或支持范围。移除该编译选项并重新构建即可恢复默认策略。

| 张量 | 读 | 写 | 批量与驻留 |
| --- | ---: | ---: | --- |
| source initial_state | `H*eState*V*K` B | 0 | 读取该层全部 head 的完整状态 |
| normalized_key | `eKey*H*K*T` B | 0 | 每个有效 token、每个 head 读取 K 个元素，载入 FP32 UB 后计算 |
| decay | `eDecay*H*K*T` B | 0 | 每个有效 token、每个 head 读取 K 个元素，载入 FP32 UB 后计算 |
| correction | `eCorrection*H*V*T` B | 0 | 每个有效 token、每个 head 读取 V 个元素，载入 FP32 UB 后计算 |
| boundary_state | 0 | `H*eState*V*K` B 或 0 | 有效边界写回该层全部 head |
| final_state | 0 | `H*eState*V*K` B | 写回该层全部 head |

每个元素的字节数为 `eKey=eDecay=2`、`eCorrection=4`。BF16 状态的 `eState=2`，FP32 状态的 `eState=4`。一个融合任务依次处理 H 个 head；每个 head 读取 T 个 token，每个 token 有 K 个 normalized_key、decay 元素和 V 个 correction 元素。

单融合任务更新 `H*T*V*K` 个状态元素，每元素两乘一加。A2/A3 与 A5 均由两个 AIV 共同完成同一任务的互斥 V 行片。是否对 normalized_key、decay 产生重复物理读取取决于各 AIV 的缓存复用及 L2 命中，性能以设备 profiling 为准。

下表按 Stage 0 的一个有效 `(d,b)` 统计 `conv_state` 的逻辑搬运量，汇总该层和请求的全部通道片。设 `F=W-S+1`，FP16 和 BF16 的卷积元素宽度均为 `eConv=2` B。

| conv_state 窗口 | GM 读（B） | GM 写（B） | 搬运区间 |
| --- | ---: | ---: | --- |
| 最终窗口 | `C*F*eConv` | `C*F*eConv` | 从源块的 `[T-1,T-1+F)` 写到最终块的 `[0,F)` |
| 边界窗口 | `C*F*eConv` | `C*F*eConv` | 有效边界时从源块的 `[L-1,L-1+F)` 写到边界块的 `[0,F)`，无边界时读写均为 0 |

每个 `(d,b)` 的卷积数据读写合计为 `2*C*F*eConv` B，有有效边界时为 `4*C*F*eConv` B。整次调用对所有有效的 `(d,b)` 求和，得到 Stage 0 的卷积数据搬运量。Stage 0 总逻辑搬运量为 KDA 与卷积两部分之和，用该总量除以融合 kernel 的设备耗时估算逻辑搬运吞吐。

用 `msprof` 的 `op_summary` 记录融合 Stage 0 kernel 的 `Task Duration(us)`。调用链总耗时另行记录。

### 2.4 元数据、同步与验证

上游计划按当前模式提供三个必需请求向量及三个边界可选向量；调用方传入五组逐层张量。Host 校验 `conv` 满足 PCW/PWC 连续轴约束、其余输入满足尾轴 `stride[-1] == 1` 以及跨层 shape/stride 一致性，并将公共维度、15 个 stride、`align_mode`、`null_block_id`、`streamStates` 与 `canBypassStateL2` 写入紧凑 `CommitTiling`（216 B）。AIV 直接按 `ListTensorDesc` 头部偏移读取五路 64 位层指针表，按工作项 `(d,b)` 以各维 stride 公式寻址，`F` 由 `W`、`S` 计算。

`blockDim`、TilingKey 和序列化 tiling data 由同一次 host tiling 产生。直调验证采用同一组结果。绝对 GM 偏移用 64 位计算，请求元数据字段为独立 INT32 数组。


Stage 0 在本 AIV 内使用 MTE2→V 等待输入就绪。FP32 状态直接搬入带填充的 UB 行。A2/A3 分段展开 BF16 系数，按行 Cast BF16 状态。A5 在 VF 中将 BF16 系数和初值转换为 FP32。输入槽消费结束后用 V→MTE2 释放。写回之前等待 MTE2 完成，后续搬入等待仍在使用的 MTE3 槽位释放。A2/A3 的两个 AIV 分别处理互斥的状态行和卷积通道。

V→MTE3 发布 boundary_state 或最终状态写回数据，MTE3→V / MTE3→MTE2 分别保护终态/边界槽和输入状态槽复用。A5 处理 BF16 状态时，批内在寄存器中进行 FP32 递推，长窗口跨批通过 `boundaryPool_[0]` 传递状态。卷积窗口使用独立 `conv_` 缓冲，短历史走 Bulk1D + `Gather`，常规 PCW 在 KDA 计算期间提前并发搬运并用 `convFree_/convReady_` 保护复用。

同一 stream 先完成寻址表上传，再执行一个融合 Stage 0 kernel。每个卷积时间片须在源窗口就绪后启动写回，并在写回完成后复用 UB。调用方在 Stage 0 kernel 之后记录整次提交的完成 event。KDA 和卷积整理共用请求校验结果，跳过空请求或非法记录，地址计算前核对 T、L 及源和目标块范围。

验收采用同一份 Verify 缓存、请求数组及两类初始状态。对同输入的 NPU 最终及边界快照分别与 CPU golden 比较，要求 MARE≤5、MERE≤1.5、RMSE≤1.5 同时成立。卷积历史、未写块和窗口外区域逐位比对。用例覆盖两种状态 dtype 与两种卷积 dtype 的四种组合，以及连续 PCW 通道与历史尾片、同请求源目标别名、L=T、空计划及 T=8/9/16/17。A2/A3 与 A5 均验证同一任务的两个 AIV 行片互斥且完整覆盖所有 head 与通道片，并覆盖工作项数少于、等于和超过可用 group 数。设备时间线确认卷积 MTE2/MTE3 与 KDA Vector 时间重叠，并分别验证卷积时间片复用等待和源目标别名顺序。

新接口定向用例需包括 R≠P 且 state_indices[b]≠b、普通模式省略可选项、对齐混批、L=T 同址写、单通道 C=1、Bulk1D 卷积通道切分、非连续步长视图（外维切片、行/通道 padding、交错 key/decay、跨层 stride/shape 校验）以及无效哨兵。直接调用内部 ACLNN 时必须按生成签名提供全部请求向量和两个输出别名。对 R<B、跨层形状或 stride 不符、尾轴 `stride != 1`、负步长及 F≤0 验证 tiling 拒绝。旧接口结果不能替代这些用例的验收。
