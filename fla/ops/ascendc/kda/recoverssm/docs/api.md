# KDA RecoverSSM API 与调用示例

本文描述 A2/A3/A5 的 Python 和 ACLNN 接口。设备 kernel 由 host 根据输入类型和 tiling 调度。

## 1. API 总览

| 通路 | 入口 | 用途 |
| --- | --- | --- |
| Python 主入口 | `fla_npu.ops.ascendc.kda_recoverssm_commit_compact_fused` | 通过 Stable-ABI 发起原位提交 |
| aclnn | `aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize` / `aclnnKdaRecoverssmCommitCompactFused` | 校验参数、获取 executor 并在指定 stream 执行 |

两条通路都消费 Verify 写出的 `correction`、归一化 `k` 和 log-decay `g`，以及上游生成的请求元数据。一次调用在一个融合 Stage 中重放已接受 token、写回 KDA 状态并整理卷积历史。A2/A3 每个 `(d,b)` 任务由两个 AIV 分担互斥的 64 行，A5 每个任务由一个 AIV 处理全部 128 行。Ascend C 直调留作内部验证入口。

## 支持范围

`D` 为层数，`P` 为状态块容量，`HV` 为状态和 correction 的 head 数，`HK` 为 K/G 的 head 数，`V` 和 `K` 为状态矩阵行数和列数，`S` 为每块缓存的 token 容量，`B` 为请求数。A2/A3/A5 使用同一接口，支持 FP32 和 BF16，固定 `K=V=128`。K/G 视图可以共用紧密存储，也可以在相邻块间留有填充。

## 主 case

来源为用户提供的 Recurrent Commit 模型表。`B=16`、`HK=HV=6`、`K=V=128`、`D=128`、`S=8`，布局为 ND。模型表中的 `T=128` 指上游 Verify 的整批 token 数（`total_tokens`）。Verify 的 q 为 `[1,128,6,128]`，`query_start_loc` 长度为 17，`state_indices` 长度为 16。每个请求填满 8 个槽位时，前缀和为 `[0,8,...,128]`。

Commit 按请求读取五个长度为 16 的元数据数组。每个有效请求从对应源块的槽位 0 开始，只重放 `commit_lens[b]` 个 token，本例取值为 0 至 8。各请求的实际接受长度由上游提供。下文涉及单请求重放的 T 表示该请求的有效提交长度。

## 公共参数

### 输入

| 参数 | Shape | Dtype | 语义 |
| --- | --- | --- | --- |
| `initial_state` | 长度为 `D` 的张量列表，每项 `[P,HV,V,K]` | FP32 / BF16 | `initial_state[d]` 是第 `d` 层可原位更新的状态池。 |
| `conv_state` | 长度为 `D` 的张量列表，每项逻辑形状 `[P,C,W]` | FP32 / BF16 | 第 `d` 层可原位更新的卷积状态池，`C` 为通道数，`W` 为时间轴容量。 |
| `correction` | 长度为 `D` 的张量列表，每项 `[P,HV,S,V]` | FP32 / BF16 | `correction[d]` 是第 `d` 层 Verify 生成的校正向量，已应用 beta。 |
| `k` | `[D,P,HK,S,K]` 视图 | FP32 / BF16 | 拼接缓存中 k 的逻辑首地址。 |
| `g` | `[D,P,HK,S,K]` 视图 | FP32 / BF16 | 同一拼接缓存中 g 的逻辑首地址。 |
| `state_indices` | `[B]` | INT32 | 每个请求的源状态块编号。 |
| `commit_lens` | `[B]` | INT32 | 每个请求重放的有效 token 数。 |
| `final_state_indices` | `[B]` | INT32 | 每个请求最终状态的目标块编号。 |
| `boundary_state_indices` | `[B]` | INT32 | 每个请求边界快照的目标块编号；无边界时为无效块哨兵。 |
| `boundary_recovery_lens` | `[B]` | INT32 | 从源状态重放到边界快照所需 token 数；无边界时为 0。 |

initial_state、correction 和 conv_state 按层分开存储，列表长度均为 `D`，同类张量各层的 shape 和 dtype 一致。initial_state、correction 和 conv_state 的每一层均使用该视图各轴的元素步长。可写视图的不同逻辑元素必须对应不同存储位置；调用方须保证跨层和跨请求没有读写冲突。五个请求向量各自使用 stride(0)。调用层从每个张量提取地址和 stride，生成内部寻址表。initial_state 输入输出 dtype 相同；递推 FP32。correction、k、g 各自可为 FP32 或 BF16，k/g dtype 相同。所有张量位于同一设备，使用可按元素 stride 寻址的基础存储格式（ND、NCHW、NCDHW、NCL）。每层都执行格式校验。支持 `D,P,HK,HV>=1`、`HV % HK == 0`、`B>=1`、固定 `K=V=128` 和 `S>=0`，不设固定 token 重放长度上限；实际 T 受输入缓存容量、INT32 元数据和地址可表示范围约束。A2/A3 每个任务的两个 AIV 各处理 64 行，A5 一个 AIV 处理完整状态。请求元数据由上游提交计划阶段生成，kernel 不接收 packed plan。

`k` 和 `g` 是同一块 `[k | g]` 存储的两个视图，二者逻辑首地址分别作为参数传入。非空缓存要求同一底层存储且 g 的逻辑首元素在 k 后方 K 个元素。Host 分别读取两个视图的 D/P/HK/S/K 轴步长。对于视图 x，坐标的地址为 x 的逻辑首地址加各轴「索引 × stride」之和，再按元素大小换算。S=0 时没有缓存元素需要寻址。

`conv_state` 与 `state`、`correction` 按相同层顺序提供。`conv_state_layout` 统一指定各层物理轴序，`PCW` 对应 `[P,C,W]`，`PWC` 对应 `[P,W,C]`。各层共享 `P,C,W`，其中 `1 ≤ C,W ≤ 2147483647`，三轴 stride 均可逐层变化。channels 或 history 超限时，ACLNN 返回 `161002`，错误信息包含实际值和允许上限。Host 按轴序从 descriptor 读取块、通道和时间 stride。`S` 是 Verify 缓存容量，允许为 0；每个目标保留的历史长度为 `F=W-S+1`，须满足 `F>0`。当 `S=0` 时只能提交 `T=0` 的空请求，不访问缓存或执行卷积窗口整理。`T=0` 的请求跳过状态与卷积写入。提交长度满足 `0<=T<=S`，S 和 T 不设固定上限，实际范围受张量容量、INT32 元数据和地址可表示范围约束。

### 2.2 输出

| 名称 | Shape | Dtype | 写回语义 |
| --- | --- | --- | --- |
| initial_state | 与输入 initial_state 相同 | 与输入 initial_state 相同 | 原位更新 `final_state_indices` 和有效的 `boundary_state_indices` 指定的块。未写块保留原字节。 |
| conv_state | 与输入 conv_state 相同 | FP32 / BF16 | 原位更新同一批目标块的历史前缀 `[0,F)`。未写块和窗口外的区域保留原字节。 |

### 2.3 属性

`conv_state_layout` 为必传布局属性，取值为 `PCW` 或 `PWC`。Verify 在生成 `g` 时使用门控属性。

### 2.4 数学语义

对每个有效请求的每层每个 value head `hv`，取 `hk = hv // (HV // HK)`。同组相邻 value head 共享 `k[hk]` 和 `g[hk]`，并各自使用 `correction[hv]`。对该 value head，将源块解码为 FP32 状态 `S0[V,K]`，按本地 token 序号从 0 重放 `commit_len` 个 token。Verify 将归一化 key 和逐列 log-decay 分别写入同一 token 存储的前后半段，并将 beta 已应用的校正向量写入 `correction`。

```text
decay[t,j] = exp(g[d,src,hk,t,j])
S[t+1,v,j] = S[t,v,j]*decay[t,j] + correction[d][src,hv,t,v]*k[d,src,hk,t,j]
```

key 归一化和门控在 Verify 阶段完成，commit 不再重算。递推全程 FP32，边界状态在处理满 `boundary_recovery_len` 个 token 后取样，最终状态在处理满 `commit_len` 个 token 后取样。A2/A3 对修正项乘法与加法分别舍入；A5 的 FP32 状态使用融合乘加，BF16 状态使用分别舍入。两个取样分别写入对应目标块，写回 dtype 与 state 一致。BF16 输出在各快照写回时按最近偶数舍入，后续递推继续使用 FP32 状态。未写块保持原字节。

KDA 状态写回完成后，卷积阶段按同一请求的 `src`、`dst`、`boundary`、有效提交长度 `T` 和边界长度 `L` 复制卷积历史，保持输入 dtype 和元素位模式。对每层、每个通道 `c` 和 `0<=u<F`，执行以下复制。

```text
conv_state[dst,c,u]      = conv_state[src,c,T-1+u]
conv_state[boundary,c,u] = conv_state[src,c,L-1+u]  # 有效边界时
```

源值取自当前请求写回前的卷积源块。允许源块与其中一个目标重合。每个时间片先完成写往异块的窗口搬运，再写回与源块重合的目标。卷积复制保持 FP32 或 BF16 的元素位模式。

## 3. aclnn API

### 3.1 接口签名

```cpp
aclnnStatus aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensor *stateBases,
    const aclTensor *correctionBases, const aclTensor *correctionBlockStrides,
    const aclTensor *convBases, const aclTensor *convBlockStrides,
    const aclTensor *convChannelStrides, const aclTensor *convTokenStrides,
    const aclTensor *initialStateRef, const aclTensor *correctionRef,
    const aclTensor *convStateRef, const aclTensor *k, const aclTensor *g,
    const aclTensor *stateIndices, const aclTensor *commitLens,
    const aclTensor *finalStateIndices, const aclTensor *boundaryStateIndices,
    const aclTensor *boundaryRecoveryLens,
    int64_t layers, int64_t blocks, int64_t heads, int64_t channels,
    int64_t history, int64_t cacheTokens, int64_t convLayout,
    const aclTensor *initialStateOut, const aclTensor *convStateOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);
aclnnStatus aclnnKdaRecoverssmCommitCompactFused(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream);
```

Python 适配层从逐层列表生成七张设备地址与步长表，Stable ABI 将这些表和第 0 层参考张量传给 ACLNN。布局编码为 PCW=0、PWC=1。`GetWorkspaceSize` 创建 executor 并返回所需 workspace 大小，执行入口在指定 stream 上提交融合 kernel。调用方需保持设备表、各层张量及 workspace 有效至执行结束。[ACLNN 声明](../op_host/op_api/aclnn_kda_recoverssm_commit_compact_fused.h)

公开 Python 签名见上文。原有两段式 ACLNN 接口继续接收七张设备表，直接调用者负责确保每层张量与参考描述相符。Python 使用成对的 `aclnnKdaRecoverssmCommitCompactFusedV2GetWorkspaceSize` 和 `aclnnKdaRecoverssmCommitCompactFusedV2`。V2 查询入口在 `convLayout` 后接收 `const aclIntArray *layerDescriptors`。前三个整数依次为 state、conv、correction 的列表长度，后续每条记录为角色、该描述首次出现的层号、设备号、ACL dtype、rank 和五个元素维度（空余维填 0）。角色 10、11 分别标识 `requires_grad=True` 的 initial_state 和 conv_state。旧版 V2 会将这两个角色作为非法描述拒绝。可写状态要求 `requires_grad=False`，否则 V2 返回 `161002` 并报告角色及首个违规层号。角色 20–29 用于逐层传递基础格式范围外或无法识别的存储格式，首个维度字段保存实际格式编号（未知为 -1）。ACLNN 在提交前报告参数、层号和格式并返回 `161002`。原角色编码及合法基础格式记录保持兼容。V2 还将每个角色的首条记录与实际输入张量对照，检查 dtype、rank 和 shape。通过设备地址表直调的 V1 调用方需保证非首层也满足格式限制。角色 0–9 依次对应公开签名的十个位置参数；K/G 和请求的层号均为 0。[V2 接口声明](../op_host/op_api/aclnn_kda_recoverssm_commit_compact_fused_v2.h)


| `GetWorkspaceSize` 参数（按实参顺序） | 类型、形状与含义 |
| --- | --- |
| `stateBases` | 设备 INT64[D,5]，每行是该层逻辑首地址及 P/HV/V/K 四轴元素步长。兼容 INT64[D] 首地址表，此形式所有层沿用 initialStateRef 的四轴步长。 |
| `correctionBases`、`correctionBlockStrides` | 前者为 INT64[D] 逻辑首地址，后者为 INT64[D,4] 的 P/HV/S/V 元素步长。兼容 INT64[D] 的 P 轴步长表，此形式其余三轴沿用 correctionRef。 |
| `convBases`、`convBlockStrides`、`convChannelStrides`、`convTokenStrides` | 四张设备 INT64[D] 表。依次为各层卷积池首地址，以及沿块、通道、时间轴移动一步的元素数。 |
| `initialStateRef`、`correctionRef`、`convStateRef` | 第 0 层的三个张量，分别提供形状和 dtype。 |
| `k`、`g` | 拼接缓存的两个 `[D,P,HK,S,K]` 视图，dtype 相同。 |
| `stateIndices`、`commitLens`、`finalStateIndices`、`boundaryStateIndices`、`boundaryRecoveryLens` | 五个设备 INT32[B] 数组，每个请求分别给出源块、提交长度、最终目标、边界目标和边界重放长度。 |
| `layers`、`blocks`、`heads`、`channels`、`history`、`cacheTokens` | 六个 INT64 标量，依次是 D、P、HV、C、W、S。HK 取自 `k.shape[2]`。 |
| `convLayout` | INT64 布局码，PCW 为 0，PWC 为 1。 |
| `initialStateOut`、`convStateOut` | 两个输出 descriptor。Stable ABI 分别传入 `initialStateRef` 和 `convStateRef`，各层的实际更新通过地址表原位写入。 |
| `workspaceSize`、`executor` | host 输出参数。`uint64_t*` 接收所需工作区字节数，`aclOpExecutor**` 接收执行计划。 |

执行函数的四个参数依次是设备工作区指针 `workspace`、字节数 `workspaceSize`、上一步返回的 `executor` 和目标 `aclrtStream`。设备入口接收上述 17 个输入张量的 GM 地址、两个输出 GM 地址、`usrWorkspace` 和 `tiling`。Host 把尺寸、布局、步长及核分工写入 tiling。[设备入口](../op_kernel/kda_recoverssm_commit_compact_fused.cpp)

### 3.2 调用示例

假设输入 descriptor、stream 和调用方管理的 workspace 分配器已就绪。分配器在字节数为 0 时返回空指针。

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
ACLNN_CHECK(aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    stateBases, correctionBases, correctionBlockStrides,
    convBases, convBlockStrides, convChannelStrides, convTokenStrides,
    initialStateRef, correctionRef, convStateRef, k, g,
    stateIndices, commitLens, finalStateIndices, boundaryStateIndices,
    boundaryRecoveryLens, layers, blocks, heads, channels, history, cacheTokens,
    0 /* PCW */, initialStateRef, convStateRef, &workspaceSize, &executor));
void *workspace = AllocateWorkspace(workspaceSize);
ACLNN_CHECK(aclnnKdaRecoverssmCommitCompactFused(workspace, workspaceSize, executor, stream));
ACL_CHECK(aclrtSynchronizeStream(stream));
```

## 接口签名

```python
fla_npu.ops.ascendc.kda_recoverssm_commit_compact_fused(
    initial_state,
    conv_state,
    correction,
    k, g,
    state_indices, commit_lens,
    final_state_indices, boundary_state_indices, boundary_recovery_lens,
    *, conv_state_layout,
) -> None
```

调用前应将当前线程的 NPU 设备设为输入张量所在设备，适配层从该设备取得当前 stream。多卡约定见[设备与 stream](../../../../../../docs/architecture/torch-npu-decoupled-architecture.md)。Python 异步入队并返回 `None`。同一 stream 的后续操作按顺序看到两类状态的更新。跨 stream 消费者须等待融合 Stage 完成事件。

### 4.2 调用示例

假设 Verify 已在同一 stream 为源块 1 写入至少 4 个 token 的缓存，且卷积源块已具备相应历史。`initial_state` 可直接传 `[layer.kv_cache[1] for layer in layers]`，`correction` 可直接传 `[layer.kv_cache[2] for layer in layers]`，`conv_state` 为同一层顺序的 FP32 或 BF16 卷积状态池列表，示例采用 `[P,C,W]` 物理布局。

```python
import torch
from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused

# kg 是 Verify 已写好的 [D,P,HK,S,2,K] 缓存。
k, g = kg.unbind(dim=-2)
device = initial_state[0].device
state_indices = torch.tensor([1], dtype=torch.int32, device=device)
commit_lens = torch.tensor([4], dtype=torch.int32, device=device)
final_state_indices = torch.tensor([1], dtype=torch.int32, device=device)
boundary_state_indices = torch.tensor([2], dtype=torch.int32, device=device)
boundary_recovery_lens = torch.tensor([2], dtype=torch.int32, device=device)
with torch.npu.device(device):
    kda_recoverssm_commit_compact_fused(
        initial_state,
        conv_state,
        correction,
        k, g,
        state_indices, commit_lens,
        final_state_indices, boundary_state_indices, boundary_recovery_lens,
        conv_state_layout="PCW",
    )
```

KDA 块 2 保存第 2 步后的状态，块 1 保存第 4 步后的状态。卷积整理随后将源块 1 的 `[1,1+F)` 写入卷积块 2 的历史前缀，将 `[3,3+F)` 写入卷积块 1 的历史前缀。

## 边界行为

融合 Stage 直接读取同一份五个长度为 `B` 的 INT32 数组。它们分别是源状态块、有效重放长度、最终状态目标块、边界快照目标块和边界恢复长度。块号空间为 `[0,P)`。无边界时 boundary index 使用无效块哨兵，recovery length 为 0。有效请求满足 `0<=commit_len<=S`，源块和所有有效目标块合法。存在边界快照时须满足 `1<=boundary_recovery_len<=commit_len`，且 boundary 和 final 目标不同。

上游先将 accepted count 裁剪到非负值、请求 query 长度和实际可用输入缓存容量，再写入 commit_lens。无对齐模式将 final_state_indices 设为源块，boundary_state_indices 设为无效哨兵，boundary_recovery_lens 设为 0。对齐模式根据 block table 计算 final 目标和边界目标，并提供从源块重放到边界所需的 token 数。每类状态池分别允许多个请求共享只读源，要求跨请求写集合互斥，且写目标避开其他请求的源块。KDA 与卷积状态池的存储互斥，两类池的可写区域须与缓存和元数据分离。

## 6. 支持范围与异常

首版目标为 A2 `ascend910b`、A3 `ascend910_93` 与 A5 `ascend950` 前向推理。A5 的输入 dtype 和精度组合须通过 A5 验证矩阵后方可声明支持。所有张量使用同一设备。Python Stable-ABI 以逐层列表接收状态、correction 和 conv_state，并在调用层提取地址及 stride。A2/A3 每 AIV 的静态 UB 分配为 148480 B，A5 为 230400 B，目标 UB 上限为 248 KiB。最终资源以各平台编译报告为准。[UB 详设](design.md#stage-0-统一-ub-分配)

请求数组始终传入且 `B>=1`。`T=0` 为空请求，融合 Stage 跳过并忽略其余索引。ACLNN 返回的错误通过公开 Python 入口以 `RuntimeError` 上报。`conv_state_layout` 为必传关键字，仅接受 `PCW`、`PWC`。其他布局值转为内部码 `-1`，ACLNN 对非法布局码返回 `ACLNN_ERR_PARAM_INVALID`（`161002`），诊断包含 `conv_state_layout`、实际布局码及合法取值。`S>W` 同样由 ACLNN 报 `161002`，参数名为 `dimensions`。

Python 组装地址表时记录每个列表的长度，以及每组不同 shape、dtype、设备和可写状态梯度标志首次出现的层号。Stable 通过 V2 将这份 CPU 描述表传给 ACLNN。V2 在创建 executor 前检查逐层约束、K/G 和五个请求张量，随后使用同一融合 kernel。违反这些参数约束时，Python 收到带 `161002`、参数名和失败原因的 `RuntimeError`。

融合 kernel 在计算状态和缓存地址前检查记录的有效长度、索引和边界关系，各自跳过非法请求。设备端只返回整体执行状态。跨请求约束及有限值域由调用方保证，违反该前提的调用行为未定义。

## 7. 标杆与精度

| 对照 | 输入、预期和覆盖 |
| --- | --- |
| GPU 输出标杆 | 冻结相同的输入，在 CUDA 上依次执行 `_commit_kda_state_kernel` 和 `_compact_conv_state_kernel`。取原位写回后的完整状态池和物理布局卷积池，与 Ascend C 相同层、块、坐标的输出比较。新转储携带输入 SHA256。 |
| ATK 独立 CPU replay | 使用同一份 FP32 或 BF16 correction/k/g、源 state 和五个请求元数据数组。按 §2.4 串行运算并克隆状态池后逐块写入预期值。对比两个快照及全池，保留首个不一致的请求、token、层、head、行、列。 |
| 端到端独立标杆 | 按 `test_kda_recoverssm_verify_and_group_commit` 从原始 q/k/v/g/beta 起算。naive recurrent 的状态布局为 [K,V]，比较前转回 [V,K]。对同一输入单独取接受前缀及边界前缀。 |
| 中间量诊断 | Verify 端计算归一化 k、log-decay g 和 `c = sigmoid(raw_beta)*(v-dot(S_decayed,k))`。先分别对比三个缓存，再隔离 replay 误差。 |
| 卷积历史复制 | 从原始卷积池取最终窗口及可选边界窗口，再写入克隆池。逐位比较卷积历史、未写块和窗口外区域。覆盖两种布局、源与目标重合、有无边界及空请求。 |

边界和最终状态对每个元素单独验收。取 `r = abs(标杆)`、`d = abs(实际值 - 标杆)`，按写回状态的 dtype 选择参数。跨设备对齐时，标杆取 GPU 按输出 dtype 实际写回的值。BF16 转储保留原始 16 位，解码后计算误差。

| 写回 dtype | threshold | err |
| --- | ---: | ---: |
| FP32 | 2^-14 | 2^-14 |
| BF16 | 2^-8 | 2^-8 + 2^-14 |

- 当 `r >= threshold` 时，要求 `d <= err * (r + 1e-7)`。
- 当 `r < threshold` 时，要求 `d <= err`。

每个有限值元素均须满足对应条件。未写状态块和整个卷积池（含窗口外区域）逐位比较。

## 8. 设计假设与依据

以下 A1–A6 是从参考实现与测试推导的 A2/A3/A5 首版建议，均待确认。测试列描述用例及其断言。

| 编号 | 公式未规定 | 参考实现与测试依据 | A2/A3/A5 首版假设 |
| --- | --- | --- | --- |
| A1 | 算子入口、调用边界、多层组织 | `KDARecoverSSMCommitContext.commit` 准备请求元数据，再提交 KDA 状态并压缩卷积缓存。Verify 单独运行并写出 correction、normalized k 和 log-decay g。[实现](../recoverssm.py2#L1058) · [测试](../test_kda.py#L731) | 一次调用按同一 stream 顺序原位更新 state 和 conv_state。上游负责 Verify 和五个请求数组的生成。 |
| A2 | shape、layout、stride、head 对应与目标型号 | 提交 kernel 按层、head 和 V 行片寻址，覆盖完整 K。上下文支持各层独立基址及块步长。测试使用两层、两请求、四 head、K=V=128、每块缓存 8 个 token。[实现](../recoverssm.py2#L560) · [测试](../test_kda.py#L605) | 目标为 `ascend910b`、`ascend910_93` 和 `ascend950`。KDA 采用 V-first 和按 `HV/HK` 分组的 key/value head，按层传入独立状态张量。A2/A3 每个任务由两个 AIV 各处理 64 行，A5 每个任务由一个 AIV 处理完整 state，卷积按通道分核并支持 PCW 和 PWC。K=V=128，S>=0。A2/A3 使用两个 16-token 输入槽，A5 使用两个 8-token 输入槽。参考测试覆盖 S=8，定向回归覆盖 `HK/HV=2/6` 的 17-token 跨槽重放、两种卷积布局和逐层 descriptor。 |
| A3 | 缓存坐标、接受长度、空请求和边界块计算 | 元数据准备阶段将接受数裁剪到请求长度及 speculative window；replay 从源块 token 0 开始。测试接受长度为 2/8。对齐时已计算 4 个 token、块长为 8，第二个请求提交第 4 步快照。[实现](../recoverssm.py2#L250) · [测试](../test_kda.py#L764) | 五个请求数组分别传递 source、commit length、final target、boundary target 和 boundary prefix length。commit_len=0 跳过；无边界由哨兵索引和 recovery length 0 表示。 |
| A4 | 状态别名、非法元数据、跨请求冲突与并发 | 普通模式把最终状态写回源块。对齐测试中第二个请求仍把最终状态写回源块，同时写入独立边界块。参考提交 kernel 会跳过无效源、无效最终目标或零长度，边界 store 缺少显式目标校验。[实现](../recoverssm.py2#L569) · [测试](../test_kda.py#L782) | 同请求允许源与某个目标重合，边界与最终目标须不同。调用方排除跨请求读写及写写冲突。融合 Stage 验证五个元数据字段，再访问对应状态池和缓存。Verify 缓存、元数据、提交和状态消费按 stream 顺序或 event 排序。 |
| A5 | 缓存 dtype、有限值域和非有限值处理 | Verify 输出 correction/k/g 的 FP32 缓存。原始 q/k/v/g/beta 仍可为 BF16；state 输入为 FP32 或 BF16，提交递推为 FP32 并在快照写回时转换为 state dtype。Verify 的门控仍支持 None 与 -5.0。[实现](../recoverssm.py2#L647) · [测试](../test_kda.py#L579) · [测试张量](../test_kda.py#L677) | commit 不接收 A_log、dt_bias 或 lower_bound，也不重算 key 归一化及门控。 |
| A6 | 精度口径、确定性、模型范围和时延目标 | 组提交测试使用固定种子，从原始输入独立重算递推，将预期状态转为 V-first，并对每层完整 checkpoint 使用 `atol=rtol=3e-3`。Verify 输出另用 `3e-2`。[测试输入](../test_kda.py#L605) · [测试断言](../test_kda.py#L744) | KDA 边界及最终状态使用 §7 的验收容差，卷积窗口和未触及区域逐位比较。以相同缓存做独立 CPU replay，校准输入值域并验证重复运行确定性。模型 shape 与时延指标待提供。 |

### 参考资料

- [Triton 参考](../recoverssm.py2) 中的 `_kda_recurrent_step`、`_prepare_commit_plan_kernel` 、`_commit_kda_state_kernel` 和 `_compact_conv_state_kernel` 对应 correction 来源、计划、KDA 提交和卷积历史整理。原参考的边界 store 缺少显式目标与尾部掩码，拟定契约要求先检查目标和范围。
- [测试标杆](../test_kda.py) 使用两层、两请求、四 head、K=V=128、S=8、接受长度 2/8；align 用例在已计算长度 4、块长 8 时保存第 4 个 token 后的状态。短窗口仍待验证。
- 两份本地 Python 和公式原稿为任务快照，来源 commit 与复用许可待确认。接口层级和目录组织参考 [RecurrentKda API](../../recurrent_kda/docs/api.md)。
