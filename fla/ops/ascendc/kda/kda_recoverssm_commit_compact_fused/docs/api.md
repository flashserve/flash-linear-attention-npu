# KDA RecoverSSM Python 与 ACLNN 接口设计

一次调用消费已有提交计划，原位更新所有层的状态池和卷积池。每层从 Verify 缓存读取归一化 key、逐列衰减系数和校正量。

ACLNN 要求所有输入 Tensor 的 storage format 为 ND、尾轴步长为 `1`（`stride[-1] == 1`，不要求整张张量连续；其中 `conv` 逻辑维度为 `[P, C, W]`，支持 `W` 轴 `stride[-1] == 1` 的 PCW 布局，也支持 `C` 轴 `stride[1] == 1` 的 PWC 视图，例如物理 `[P, W, C]` 经 `page.transpose(1, 2)` 传入），并且同一 TensorList 内所有层的 shape 与各维度 stride 完全相同。

## 接口签名

```python
from collections.abc import Sequence
from torch import Tensor

def kda_recoverssm_commit_compact_fused(
    conv: Sequence[Tensor],
    state: Sequence[Tensor],
    correction: Sequence[Tensor],
    normalized_key: Sequence[Tensor],
    decay: Sequence[Tensor],
    state_indices: Tensor,
    state_commit_lens: Tensor,
    final_state_indices: Tensor,
    boundary_commit_lens: Tensor | None = None,
    boundary_state_indices: Tensor | None = None,
    boundary_recovery_lens: Tensor | None = None,
    *,
    align_mode: bool = False,
    null_block_id: int = -1,
) -> None: ...
```

```c
aclnnStatus aclnnInnerKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensorList *state,
    const aclTensorList *correction,
    const aclTensorList *conv,
    const aclTensorList *normalizedKey,
    const aclTensorList *decay,
    const aclTensor *stateIndices,
    const aclTensor *stateCommitLens,
    const aclTensor *finalStateIndices,
    const aclTensor *boundaryCommitLens,
    const aclTensor *boundaryStateIndices,
    const aclTensor *boundaryRecoveryLens,
    bool alignMode,
    int64_t nullBlockId,
    const aclTensorList *initialStateOutOut,
    const aclTensorList *convStateOutOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnInnerKdaRecoverssmCommitCompactFused(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

CMake 依据算子注册定义生成两个内部 Inner ACLNN 入口（头文件归档在 `op_api/abi/inner/aclnnInner_kda_recoverssm_commit_compact_fused.h`，不导出到公开 SDK 头文件）。Python 仍按 `conv, state, correction, normalized_key, decay` 传参。Stable-ABI 按上面的 ACLNN 签名重排列表，并将 `state` 和 `conv` 分别复用为 `initialStateOutOut` 和 `convStateOutOut`。直接调用内部 ACLNN 时也必须传入这两个别名。内核原位写回输入页，不能把输出指向独立的缓存。

三个边界计划向量仅在 Python 普通模式下可省略。ACLNN 的六个请求向量均为必传参数。普通模式下，Stable-ABI 用 `stateIndices` 作为缺省向量的占位，内核忽略这些占位值。对齐模式必须提供三个有效边界向量。

## ACLNN 返回值

两个阶段均以 `ACLNN_SUCCESS (0)` 表示成功。查询成功后按返回的 `workspaceSize` 准备工作区，并在指定 stream 提交执行。查询失败时不要提交执行。设备向量中的块号和提交长度由调用方按下文约定生成，工作区查询不读取这些元素。

| 返回码 | 含义 | 典型触发场景 |
| --- | --- | --- |
| `0` (`ACLNN_SUCCESS`) | 成功 | 合法输入，工作区查询或执行成功 |
| `161001` | 必选输入为空 | `state` 等动态列表为空，或 `align_mode=True` 时缺失三个边界向量 |
| `161002` | 参数 dtype/类型非法 | `conv`/`state`/`correction`/`normalized_key`/`decay` 或请求向量 dtype 不在支持范围 |
| `561002` | Tiling 校验失败（附带结构化 `OP_LOGE_FOR_*` 错误信息） | 列表层数不一致、跨层 dtype/shape/stride 不一致、秩/形状不合法、`HV % HK != 0`、`R < B`、`W < S`、非法步长（`conv` 既不满足 `stride[-1] == 1` 也不满足 `stride[1] == 1`，其余输入尾轴 `stride != 1`，或负步长）、平台不受支持或 UB/workspace 超限 |

## 支持范围

| 参数 | 形状与 dtype | 寻址 |
| --- | --- | --- |
| conv | 每层 [P,C,W]（`stride[-1]==1` 或 `stride[1]==1`），FP16/BF16 | 逻辑 `[P, C, W]`：支持 PCW（`W` 轴连续）与 PWC（物理 `[P, W, C]` 经 `transpose(1, 2)` 传入，`C` 轴连续），允许非连续轴步长 |
| state | 每层 [P,HV,V,K]，FP32/BF16 | 用 state_indices[b] 读源状态 |
| correction | 每层 [R,HV,S,V]，FP32 | R 是请求记录容量，按批内行 b 读 |
| normalized_key | 每层 [R,HK,S,K]，BF16 | Verify 已归一化的 key |
| decay | 每层 [R,HK,S,K]，BF16 | Verify 已计算的逐列衰减系数 |
| state_indices | INT32 [B] | 每行的源物理块号 src |
| state_commit_lens | INT32 [B] | 完整提交长度 T，普通模式与对齐模式的状态和卷积均共用此值 |
| final_state_indices | INT32 [B] | 最终状态和卷积窗口的目标块号 dst |
| boundary_commit_lens | 可选 INT32 [B] | 对齐模式中，边界分支的有效行取 T，普通状态行取 0 |
| boundary_state_indices | 可选 INT32 [B] | 边界状态和卷积窗口的目标块号 |
| boundary_recovery_lens | 可选 INT32 [B] | 从源状态开始，到边界快照为止的前缀长度 L |
| align_mode | Python bool / ACLNN bool | 默认 False；True 表示本批采用对齐提交计划 |
| null_block_id | Python int / ACLNN int64_t | 默认 -1；块号 ≤ 此值代表无效块。对接 vLLM 时传调用方的实际哨兵 |

D 是层数，P 是状态池块数，R 是 Verify 记录容量，B 是本批请求数。每层 conv 的 C、W 分别是通道数和时间槽数，S 是每行记录的 token 容量。HV、HK 分别为 value head 数和 key head 数。读取行 b 时，state 和 conv 取物理块 state_indices[b]，另外三类缓存取记录行 b。六个请求向量均为连续一维 INT32 张量。

五组缓存（conv、state、correction、normalized_key、decay）与六个请求向量均要求各轴步长非负且不溢出寻址范围，**不要求整张张量连续**（允许切片、带 padding 或外维转置视图）：其中 `state`、`correction`、`normalized_key`、`decay` 与六个请求向量要求尾轴步长为 `1`（`stride[-1] == 1`）；`conv`（逻辑 `[P, C, W]`）支持 `W` 轴步长为 `1`（PCW）或 `C` 轴步长为 `1`（PWC，例如物理 `[P, W, C]` 通过 `page.transpose(1, 2)` 零拷贝传入）。算子不申请 GM 中转空间，调用方仍按 ACLNN 返回的大小提供运行时工作区。

五个非空输入列表长度均为 D，按同一层序传入。同组各层（`layer 0 .. D-1`）的 shape、dtype、格式与各轴元素 stride 必须完全一致，并由 host tiling 逐层校验，所有张量均位于同一设备。kernel 按层索引读取对应视图的逻辑首地址，各层可使用独立的存储地址和 storage offset。

conv 和 state 的每个可写视图内，逻辑元素必须对应不同的存储位置。调用方应保持底层存储有效到 stream 执行完成。S=0 时仍按两阶段接口调用，工作区大小为 0，内核在访问页和请求向量前返回，原位输出保留原值。

1≤D≤UINT32_MAX，R≥B>0，P、HK、HV 为正，1≤C,W≤INT32_MAX，K=V=128，HV 是 HK 的正整数倍，0≤S≤W。对 hv 取 hk=hv//(HV//HK)。从源状态开始，按批内请求行 b 的记录重放：

```text
X[t+1,v,j] = X[t,v,j] * decay[b,hk,t,j] + correction[b,hv,t,v] * normalized_key[b,hk,t,j]
```

对齐模式下，普通模式与对齐模式共用 `state_commit_lens[b] = T`；普通状态行置 `boundary_commit_lens[b] = 0`，边界行置 `boundary_commit_lens[b] = T` 并由 `boundary_recovery_lens[b]` 指定边界前缀长度 L（例如接受 5 个 token 且在第 2 步保存边界时，`state_commit_lens[b] = 5`、`boundary_commit_lens[b] = 5`、`boundary_recovery_lens[b] = 2`）。普通模式直接按 `state_commit_lens[b]` 提交。衰减系数来自已写回的 decay 缓存，kernel 将它和 normalized_key 分别扩展为 FP32 后递推。

## 边界行为

Host 从 conv[0].shape[2] 取时间槽容量 W，从 normalized_key[0].shape[2] 取记录 token 容量 S，并校验 correction[0].shape[2]、decay[0].shape[2] 一致。要求 0≤S≤W。tiling 保存 W 和 S，kernel 计算卷积历史长度 F=W−S+1，供最终窗口和边界窗口共用。

T=state_commit_lens[b]，0≤T≤S。T=0 或源/最终块号≤null_block_id 时跳过。有效块在 [0,P) 内。对齐模式中，边界块有效且 1≤L=boundary_recovery_lens[b]≤T 时保存 X[L]，最终保存 X[T]。恰好到达边界允许同一目标且 L=T，可合并写回；两个不同前缀写同一目标不属于合法计划。卷积最终窗口从源块 [T-1,T-1+F) 复制到目标 [0,F)，边界窗口将 T 换成 L。所有窗口取本次写回前的源值，跨请求写目标互斥并避开其他请求的源块。

## 调用示例

普通提交示例（`conv` 为连续 PCW `[P, C, W]`）。

```python
from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused

kda_recoverssm_commit_compact_fused(
    conv, state, correction, normalized_key, decay,
    state_indices, plan.state_commit_lens, plan.final_state_indices,
)
```

对齐提交示例。

```python
kda_recoverssm_commit_compact_fused(
    conv, state, correction, normalized_key, decay,
    state_indices, plan.state_commit_lens, plan.final_state_indices,
    boundary_commit_lens=plan.boundary_commit_lens,
    boundary_state_indices=plan.boundary_state_indices,
    boundary_recovery_lens=plan.boundary_recovery_lens,
    align_mode=True, null_block_id=null_block_id,
)
```

两种模式都原位写回 conv 和 state，返回 None。调用方在同一 stream 或通过事件保证 Verify、计划生成、提交和后续读取的先后顺序。
