# KDA RecoverSSM Python 与 ACLNN 接口设计

一次调用消费已有提交计划，原位更新所有层的状态池和卷积池。每层从 Verify 缓存读取归一化 key、逐列衰减系数和校正量。

ACLNN 要求输入 Tensor 的 storage format 为 ND。卷积缓存的 PCW 和 PWC 存储顺序由 ND Tensor 的 stride 表达。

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
    commit_lens: Tensor,
    final_state_indices: Tensor,
    state_commit_lens: Tensor | None = None,
    boundary_commit_lens: Tensor | None = None,
    boundary_state_indices: Tensor | None = None,
    boundary_recovery_lens: Tensor | None = None,
    *,
    align_mode: bool = False,
    null_block_id: int = -1,
) -> None: ...
```

```c
aclnnStatus aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensorList *conv,
    const aclTensorList *state,
    const aclTensorList *correction,
    const aclTensorList *normalizedKey,
    const aclTensorList *decay,
    const aclTensor *stateIndices,
    const aclTensor *commitLens,
    const aclTensor *finalStateIndices,
    const aclTensor *stateCommitLensOptional,
    const aclTensor *boundaryCommitLensOptional,
    const aclTensor *boundaryStateIndicesOptional,
    const aclTensor *boundaryRecoveryLensOptional,
    bool alignMode,
    int64_t nullBlockId,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnKdaRecoverssmCommitCompactFused(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

Python 的五个序列分别映射到五个 ACLNN 列表。普通模式可将四个可选指针全部传 NULL；对齐模式四项必须齐全。C 调用方显式传 alignMode、nullBlockId。查询成功后按 workspaceSize 准备工作区，在指定 stream 调用执行入口。

## ACLNN 返回值

| 返回值 | 含义 |
| --- | --- |
| `ACLNN_SUCCESS` | 工作区查询或执行提交成功。S=0 时返回空执行器。 |
| `ACLNN_ERR_PARAM_NULLPTR`（161001） | 必选列表、列表成员或请求向量为空，或对齐模式缺少任一计划向量。 |
| `ACLNN_ERR_PARAM_INVALID`（161002） | 层数、形状、dtype、格式、stride、可写视图或设备约束不满足，或执行器工作区超过 200 MiB。 |
| `ACLNN_ERR_RUNTIME_ERROR` | 当前设备查询失败，或地址属性查询返回无效参数以外的运行时错误。 |
| `ACLNN_ERR_INNER_CREATE_EXECUTOR`、`ACLNN_ERR_INNER_NULLPTR` | 创建执行器或构建内部张量视图失败。 |

内核入队失败时返回入队状态。执行入口返回 `CommonOpExecutorRun` 的状态。设备向量中的块号和提交长度由调用方按下文约定生成，工作区查询不读取这些元素。

## 支持范围

| 参数 | 形状与 dtype | 寻址 |
| --- | --- | --- |
| conv | 每层逻辑 [P,C,W]，FP16/BF16 | PWC 物理存储用 transpose 视图表达 |
| state | 每层 [P,HV,V,K]，FP32/BF16 | 用 state_indices[b] 读源状态 |
| correction | 每层 [R,HV,S,V]，FP32 | R 是请求记录容量，按批内行 b 读 |
| normalized_key | 每层 [R,HK,S,K]，BF16 | Verify 已归一化的 key |
| decay | 每层 [R,HK,S,K]，BF16 | Verify 已计算的逐列衰减系数 |
| state_indices | INT32 [B] | 每行的源物理块号 src |
| commit_lens | INT32 [B] | 完整提交长度 T，卷积始终使用此值 |
| final_state_indices | INT32 [B] | 最终状态和卷积窗口的目标块号 dst |
| state_commit_lens | 可选 INT32 [B] | 对齐模式中，普通状态分支的有效行取 T，其余取 0 |
| boundary_commit_lens | 可选 INT32 [B] | 对齐模式中，边界分支的有效行取 T，其余取 0 |
| boundary_state_indices | 可选 INT32 [B] | 边界状态和卷积窗口的目标块号 |
| boundary_recovery_lens | 可选 INT32 [B] | 从源状态开始，到边界快照为止的前缀长度 L |
| align_mode | Python bool / ACLNN bool | 默认 False；True 表示本批采用对齐提交计划 |
| null_block_id | Python int / ACLNN int64_t | 默认 -1；块号 ≤ 此值代表无效块。对接 vLLM 时传调用方的实际哨兵 |

D 是层数，P 是状态池块数，R 是 Verify 记录容量，B 是本批请求数。每层 conv 的 C、W 分别是通道数和时间槽数，S 是每行记录的 token 容量。HV、HK 分别为 value head 数和 key head 数。读取行 b 时，state 和 conv 取物理块 state_indices[b]，另外三类缓存取记录行 b。七个请求向量各自按自身的 stride(0) 读取。

state、normalized_key、decay 的 K 轴和 correction 的 V 轴必须满足 stride(-1) == 1，包括 S=0 时的空视图。其余轴仍按实际元素步长寻址，允许行间填充。该约束不适用于 conv 和请求向量。任一层不满足尾轴要求时，ACLNN 在查询工作区时返回 ACLNN_ERR_PARAM_INVALID（161002）。算子不申请 GM 中转空间，调用方仍按 ACLNN 返回的大小提供运行时工作区。

五个非空列表长度均为 D，按同一层序传入。每类缓存各层 shape、dtype 和各轴的元素 stride 相同，所有张量位于同一设备。每个列表以第 0 层为基准，ACLNN 在 workspace 查询阶段逐轴比较实际 stride，包括长度为 0 或 1 的轴。任一轴不一致时返回 ACLNN_ERR_PARAM_INVALID（161002），并报告参数名、层号、轴号、期望值与实际值。S=0 的只读页没有可访问元素；若描述符带底层存储地址，ACLNN 仍校验所属设备。全部参数校验通过后，S=0 返回 workspace 为 0 的空执行器，原位输出保留原值。五组列表作为动态输入下发，kernel 按层索引读取对应视图的逻辑首地址。各层可使用独立的存储地址和 storage offset；不同列表各自使用自己的 stride。conv 和 state 列表指向原位写回的页，另外三个列表只读。conv 和 state 每个可写视图内的逻辑元素必须对应不同存储位置。ACLNN 在提交前检查零步长及正步长导致的内部重叠。只读页仅允许在非尾轴使用广播步长。调用方保持底层存储有效到 stream 执行完成。

1≤D≤UINT32_MAX，R≥B>0，P、HK、HV 为正，1≤C,W≤INT32_MAX，K=V=128，HV 是 HK 的正整数倍，0≤S≤W。对 hv 取 hk=hv//(HV//HK)。从源状态开始，按批内请求行 b 的记录重放：

```text
X[t+1,v,j] = X[t,v,j] * decay[b,hk,t,j] + correction[b,hv,t,v] * normalized_key[b,hk,t,j]
```

对齐模式下，每条有效请求的两个分支长度分别为 (T,0) 或 (0,T)。例如接受 5 个 token 且在第 2 步保存边界时，两分支长度为 (0,5)，边界前缀长度为 2。普通模式直接按 T 提交。衰减系数来自已写回的 decay 缓存，kernel 将它和 normalized_key 分别扩展为 FP32 后递推。

## 边界行为

Host 从 conv[0].shape[2] 取时间槽容量 W，从 correction[0].shape[2] 取记录 token 容量 S，并校验 normalized_key[0].shape[2]、decay[0].shape[2] 一致。要求 0≤S≤W。tiling 保存 W 和 S，kernel 计算卷积历史长度 F=W−S+1，供最终窗口和边界窗口共用。

T=commit_lens[b]，0≤T≤S。T=0 或源/最终块号≤null_block_id 时跳过。有效块在 [0,P) 内。对齐模式中，边界块有效且 1≤L=boundary_recovery_lens[b]≤T 时保存 X[L]，最终保存 X[T]。恰好到达边界允许同一目标且 L=T，可合并写回；两个不同前缀写同一目标不属于合法计划。卷积最终窗口从源块 [T-1,T-1+F) 复制到目标 [0,F)，边界窗口将 T 换成 L。所有窗口取本次写回前的源值，跨请求写目标互斥并避开其他请求的源块。

## 调用示例

普通提交示例。此处底层卷积页是 PWC，因此对每一层交换最后两轴，保留原存储。

```python
from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused

conv = [page.transpose(1, 2) for page in conv_pages_pwc]
kda_recoverssm_commit_compact_fused(
    conv, state, correction, normalized_key, decay,
    state_indices, plan.commit_lens, plan.final_state_indices,
)
```

对齐提交示例。

```python
kda_recoverssm_commit_compact_fused(
    conv, state, correction, normalized_key, decay,
    state_indices, plan.commit_lens, plan.final_state_indices,
    state_commit_lens=plan.state_commit_lens,
    boundary_commit_lens=plan.boundary_commit_lens,
    boundary_state_indices=plan.boundary_state_indices,
    boundary_recovery_lens=plan.boundary_recovery_lens,
    align_mode=True, null_block_id=null_block_id,
)
```

两种模式都原位写回 conv 和 state，返回 None。调用方在同一 stream 或通过事件保证 Verify、计划生成、提交和后续读取的先后顺序。
