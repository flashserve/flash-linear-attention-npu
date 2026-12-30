# GDN RecoverSSM Python 与 ACLNN 接口设计

`gdn_recoverssm_commit_compact_fused` 按同一份提交计划，在一次调用中回放各层已接受的 token，原地更新 GDN 状态和卷积历史。跨块时可额外保存一份边界快照。调用方在 Verify 和采样后准备回放记录与提交计划。分核和回放算法见[详细设计](design.md)。

## 接口签名

`fla_npu.ops.ascendc` 同时导出以下入口和别名 `npu_gdn_recoverssm_commit_compact_fused`。所有参数均无默认值，未使用的边界参数需显式传入 `None`。

```python
import torch

def gdn_recoverssm_commit_compact_fused(
    convstates: list[torch.Tensor],
    state: list[torch.Tensor],
    correction: list[torch.Tensor],
    normalized_key: list[torch.Tensor],
    decay: list[torch.Tensor],
    state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    state_commit_lens: torch.Tensor,
    boundary_state_indices: torch.Tensor | None,
    boundary_recovery_lens: torch.Tensor | None,
    boundary_commit_lens: torch.Tensor | None,
    null_block_id: int,
    align_mode: bool,
) -> None: ...
```

Python 返回 `None`。结果写回 `convstates` 和 `state`，两组张量都须满足 `requires_grad=False`。非空批次提交成功后，Python 递增两组张量的版本计数。其余输入只读。

```c
aclnnStatus aclnnInplaceGdnRecoverssmCommitCompactFusedGetWorkspaceSize(
    aclTensorList *convstatesRef,
    aclTensorList *stateRef,
    const aclTensorList *correction,
    const aclTensorList *normalizedKey,
    const aclTensorList *decay,
    const aclTensor *stateIndices,
    const aclTensor *finalStateIndices,
    const aclTensor *stateCommitLens,
    const aclTensor *boundaryStateIndicesOptional,
    const aclTensor *boundaryRecoveryLensOptional,
    const aclTensor *boundaryCommitLensOptional,
    int64_t nullBlockId,
    bool alignMode,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnInplaceGdnRecoverssmCommitCompactFused(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

ACLNN 参数顺序与 Python 一致。前两个 TensorList 同时作为输入和输出。Python 的 `None` 对应 ACLNN 的空指针。

## ACLNN 返回值

1. 调用 `GetWorkspaceSize` 获取工作区字节数和执行器。仅在返回 `ACLNN_SUCCESS`（0）后，按 `workspaceSize` 准备设备工作区。
2. 将工作区、字节数、执行器和目标 stream 传给第二阶段。`ACLNN_SUCCESS` 表示提交成功。输入、原地缓存和工作区须保持有效至执行完成。跨 stream 使用时，调用方需通过事件保证 Verify、计划生成、提交与后续读取的顺序。

查询时若必传的 TensorList 或前三个计划张量指针为空，生成接口返回 `ACLNN_ERR_PARAM_NULLPTR`（161001）。其他失败按 ACLNN 实际返回的非零状态处理。Host 校验张量元数据与属性，设备上的块号和长度由内核逐请求读取。

## 支持范围

A2/A3 共用同一实现，验证以 A2 为准。A5 使用相同接口。所有张量须位于同一 NPU，采用连续 ND 布局。五组 TensorList 按相同层序传入，长度均为 L，同组各层的形状和 dtype 一致。卷积与状态的 dtype 可独立选择。

| 参数 | 形状与 dtype | 说明 |
| --- | --- | --- |
| `convstates` | 每层 `[N, D, W]`，FP16 / BF16 | 原地更新卷积历史，时间轴在最后一维 |
| `state` | 每层 `[N, HV, V, K]`，FP32 / BF16 | 原地更新每个 Value 头的状态矩阵 |
| `correction` | 每层 `[N, HV, S, V]`，FP32 | 每个 token 的修正向量 |
| `normalized_key` | 每层 `[N, HK, S, K]`，BF16 | 已归一化的 Key 向量，可由多个 Value 头共享 |
| `decay` | 每层 `[N, HV, S]`，BF16 | 每个 Value 头、每个 token 一个衰减标量 |
| `state_indices` | `[B]`，INT32 | 源块号 s，五组张量都按 s 读取 |
| `final_state_indices` | `[B]`，INT32 | 最终目标块号 f |
| `state_commit_lens` | `[B]`，INT32 | 最终提交长度 n，范围为 `0 ≤ n ≤ S` |
| `boundary_state_indices` | `[B]`，INT32 或空 | 边界目标块号 q，对齐模式必传 |
| `boundary_recovery_lens` | `[B]`，INT32 或空 | 边界卷积窗口对应的前缀长度 r，对齐模式必传 |
| `boundary_commit_lens` | `[B]`，INT32 或空 | 边界状态回放步数 m，传空时取 r |
| `null_block_id` | Python `int` / ACLNN `int64_t` | 空块标记，取值须在有符号 INT32 范围内 |
| `align_mode` | `bool` | `True` 启用边界快照，`False` 仅写最终结果 |

### 形状约束

| 符号 | 含义与取值 |
| --- | --- |
| L、B | 层数 `1 ≤ L ≤ 128`，请求数 `0 ≤ B ≤ 32` |
| N、D、W | 物理块数、卷积通道数、扩展窗口长度，均为正整数且不超过 `UINT32_MAX` |
| S、H | 每个源块的回放容量 `1 ≤ S ≤ 16`，要求 `W ≥ S`。卷积历史长度 `H = W - S + 1` |
| HV、HK | Value 头数 `1 ≤ HV ≤ 128`，Key 头数 HK 是 HV 的正因数 |
| V、K | 状态矩阵的行数和列数，固定为 `V = K = 128` |

每个张量的元素数不能超过 `INT64_MAX // 4`。对从 0 开始编号的 Value 头 `hv`，使用的 Key 头为 `hk = hv // (HV // HK)`。例如 `HV=12`、`HK=4` 时，头 0、1、2 共用 Key 头 0。

## 边界行为

对请求 b，令 `X[0] = state[s, hv]`，以下省略层号。按 token 顺序执行 FP32 递推，写回时转换为状态的存储类型。

```text
X[t+1] = decay[s,hv,t] * X[t] + outer(correction[s,hv,t,:], normalized_key[s,hk,t,:])
```

| 目标 | 写入的状态 | 从原始 `convstates[s, :, :]` 复制到目标 `[:, :H]` 的窗口 |
| --- | --- | --- |
| 最终块 f | `X[n]` | `[:, n-1 : n-1+H]` |
| 边界块 q | `X[m]` | `[:, r-1 : r-1+H]` |

- 有效块号须满足 `0 ≤ id < N` 且 `id > null_block_id`。若 s 或 f 无效、`n ≤ 0` 或 `n > S`，内核跳过整条请求。`B=0` 时仍校验参数，缓存不变。
- 普通模式忽略三个边界参数的值，可全部传空。两种模式下，传入的所有计划张量均须为 INT32 `[B]`。
- 对齐模式仅在 q 有效、`q != f`、`1 ≤ r ≤ n` 且 `1 ≤ m ≤ n` 时写入边界。其他情况只提交最终块。状态和卷积要保存同一前缀时，传 `m=r` 或将 `boundary_commit_lens` 设为 `None`。
- 同一请求允许 `s=f` 或 `s=q`。卷积只覆盖目标前 H 个元素，尾部保持原值。调用方须确保不同请求的写目标互不重叠，且不会覆盖其他请求的源块。各层可写缓存也不得与其他层或只读输入重叠。

## 调用示例

在已安装匹配的 `torch_npu`、`fla_npu` wheel 和算子包的环境中运行。示例从块 1 回放 3 步，把第 2 步的边界快照写回块 1，最终结果写到块 2。此处 `S=4`、`W=6`，每个窗口保留 3 个元素。

```python
import torch
import torch_npu
from fla_npu.ops.ascendc import gdn_recoverssm_commit_compact_fused as commit

device = torch.device("npu", torch_npu.npu.current_device())
conv = [torch.arange(18, dtype=torch.float16).reshape(3, 1, 6).to(device)]
state = [torch.zeros((3, 1, 128, 128), dtype=torch.float32, device=device)]
correction = [torch.ones((3, 1, 4, 128), dtype=torch.float32, device=device)]
key = torch.zeros((3, 1, 4, 128), dtype=torch.bfloat16)
key[..., 0] = 1
decay = [torch.ones((3, 1, 4), dtype=torch.bfloat16, device=device)]

def plan(value):
    return torch.tensor([value], dtype=torch.int32, device=device)

result = commit(
    conv, state, correction, [key.to(device)], decay,
    plan(1), plan(2), plan(3), plan(1), plan(2), None,
    null_block_id=0, align_mode=True,
)
assert result is None
assert state[0].cpu()[1:, 0, 0, 0].tolist() == [2, 3]
assert conv[0].cpu()[1:, 0, :3].tolist() == [[7, 8, 9], [8, 9, 10]]
```

普通模式可将最后一组计划参数改为 `plan(1), plan(1), plan(3), None, None, None`，并设置 `align_mode=False`。此时仅在源块 1 上提交最终结果。

任一列表为空或各组长度不一致时，Python 抛出 `ValueError`。标量类型错误会触发 `TypeError`。可写张量启用了梯度、张量不连续或设备不一致时会触发 `RuntimeError`。例如将 `plan(1)` 换成 `plan(1).long()` 会因计划张量类型为 INT64 而被拒绝。更多示例见[接口回归测试](../tests/test_npu.py)。
