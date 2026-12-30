# ChunkGatedDeltaRuleFwdH

## 功能

共享的 chunk 间状态递推算子，供 GDN 和 KDA 使用。输入固定为 head-major BNSD：

```text
k:   [B,H,T,K]
w:   [B,H_v,T,K]
u:   [B,H_v,T,V]
g:   [B,H_v,T]       optional
gk:  [B,H_v,T,K]     optional
```

`g` 和 `gk` 至少提供一个；两者同时提供时分别作用于 scalar gate 和 key-wise gate。

## 计算

对每个 chunk：

```text
v_new = u - w @ h_prev

scalar_decay = exp(g_last)       if g is provided
key_decay    = exp2(gk_last)     if gk is provided

v_update = v_new * exp(g_last - g)  if g is provided, otherwise v_new
h_next = h_prev * scalar_decay * key_decay + k^T @ v_update
```

逐 K gate `gk` 固定处于 log2 空间，因此固定使用 `exp2`。标量 gate `g` 固定处于自然对数空间，
因此固定使用 `exp`；公共接口不再暴露 `use_exp2`。`v_new` 始终保存，不需要独立 `save_new_value` 属性。

### A5 的 FP32 终态

请求 FP32 `final_state` 时，每个向量核在片上保留 64 列 FP32 状态，按 chunk 递推。
公开输出 `h` 和 `v_new` 仍按接口指定的低精度保存。下一块直接使用片上状态，
不从低精度输出恢复。标量门控既作用于上一块状态，也作用于更新量，输出的 `v_new` 不带衰减。

定长与变长输入在 K=128、V 为 128 的倍数且当前块至少有 16 个 token 时，
两个向量核配合一个 Cube 核计算。向量核把状态和衰减后的更新量分别拆为高位和舍入残差，
Cube 核将两部分乘积累加到同一份 FP32 结果。拆分保留了更多有效位，仍有舍入误差。
连续两个块都使用 Cube 时，向量核在打包下一块的状态时完成上一块的 FP32 状态更新。
计算当前块的残差时，先保留未衰减的低精度输出，再在寄存器中完成门控缩放并按 NZ 布局写入高位和残差。
若下一块不足 16 个 token 或已到序列末尾，则在当前块内完成状态更新。
短尾块由向量核直接进行 FP32 计算，空序列保留初始状态。额外的矩阵乘和数据搬运会增加执行时间。

## Python API

```python
from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd_h

h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
    k,
    w,
    u,
    g=None,
    gk=None,
    initial_state=None,
    output_final_state=False,
    chunk_size=64,
    cu_seqlens=None,
    chunk_indices=None,
    state_v_first=False,
)
```

## 输出

| 输出 | 必选性 | Shape |
| --- | --- | --- |
| `h` | 必选 | dense `[B,N_c,H_v,K,V]`；packed `[1,total_NT,H_v,K,V]`，`state_v_first=true` 时末两维为 `[V,K]` |
| `v_new` | 必选 | `[B,H_v,T,V]` |
| `final_state` | 可选 | `[N,H_v,K,V]`，`state_v_first=true` 时末两维为 `[V,K]` |

`h` 是每个 chunk 的起始状态，前向和反向直接消费 NT-first 存储。`final_state` 仅供调用者输出，
在 `output_final_state=false` 时不创建公开输出。

## aclnn

```cpp
aclnnStatus aclnnChunkGatedDeltaRuleFwdHGetWorkspaceSize(
    const aclTensor *k,
    const aclTensor *w,
    const aclTensor *u,
    const aclTensor *gOptional,
    const aclTensor *gkOptional,
    const aclTensor *initialStateOptional,
    bool outputFinalState,
    int64_t chunkSize,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    bool stateVFirst,
    const aclTensor *hOut,
    const aclTensor *vNewOut,
    const aclTensor *finalStateOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

## 支持范围

- A2/A3/A5。
- FP16/BF16 数据路径，gate 支持 FP16/BF16/FP32，状态支持 FP16/BF16/FP32。
- V=128/256，chunk_size=64/128。
- dense 与 `cu_seqlens/chunk_indices` 变长模式。
- `state_v_first` true/false。
