# GDN2 Recurrent Python 与 ACLNN 接口设计

GDN-2 recurrent 前向（Ascend 950，Ascend C 实现）。给定 `q/k/v/g/b/w` 与初始状态，逐 token 递推，输出 `out` 与终态。本算子不涉及 `chunk_size`，纯 Vector（无 Cube）。

## 1 接口分层

### 1.1 aclnn 接口（设计）

```c
ACLNN_API aclnnStatus aclnnRecurrentGdn2GetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *b,
    const aclTensor *w,
    aclTensor *initial_state,                // 非 const；可选（nullptr 表示全零初态）
    const aclTensor *cu_seqlens,
    const aclTensor *ssm_state_indices,
    const aclTensor *A_log,
    const aclTensor *dt_bias,
    const aclTensor *num_accepted_tokens,
    double scale,
    bool output_final_state,
    bool inplace_final_state,
    bool use_qk_l2norm_in_kernel,
    bool use_gate_in_kernel,
    bool use_bw_sigmoid_in_kernel,
    bool allow_neg_eigval,
    double lower_bound,                      // 0.0 表示未设置（对应 Python None，走 softplus）；[-5.0, 0.0) 走 sigmoid 下界分支
    bool state_v_first,                      // true: [N_state,HV,V,K]; false: [N_state,HV,K,V]
    const aclTensor *out,
    const aclTensor *final_state,
    uint64_t *workspace_size,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnRecurrentGdn2(
    void *workspace, uint64_t workspace_size,
    aclOpExecutor *executor, aclrtStream stream);
```

参数顺序与修饰符对齐 `aclnnRecurrentKdaGetWorkspaceSize`（不设 `layout` 参数，由输入张量维数 3D/4D 与 `cu_seqlens` 自动判定），命名按 Python 层统一（`q/k/v/g/b/w`、`initial_state`、`A_log`、`out`、`final_state` 等）。

| 参数 | 必选/可选 | 类型 | 读写 | 功能与校验 |
|---|---|---|---|---|
| `q`/`k`/`v` | **必选** | `const aclTensor*` | 读 | `ACL_BF16`，`q/k` 为 3D `[T_total,HK,K]` 或 4D `[B,T,HK,K]`，`v` 为 3D `[T_total,HV,V]` 或 4D `[B,T,HV,V]`；`K = V = 128`，`HV` 为 `HK` 的整数倍（`HV / HK ∈ [1, 16]`）；默认尾轴连续（`stride_d == 1`） |
| `g` | **必选** | `const aclTensor*` | 读 | `ACL_BF16` 或 `ACL_FLOAT`，3D `[T_total,HV,K]` 或 4D `[B,T,HV,K]`，默认尾轴连续 |
| `b` / `w` | **必选** | `const aclTensor*` | 读 | `ACL_BF16` 或 `ACL_FLOAT`；`b` `[...,HV,K]`、`w` `[...,HV,V]`（3D/4D 与 `v` 一致），默认尾轴连续 |
| `initial_state` | **可选** | `aclTensor*` | 读/写 | `ACL_FLOAT` 或 `ACL_BF16`；`nullptr` 表示全零初态（**为 `nullptr` 时禁止与 `inplace_final_state=true` 同时使用**）；非空时 `inplace_final_state=true` 原地写回终态（仅支持外层 slot/head 非连续） |
| `cu_seqlens` | **可选** | `const aclTensor*` | 读 | `ACL_INT32` / `ACL_INT64`；3D 变长输入时必传；4D 输入且 `B==1` 时可传（按变长处理，兼容 `fla`）；4D 且 `B>1` 时传非空报 `ACLNN_ERR_PARAM_INVALID`。**Host 不回读其 Device 值** |
| `ssm_state_indices` | **可选** | `const aclTensor*` | 读 | `ACL_INT32` / `ACL_INT64`；状态池 slot 索引（1D/2D） |
| `A_log` | **可选** | `const aclTensor*` | 读 | **前置 `use_gate_in_kernel=true`**：`ACL_FLOAT`，形状 `[HV]`；`lower_bound == 0.0` 时**必传**，`lower_bound ∈ [-5.0, 0.0)` 时**可选**；`use_gate_in_kernel=false` 时忽略 |
| `dt_bias` | **可选** | `const aclTensor*` | 读 | **前置 `use_gate_in_kernel=true`**：可选，`ACL_BF16` / `ACL_FLOAT`，形状 `[HV,K]`（`nullptr` 按 0）；`use_gate_in_kernel=false` 时忽略 |
| `num_accepted_tokens` | **可选** | `const aclTensor*` | 读 | **前置 `ssm_state_indices != nullptr`**（2D MTP 索引）：`ACL_INT32` / `ACL_INT64`，MTP 接受步数；未传 `ssm_state_indices` 时忽略 |
| `scale` | **必选** | `double` | 读 | 常规 `1/sqrt(128) = 0.0883883476` |
| `output_final_state` | **必选** | `bool` | 读 | `true` 且 `inplace_final_state=false` 时写出到 `final_state`；`false` 时不写回终态 |
| `inplace_final_state` | **必选** | `bool` | 读 | **前置 `initial_state != nullptr`**：`true` 时终态原地写回 `initial_state` |
| `use_qk_l2norm_in_kernel` | **必选** | `bool` | 读 | `true`：核内对 `q/k` 做 L2 归一（对齐仓内 `recurrent_kda`，对应 Issue #691 `use_l2_norm_in_kernel`）；`false`：直接使用输入 `q/k` |
| `use_gate_in_kernel` | **必选** | `bool` | 读 | `true`：核内由 raw `g` 结合对应门控参数（`A_log`/`dt_bias` / `lower_bound`）算对数衰减；`false`：`g` 直接作为对数衰减，忽略 `A_log`/`dt_bias`/`lower_bound` |
| `use_bw_sigmoid_in_kernel` | **必选** | `bool` | 读 | `true`：核内对 `b`/`w` 做 Sigmoid；`false`：直接使用输入 `b`/`w`，忽略 `allow_neg_eigval` |
| `allow_neg_eigval` | **必选** | `bool` | 读 | **前置 `use_bw_sigmoid_in_kernel=true`**：`true` 时仅对 `b` 乘 2（`2σ(b)`，`w` 保持 `σ(w)`），`false` 时 `b`/`w` 均为 `σ(·)`；前置为 `false` 时忽略 |
| `lower_bound` | **必选** | `double` | 读 | **前置 `use_gate_in_kernel=true`**：`0.0` 表示未设置（对应 Python `None`，走 Softplus 分支）；`∈ [-5.0, 0.0)` 走 Lower-Bound Sigmoid 分支；其他非零正值或 `NaN` 报错；前置为 `false` 时忽略 |
| `state_v_first` | **必选** | `bool` | 读 | `true` → `[N_state,HV,V,K]`；`false`（默认）→ `[N_state,HV,K,V]` |
| `out` | **必选** | `const aclTensor*` | 写 | `ACL_BF16`，连续 |
| `final_state` | **可选** | `const aclTensor*` | 写 | **前置 `output_final_state=true && inplace_final_state=false`**：必传，`ACL_FLOAT` 或 `ACL_BF16`；`initial_state` 非空时须与之 dtype/布局一致（仅支持外层 slot/head 非连续） |
| `workspace_size` | **必选** | `uint64_t*` | 输出 | 输出 workspace 大小；常规为 `0` |
| `executor` | **必选** | `aclOpExecutor**` | 输出 | 输出执行器句柄；传 `nullptr` 报 `ACLNN_ERR_PARAM_NULLPTR` |

### 1.2 Python 接口（`fla_npu.ops.ascendc`）

**（1）底层原语：`npu_recurrent_gdn2`**

```python
def npu_recurrent_gdn2(
    q, k, v, g, b, w,
    initial_state=None,
    *,
    cu_seqlens=None,
    ssm_state_indices=None,
    A_log=None,
    dt_bias=None,
    num_accepted_tokens=None,
    scale=None,
    output_final_state=False,
    inplace_final_state=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_bw_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    lower_bound=None,
    state_v_first=False,
    out=None,
):
```

**（2）对外入口：`recurrent_gdn2`**

```python
def recurrent_gdn2(q, k, v, g, b, w,
                   initial_state=None, *,
                   cu_seqlens=None, ssm_state_indices=None,
                   A_log=None, dt_bias=None, num_accepted_tokens=None,
                   scale=None,
                   output_final_state=False, inplace_final_state=False,
                   use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                   use_bw_sigmoid_in_kernel=False, allow_neg_eigval=False,
                   lower_bound=None, state_v_first=False,
                   out=None):
```

---

## 2 实现口径补充

- 本算子通过 OpDef 注册，ACLNN 接口由 CANN 按 OpDef 自动生成 Inner 两阶段签名：`aclnnInnerRecurrentGdn2GetWorkspaceSize` / `aclnnInnerRecurrentGdn2`；参数顺序为 **输入（query,key,value,g,b,w,initial_state,cu_seqlens,ssm_state_indices,A_log,dt_bias,num_accepted_tokens）→ 属性（scale,output_final_state,inplace_final_state,use_qk_l2norm_in_kernel,use_gate_in_kernel,use_bw_sigmoid_in_kernel,allow_neg_eigval,lower_bound,state_v_first）→ 输出（attn_out,initial_state_out,final_state）**。`initial_state_out` 与输入 `initial_state` 为同一存储（in-place 约定），调用方必须传入同一张量。
- Python 公开入口：`fla_npu.ops.ascendc.npu_recurrent_gdn2`（以及无前缀短名 `recurrent_gdn2`），经 Stable-ABI 适配层调用。
- 当前 `b` 与 `w` 必须同 dtype（BF16 或 FP32）；`g` 可独立为 BF16/FP32。

## 3 边界行为

- 空序列：变长模式 `cu_seqlens[i] == cu_seqlens[i+1]` 表示空序列；该任务不写 `out`、不访问状态。
- 4D 输入 + `cu_seqlens`：要求 `B == 1`（按变长处理）；`B > 1` 时传非空 `cu_seqlens` 报参数错误。
- 3D 输入必须提供 `cu_seqlens`（`[N+1]`，int32/int64）。
- 状态池：无 `ssm_state_indices` 时 `initial_state.shape[0]` 必须等于 `N`；有索引时池容量需覆盖索引取值（内层 2D 矩阵必须 dense）。
- 连续性：`q/k/v/g/b/w` 支持外层非连续，最后一个维度必须连续（`stride[-1] == 1`）；`attn_out` 需连续。
- dtype：`q/k/v/attn_out` 为 BF16；`g/b/w` 为 BF16/FP32；`initial_state`/`final_state` 为 FP32/BF16；`A_log` 为 FP32；`dt_bias` 为 FP32/BF16。
- `lower_bound`：`0.0`（未设置）走 softplus；取值须在 `[-5.0, 0.0)` 内走 lower-bound sigmoid。
- `allow_neg_eigval`：仅在 `use_bw_sigmoid_in_kernel=True` 且只对 `b` 生效（`2σ(b)`）。

## 4 调用示例

```python
from fla_npu.ops.ascendc import npu_recurrent_gdn2

o, ht = npu_recurrent_gdn2(
    q, k, v, g, b, w, initial_state=h0,
    cu_seqlens=cu, state_v_first=True,
    output_final_state=True, use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias, lower_bound=-5.0,
)
```
