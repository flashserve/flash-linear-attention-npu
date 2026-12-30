# GDN2 Recurrent Python 与 ACLNN 接口设计

GDN-2 recurrent 前向（Ascend 950，Ascend C 实现）。给定 `q/k/v/g/b/w` 与初始状态，逐 token 递推，输出 `out` 与终态。本算子不涉及 `chunk_size`，纯 Vector（无 Cube）。

## 1 接口分层

### 1.1 ACLNN Inner 接口（CANN 按 OpDef 自动生成）

本算子以 `ACLNNTYPE aclnn_inner` 注册，对外提供两阶段 Inner ACLNN 接口（不额外提供 L2 公开包装层）：

```c
aclnnStatus aclnnInnerRecurrentGdn2GetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key,
    const aclTensor *value,
    const aclTensor *g,
    const aclTensor *b,
    const aclTensor *w,
    const aclTensor *initialStateOptional,       // 可选（nullptr 表示 UB 内零初始化）
    const aclTensor *cuSeqlensOptional,          // 可选
    const aclTensor *ssmStateIndicesOptional,    // 可选
    const aclTensor *aLogOptional,               // 可选
    const aclTensor *dtBiasOptional,             // 可选
    const aclTensor *numAcceptedTokensOptional,  // 可选
    double scale,                                // 默认 1/sqrt(128) ≈ 0.0883883476
    bool outputFinalState,
    bool inplaceFinalState,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool useBwSigmoidInKernel,
    bool allowNegEigval,
    double lowerBound,                           // 0.0 表示未设置（对应 Python None，走 softplus）；[-5.0, 0.0) 走 sigmoid 下界分支
    bool stateVFirst,                            // true: [N_state,HV,V,K]; false: [N_state,HV,K,V]
    const aclTensor *attnOut,                    // 必选输出
    const aclTensor *initialStateOutOptional,    // 可选输出（仅 inplaceFinalState=true 时传入，与 initialState 同存储）
    const aclTensor *finalStateOptional,         // 可选输出（仅 outputFinalState=true && !inplaceFinalState 时传入）
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnInnerRecurrentGdn2(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

参数顺序严格对应 `op_host/recurrent_gdn2_def.cpp`（不设 `layout` 参数，由输入张量维数 3D/4D 与 `cu_seqlens` 自动判定）。

| 参数 | 必选/可选 | 类型 | 读写 | 功能与校验 |
|---|---|---|---|---|
| `query`/`key`/`value` | **必选** | `const aclTensor*` | 读 | `ACL_BF16`，`query/key` 为 3D `[T_total,HK,K]` 或 4D `[B,T,HK,K]`，`value` 为 3D `[T_total,HV,V]` 或 4D `[B,T,HV,V]`；`K = V = 128`，`HK ∈ [1, 64]`，`HV` 为 `HK` 的整数倍（`HV / HK ∈ [1, 16]`）；默认尾轴连续（`stride[-1] == 1`） |
| `g` | **必选** | `const aclTensor*` | 读 | `ACL_BF16` 或 `ACL_FLOAT`，3D `[T_total,HV,K]` 或 4D `[B,T,HV,K]`，默认尾轴连续 |
| `b` / `w` | **必选** | `const aclTensor*` | 读 | `ACL_BF16` 或 `ACL_FLOAT`（`b` 与 `w` 须同 dtype）；`b` `[...,HV,K]`、`w` `[...,HV,V]`（3D/4D 与 `value` 一致），默认尾轴连续 |
| `initial_state` | **可选** | `const aclTensor*` | 读 | `ACL_FLOAT` 或 `ACL_BF16`；`nullptr` 表示在 UB 内全零初始化（不申请额外 HBM；**为 `nullptr` 时禁止与 `inplace_final_state=true` 同时使用**）；内层 2D 连续（仅支持外层 slot/head 非连续） |
| `cu_seqlens` | **可选** | `const aclTensor*` | 读 | `ACL_INT32` / `ACL_INT64`；3D 变长输入时必传；4D 输入且 `B==1` 时可传（按变长处理）；4D 且 `B>1` 时传非空报 `ACLNN_ERR_PARAM_INVALID`。**Host 不做 D2H 回读 Device 值**（需保证合法单调区间 `[0, T_total]`，核内对越界值做安全边界截断防非法访存） |
| `ssm_state_indices` | **可选** | `const aclTensor*` | 读 | `ACL_INT32` / `ACL_INT64`；1D `[N]` 或 2D `[N, width]`（4D 稠密模式要求 `width >= T`）；池容量需覆盖全部索引值（Host 不回读 Device 值，核内做边界保护防非法访存） |
| `A_log` | **可选** | `const aclTensor*` | 读 | **前置 `use_gate_in_kernel=true`**：`ACL_FLOAT`，形状 `[HV]`；`lower_bound == 0.0` 时**必传**，`lower_bound ∈ [-5.0, 0.0)` 时**可选**（省略时 `exp(0) = 1.0`）；`use_gate_in_kernel=false` 时完全忽略（不校验 dtype/shape） |
| `dt_bias` | **可选** | `const aclTensor*` | 读 | **前置 `use_gate_in_kernel=true`**：可选，`ACL_BF16` / `ACL_FLOAT`，形状 `[HV,K]`（`nullptr` 按 0）；`use_gate_in_kernel=false` 时完全忽略（不校验 dtype/shape） |
| `num_accepted_tokens` | **可选** | `const aclTensor*` | 读 | **前置 `ssm_state_indices != nullptr`**（2D MTP 索引）：`ACL_INT32` / `ACL_INT64`，形状 `[N]`，元素取值应为 `[1, width]`（若传入 `<= 0` 按第 0 列处理、超 `width` 截断至 `width - 1`）；未传 `ssm_state_indices` 时完全忽略 |
| `scale` | **可选** | `double` | 读 | 默认 `1/sqrt(128) = 0.0883883476`，须为有限值 |
| `output_final_state` | **可选** | `bool` | 读 | 默认 `false`；`true` 且 `inplace_final_state=false` 时写出到 `final_state`；`false` 时 Python 返回第二项为 `None` |
| `inplace_final_state` | **可选** | `bool` | 读 | 默认 `false`；**前置 `initial_state != nullptr`**：`true` 时终态原地写回 `initial_state_out`（需与 `initial_state` 指向同一存储） |
| `use_qk_l2norm_in_kernel` | **可选** | `bool` | 读 | `true`：核内对 `q/k` 做 L2 归一（`eps = 1e-6`）；`false`：直接使用输入 `q/k` |
| `use_gate_in_kernel` | **可选** | `bool` | 读 | `true`：核内由 raw `g` 结合对应门控参数（`A_log`/`dt_bias`/`lower_bound`）算对数衰减；`false`：`g` 直接作为对数衰减，忽略 `A_log`/`dt_bias`/`lower_bound` |
| `use_bw_sigmoid_in_kernel` | **可选** | `bool` | 读 | `true`：核内对 `b`/`w` 做 Sigmoid；`false`：直接使用输入 `b`/`w`，忽略 `allow_neg_eigval` |
| `allow_neg_eigval` | **可选** | `bool` | 读 | **前置 `use_bw_sigmoid_in_kernel=true`**：`true` 时仅对 `b` 乘 2（`2σ(b)`，`w` 保持 `σ(w)`），`false` 时 `b`/`w` 均为 `σ(·)`；前置为 `false` 时忽略 |
| `lower_bound` | **可选** | `double` | 读 | **前置 `use_gate_in_kernel=true`**：`0.0` 表示未设置（对应 Python `None`，走 Softplus 分支）；`∈ [-5.0, 0.0)` 走 Lower-Bound Sigmoid 分支；其他非零值或 `NaN` 报错；前置为 `false` 时忽略 |
| `state_v_first` | **可选** | `bool` | 读 | `true` → `[N_state,HV,V,K]`；`false`（默认）→ `[N_state,HV,K,V]` |
| `attn_out` | **必选** | `const aclTensor*` | 写 | `ACL_BF16`，shape 同 `value`，全维度连续 |
| `initial_state_out` | **可选** | `const aclTensor*` | 写 | **前置 `inplace_final_state=true`**：必传且与 `initial_state` 同存储、同 shape/dtype；`inplace_final_state=false` 时传 `nullptr` |
| `final_state` | **可选** | `const aclTensor*` | 写 | **前置 `output_final_state=true && inplace_final_state=false`**：必传，`ACL_FLOAT` 或 `ACL_BF16`；`initial_state` 非空时须与之 dtype/布局一致（仅支持外层 slot/head 非连续）；否则传 `nullptr` |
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

## 返回

Python 入口 `npu_recurrent_gdn2` / `recurrent_gdn2` 均返回二元组 `(out, final_state)`：

- `out`（`torch.Tensor`，`bfloat16`，shape 同 `v`、全维度连续）：若传入预分配的 `out` 张量则原地写入并返回该张量，否则由算子分配返回。
- `final_state`（`Optional[torch.Tensor]`）：
  - `output_final_state=True` 且 `inplace_final_state=True`：返回被原地更新后的 `initial_state`；
  - `output_final_state=True` 且 `inplace_final_state=False`：返回新分配的终态张量（shape `[S, HV, V, K]` 或 `[S, HV, K, V]`，dtype 同 `initial_state`，`initial_state=None` 时默认 `float32`）；
  - `output_final_state=False`（无论 `inplace_final_state` 为 `True` 或 `False`）：返回 `None`（对齐 `npu_recurrent_kda`；`inplace_final_state=True` 时仍会原地更新 `initial_state`）。

## 返回码

| 返回码 / 异常 | 触发条件 |
| --- | --- |
| `ACLNN_SUCCESS` (`0`) | 执行成功 |
| `ACLNN_ERR_PARAM_NULLPTR` (`161001`) | 必选输入（`query/key/value/g/b/w`）、`attn_out`、`workspace_size` 或 `executor` 为 `nullptr` |
| `ACLNN_ERR_PARAM_INVALID` (`161002`) | 非法 shape/rank/stride（如 `K/V != 128`、3D 缺 `cu_seqlens`、4D `B>1` 传 `cu_seqlens`、`totalTokens == 0`、`attn_out` 非连续、`b/w` dtype 不一致、`lower_bound` 越界、缺失必传 `A_log`、`inplace_final_state=true` 但 `initial_state=nullptr` 等），均通过 `OP_LOGE_FOR_*` 上报参数名、实际值与期望值 |
| Python `ValueError` | Python wrapper 前置校验拦截（`scale` 非有限、`lower_bound` 不在 `[-5.0, 0.0)`、`use_gate_in_kernel=True` 缺 `A_log`、`initial_state=None` 且 `inplace_final_state=True`、3D 缺 `cu_seqlens`、预分配 `out` shape/dtype/连续性不符） |

## 2 实现口径补充

- 本算子通过 OpDef 注册，ACLNN 接口由 CANN 按 OpDef 自动生成 Inner 两阶段签名：`aclnnInnerRecurrentGdn2GetWorkspaceSize` / `aclnnInnerRecurrentGdn2`；参数顺序为 **输入（query,key,value,g,b,w,initial_state[可选],cu_seqlens[可选],ssm_state_indices[可选],A_log[可选],dt_bias[可选],num_accepted_tokens[可选]）→ 属性（scale,output_final_state,inplace_final_state,use_qk_l2norm_in_kernel,use_gate_in_kernel,use_bw_sigmoid_in_kernel,allow_neg_eigval,lower_bound,state_v_first）→ 输出（attn_out,initial_state_out[可选],final_state[可选]）**。
- `initial_state`、`initial_state_out`、`final_state` 均为 `OPTIONAL`：`inplace_final_state=false` 时 `initial_state_out` 传 `nullptr`，`output_final_state=false` 时 `final_state` 传 `nullptr`，零额外显存占用且不别名绑定只读 `initial_state`。
- Python 公开入口：`fla_npu.ops.ascendc.npu_recurrent_gdn2`（以及无前缀短名 `recurrent_gdn2`），经 Stable-ABI 适配层调用，参数名对齐 `q, k, v, g, b, w, initial_state=None, ..., out=None`。
- 当前 `b` 与 `w` 必须同 dtype（BF16 或 FP32）；`g` 可独立为 BF16/FP32。

## 3 边界行为

- 空序列：变长模式下当 `totalTokens > 0` 时，batch 内允许存在单条或多条空序列（`cu_seqlens[i] == cu_seqlens[i+1]`），对应任务不写 `out`、不访问状态；若整批 `totalTokens == 0`，host tiling 会直接返回参数错误。
- 4D 输入 + `cu_seqlens`：要求 `B == 1`（按变长处理）；`B > 1` 时传非空 `cu_seqlens` 报参数错误。
- 3D 输入必须提供 `cu_seqlens`（`[N+1]`，int32/int64），且 `k/v/g/b/w/attn_out` 的第 0 维须等于 `q.shape[0]`。
- 状态池：无 `ssm_state_indices` 且存在状态读写时 `initial_state.shape[0]`（或 `final_state.shape[0]`）必须等于 `N`；有索引时池容量需覆盖索引取值（内层 2D 矩阵必须 dense）。
- 连续性：`q/k/v/g/b/w` 支持外层非连续，最后一个维度必须连续（`stride[-1] == 1`）；`attn_out` 必须全维度连续。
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
