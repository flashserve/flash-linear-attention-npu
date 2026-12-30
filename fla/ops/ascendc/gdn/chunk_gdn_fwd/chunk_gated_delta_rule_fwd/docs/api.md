# ChunkGatedDeltaRuleFwd API（arch35 / arch92 chunk64 融合路径）

## 接口

### Python 稳定入口

```python
from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

npu_chunk_gated_delta_rule_fwd(
    q, k, v, g, beta, *,
    initial_state=None,
    output_final_state=False,
    chunk_size=64,
    cu_seqlens=None,
    chunk_indices=None,
    scale=None,
    use_exp2=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    return_intermediate_states=False,
    state_v_first=False,
    a_log=None,
    dt_bias=None,
    layout="BNSD",
)
```

`scale=None` 时取 `K ** -0.5`。公开返回固定为十元组，见[返回](#返回)。

### ACLNN

```cpp
aclnnStatus aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *g, const aclTensor *beta,
    const aclTensor *aLogOptional, const aclTensor *dtBiasOptional,
    const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    const char *layout, double scale, int64_t chunkSize,
    bool useExp2, bool useQkL2norm, bool allowNegEigval, bool stateVFirst,
    const aclTensor *oOut, const aclTensor *finalStateOutOptional,
    const aclTensor *qHatOutOptional, const aclTensor *kHatOutOptional,
    const aclTensor *qRstdOutOptional, const aclTensor *kRstdOutOptional,
    const aclTensor *betaEffOutOptional,
    const aclTensor *gCumsumOutOptional, const aclTensor *aOutOptional,
    const aclTensor *hOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnChunkGatedDeltaRuleFwd(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

内部 L0 入口 `l0op::ChunkGatedDeltaRuleFwdFused` 只由本 ACLNN 入口调用，不属于公开 ABI；
`l0op::ChunkGatedDeltaRuleFwd` 保持 main 的签名，供 chunk32 和 Phase6 路径使用。

## 参数

| 参数 | dtype | 约束 |
| --- | --- | --- |
| `q`、`k` | BF16 | 四维；BNSD/NTD 为 `[B,Hk,T,128]`，BSND/TND 为 `[B,T,Hk,128]` |
| `v` | BF16 | 四维；BNSD/NTD 为 `[B,Hv,T,128]`，BSND/TND 为 `[B,T,Hv,128]`；`Hv % Hk == 0` |
| `g` | BF16/FP32 | `[B,T,Hv]`；融合路径内部转 FP32 |
| `beta` | BF16/FP32 | `[B,T,Hv]`；融合路径内部转 FP32 |
| `a_log`、`dt_bias` | FP32/FP16/BF16 | 融合路径要求为空；非空时 ACLNN 保留 prepare/H/O 组合。Python 稳定入口当前直接拒绝非空值 |
| `initial_state` | BF16/FP32 | 可空；`[N,Hv,128,128]`，末两维物理顺序由 `state_v_first` 决定 |
| `cu_seqlens` | host INT64 数组 | 可空；变长时从 0 开始、以 `T` 结束且单调不降；必须与 `chunk_indices` 同时提供 |
| `chunk_indices` | host INT64 数组 | 可空；canonical sequence-major `(seq, chunk)` 对；变长时容器 `B=1` |
| `layout` | string | `BNSD`、`BSND`、`NTD`、`TND`；公开入口默认 `BNSD` |
| `scale` | float | `None` 时取 `K ** -0.5` |
| `chunk_size` | int64 | 融合路径只接受 `64`；`32` 和 `128` 走各自既有路径 |
| `use_exp2` | bool | 控制门控 `exp2` 域；key64 融合路径固定为 false，其它合法组合回退 |
| `use_qk_l2norm_in_kernel` | bool | 控制核内 Q/K L2Norm，关闭时直接使用输入 Q/K |
| `use_gate_in_kernel` | bool | 融合路径必须为 false；当前 Python 入口拒绝 true |
| `use_beta_sigmoid_in_kernel` | bool | 为 true 时 Python 入口分配并返回 `beta_eff` |
| `allow_neg_eigval` | bool | 为 true 时要求 `beta_eff` 输出非空 |
| `disable_recompute` | bool | 为 true 时导出 `g_cumsum`、`A` 以及可用的 Q/K hat/rstd；为 false 时这些槽位为 None |
| `output_final_state` | bool | 必须与 `finalStateOutOptional` 的物理存在性一致 |
| `return_intermediate_states` | bool | 控制 `h` 是否输出；不影响 `disable_recompute` |
| `state_v_first` | bool | 为 true 时 state/h 的末两维物理顺序为 `[V,K]`，否则 `[K,V]` |

融合路径的选择条件如下；任一条不满足时按 main 既有逻辑回退到 prepare/H/O 或 Phase6：

- `chunk_size == 64`，SoC 为 Ascend 950 / arch35 或 Ascend 960DT / arch92；
- `q/k/v` 为 BF16，`K=V=128`，`Hv % Hk == 0` 且 `Hv/Hk` 为任意正整数；
- `a_log`、`dt_bias` 均为空；
- `use_exp2=false`，Q/K L2Norm 和 beta sigmoid 可分别开关；
- `o` 为连续 ND 且 view offset 为 0。

`o` 之外的扩展输出是否参与选择由调用方是否传入对应可选输出决定；不匹配上述条件的调用保持
原有分派和校验。

## 返回

Python 稳定入口返回十元组：

```text
(o, final_state, g_cumsum, A, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd)
```

| 输出 | dtype | Shape | 条件 |
| --- | --- | --- | --- |
| `o` | BF16 | `[B,T,Hv,V]`（BSND） | 恒有 |
| `final_state` | 与 initial_state 相同；无初态时为 FP32 | `[N,Hv,K,V]`，`state_v_first=true` 时 `[N,Hv,V,K]` | `output_final_state=true` |
| `g_cumsum` | FP32 | `[B,T,Hv]` | `disable_recompute=true` |
| `A` | BF16 | `[B,Hv,T,chunk_size]` | `disable_recompute=true` |
| `beta_eff` | FP32 | `[B,T,Hv]` | `use_beta_sigmoid_in_kernel=true` |
| `h` | BF16 | dense `[B,NT,Hv,K,V]`；packed `[1,total_NT,Hv,K,V]` | `return_intermediate_states=true` |
| `q_hat`、`k_hat` | BF16 | 与 `q`/`k` 相同 | `disable_recompute=true`；核内 L2 关闭时是输入别名 |
| `q_rstd`、`k_rstd` | FP32 | `[B,Hk,T]` | `disable_recompute=true` 且核内 L2 开启 |

`state_v_first=true` 时 `h` 的末两维同样为 `[V,K]`。变长模式使用物理 `B=1` 的 packed
`h` 布局。`beta_eff`、`h` 与 `disable_recompute` 相互独立。

ACLNN 返回码：

| 返回码 | 触发条件 |
| --- | --- |
| `ACLNN_SUCCESS` | workspace 查询或执行成功 |
| `ACLNN_ERR_PARAM_NULLPTR` | 必传输入/输出、`workspaceSize` 或 `executor` 为空 |
| `ACLNN_ERR_PARAM_INVALID` | dtype、shape、format、连续性、属性、gate 组合或变长元数据不合法 |
| `ACLNN_ERR_INNER_CREATE_EXECUTOR` | executor 创建失败 |
| `ACLNN_ERR_INNER_NULLPTR` | Contiguous/ViewCopy 等内部算子未返回有效 tensor |
| `ACLNN_ERR_INNER` | kernel executor 执行失败 |

变长序列边界或初始状态形状校验失败时，报错保留 ACLNN 参数名 `cuSeqlens` 或 `initialState`，
并包含对应的 Python 参数名 `cu_seqlens` 或 `initial_state`，返回码仍为 `ACLNN_ERR_PARAM_INVALID`。

## 兼容性

- 公开 `torch_custom` 十元组与 `aclnnChunkGatedDeltaRuleFwd` ABI 相对 main 不变；本路径只追加
  `fused_prepare`、`output_a`、`use_qk_l2norm` 内部属性。ACLNN 以 `betaEffOutOptional` 是否非空决定是否计算 sigmoid。
- chunk32 使用 main 的实现；Phase6 的 key 1/2/301 及其 workspace 布局不变。
- A2/A3 的 `arch22` 实现相对 main 无差异；A6（`ascend960dt` / `arch92`）在满足上述融合条件时使用原生 `MIX_AIC_1_1` 的 key64 融合路径，其余合法组合保留三段式 Prepare/H/O 路径。
- 所有不匹配融合选择条件的调用保留既有 prepare/H/O 或 Phase6 分派与校验。
