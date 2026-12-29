# FlashGdnGrad API

`FlashGdnGrad` 实现面向 Atlas A2/A3（`DAV_2201`）的 `chunk_size=32`、Head 维度切分单 kernel 大融合 Gated Delta Rule 反向计算。算子基于 ReWY 残差反向推导（7 次局部 WY 矩阵乘缩减为 3 次）与标量门控 Gram 消除，将全流程中间状态压缩至 tiling workspace `<= 200 MB` 内完成。

对标参考：
- 接口签名与语义：[cann/ops-transformer `flash_gdn_grad.py#L325`](https://gitcode.com/cann/ops-transformer/blob/master/attention/flash_gdn_grad/torch_extension/flash_gdn_grad.py#L325)
- `cu_seqlens_cpu` 扩展：[cann/ops-transformer `flash_kda_grad.py#L130`](https://gitcode.com/cann/ops-transformer/blob/master/attention/flash_kda_grad/torch_extension/flash_kda_grad.py#L130)
- 工程代码风格与分层：本仓 PR #1008（`ChunkKdaFwdFused` 独立 L0 融合 + L2 ACLNN + Stable-ABI）
- 数学优化理论：`ReWY: Faster Backpropagation for Delta-Rule Attention — From 7 to 3 Matrix Multiplications`（arXiv:2611.01940v2）

## Python 入口

```python
from fla_npu.ops.ascendc import flash_gdn_grad  # 与 npu_flash_gdn_grad 互为别名

dq, dk, dv, dh0, dg, dbeta, dA_log, dBias = flash_gdn_grad(
    q, k, v, g, beta, do, dht=None,
    Aqk=None, Akk=None, metadata=None, *,
    initial_state=None, chunk_states=None,
    w=None, u=None, v_new=None, qg=None, kg=None,
    g_cumsum=None, q_rstd=None, k_rstd=None, beta_sigmoid=None,
    A_log=None, dt_bias=None,
    cu_seqlens=None, cu_seqlens_cpu=None, seqused=None,
    scale=None,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    layout="TND",
)
```

Python 适配层不做任何参数/形状/组合拦截，全部合法性校验由 Host 侧 `aclnnFlashGdnGradGetWorkspaceSize` 与 tiling 执行并通过结构化 `errmsg` 上报。

## ACLNN L2

头文件见 [`op_host/op_api/aclnn_flash_gdn_grad.h`](../op_host/op_api/aclnn_flash_gdn_grad.h)。

```cpp
aclnnStatus aclnnFlashGdnGradGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *g, const aclTensor *beta, const aclTensor *dO,
    const aclTensor *dhtOptional, const aclTensor *aqkOptional,
    const aclTensor *akkOptional, const aclTensor *metadataOptional,
    const aclTensor *initialStateOptional, const aclTensor *chunkStatesOptional,
    const aclTensor *wOptional, const aclTensor *uOptional,
    const aclTensor *vNewOptional, const aclTensor *qgOptional,
    const aclTensor *kgOptional, const aclTensor *gCumsumOptional,
    const aclTensor *qRstdOptional, const aclTensor *kRstdOptional,
    const aclTensor *betaSigmoidOptional, const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional, const aclTensor *cuSeqlensOptional,
    const aclIntArray *cuSeqlensCpuOptional, const aclTensor *sequsedOptional,
    double scale, bool useScaleDefault,
    bool useQkL2normInKernel, bool useGateInKernel,
    bool useBetaSigmoidInKernel, bool allowNegEigval,
    bool disableRecompute, const char *layout,
    const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dvOut,
    const aclTensor *dh0OutOptional, const aclTensor *dgOut,
    const aclTensor *dbetaOut, const aclTensor *dALogOutOptional,
    const aclTensor *dBiasOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnFlashGdnGrad(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream);
```

## 支持平台与规格

| 项目 | 支持范围 |
| --- | --- |
| 平台 | Atlas A2（`ascend910b`）、Atlas A3（`ascend910_93`），架构 `DAV_2201` |
| `chunk_size` | 固定 `32` |
| `K`、`V` | `16` 的正整数倍且 `<= 128`（即 `16, 32, 48, 64, 80, 96, 112, 128`），允许 `K != V` |
| `HK`、`HV` | `HK >= 1`，`HV >= HK` 且 `HV % HK == 0`（任意正整数 GVA 比例） |
| 布局 `layout` | `"TND"`（3D）、`"BSND"`（4D）、`"BNSD"`（4D） |
| 非连续性 | 支持 `q`、`k`、`v` 任意非连续步长（含尾轴非连续 `stride[-1] != 1` 与融合 QKV 切片 `stride[-2] > K`），零额外 GM workspace |
| 确定性 | 默认 100% 确定性（按 `(seq, hk)` 分组串行累加 `dq/dk`，`dA_log/dBias` 确定性归约，不使用无序原子加） |
| Workspace 上限 | Tiling 申请的 workspace 严格 `<= 200 MB`（含系统 workspace） |

## 布局与输入

令 `B` 为 batch（`TND` 下无 batch 维），`T` 为序列长度（`TND` 下为拼接总 token 数），`Nseq` 为逻辑序列数（定长为 `B`，变长为 `len(cu_seqlens) - 1`），`Nc` 为按 `chunk_size=32` 向上取整的逻辑总 chunk 数。

| `layout` | `q` / `k` / `dq` / `dk` | `v` / `do` / `dv` | `g` / `beta` / `dg` / `dbeta` |
| --- | --- | --- | --- |
| `"TND"` | `[T, HK, K]` | `[T, HV, V]` | `[T, HV]` |
| `"BSND"` | `[B, T, HK, K]` | `[B, T, HV, V]` | `[B, T, HV]` |
| `"BNSD"` | `[B, HK, T, K]` | `[B, HV, T, V]` | `[B, HV, T]` |

| 参数 | 必选性 | Shape / Dtype | 说明 |
| --- | --- | --- | --- |
| `q`, `k`, `v`, `do` | 必选 | 按上表；`BF16` | Query、Key、Value 与输出上游梯度 |
| `g`, `beta` | 必选 | 按上表；`BF16` 或 `FP32` | 标量门控与 Delta 系数。`use_gate_in_kernel=False` 时 `g` 为 token 级原始 log-decay（核内按 32-token chunk 做 cumsum 与自然指数 `exp`） |
| `dht` | 可选 | `[Nseq, HV, K, V]`；`FP32` | 末状态上游梯度；为 `None` 时按全零处理 |
| `Aqk` | 可选 | `TND`: `[HV, T, 32]`；`BSND/BNSD`: `[B, HV, T, 32]`；`BF16` 或 `FP32` | 前向保存的 chunk 内 $C_q$ 矩阵；为 `None` 时核内实时重算 |
| `Akk` | 可选 | `TND`: `[HV, T, 32]`；`BSND/BNSD`: `[B, HV, T, 32]`；`BF16` 或 `FP32` | 前向保存的单位下三角逆矩阵 $A = (I+L)^{-1}$；为 `None` 时核内实时重算 |
| `initial_state` | 可选 | `[Nseq, HV, K, V]`；`FP32` | 前向初始状态；非空时计算并输出 `dh0`，为空时 `dh0` 返回 `None` |
| `chunk_states` | `disable_recompute=True` 必选 | `TND`: `[Nc, HV, K, V]`；`BSND/BNSD`: `[B, Nc_seq, HV, K, V]`；`BF16` 或 `FP32` | 前向保存的每 chunk 入口状态 $S_c$ |
| `v_new` | `disable_recompute=True` 必选 | 与 `v` 同 shape；`BF16` | 前向保存的修正值 $R_c$ |
| `qg`, `kg` | `disable_recompute=True` 必选 | 与 `q`/`k` 同 shape；`BF16` | 前向归一化后的 $\hat{Q}$、$\hat{K}$ |
| `g_cumsum` | `disable_recompute=True` 必选 | 与 `g` 同 shape；`FP32` | 前向保存的 32-token chunk 内累计 log-decay |
| `q_rstd`, `k_rstd` | `disable_recompute=True` 且 `use_qk_l2norm_in_kernel=True` 必选 | `TND`: `[HK, T]`；`BSND/BNSD`: `[B, HK, T]`；`FP32` | 前向 L2Norm 逆标准差 |
| `beta_sigmoid` | `disable_recompute=True` 必选 | 与 `beta` 同 shape；`BF16` 或 `FP32` | 前向激活后的有效 $\beta$（启用 `allow_neg_eigval` 时含 $2\times$ 系数前的 $\sigma(\beta)$ 或直接一致约定：存 $\sigma(\beta)$，核内按 `allow_neg_eigval` 乘 2） |
| `w`, `u` | 可选（ABI 保留） | 可为 `None` | ReWY 反向不读取 `w`/`u` |
| `A_log` | `use_gate_in_kernel=True` 时必选 | `[HV]`；`FP32` | 门控衰减率参数，$g_{\text{step}} = -\exp(A_{\log})\cdot\mathrm{softplus}(g + \mathrm{dt\_bias})$ |
| `dt_bias` | 可选（仅当 `use_gate_in_kernel=True` 且提供 `A_log` 时可用） | `[HV]`；`FP32` | 门控偏置 |
| `cu_seqlens` | 变长可选（NPU Tensor） | `[Nseq+1]`；`INT64` / `INT32` | 变长累计序列长度；`TND` 时须至少提供 `cu_seqlens` 或 `cu_seqlens_cpu` 之一 |
| `cu_seqlens_cpu` | 变长可选（Host `int[]`） | 长度 `Nseq+1` 的 `INT64` 序列 | Host 侧变长累计长度，直接进入 tiling，避免 D2H 同步；若与 `cu_seqlens` 同时提供须优先使用 `cu_seqlens_cpu` |
| `metadata`, `seqused` | 预留（当前不支持） | 仅支持 `None` | 非空时由 Host 返回 `ACLNN_ERR_PARAM_INVALID` 与 `errmsg` |

## 属性

| 属性 | 类型与默认值 | 说明 |
| --- | --- | --- |
| `scale` | `Optional[float] = None` | Query 缩放因子；`None` 时默认 $K^{-0.5}$；须为有限浮点数 |
| `use_qk_l2norm_in_kernel` | `bool = True` | 开启 Q/K L2Norm（$\varepsilon = 10^{-6}$）前向重算与反向链式法则 |
| `use_gate_in_kernel` | `bool = True` | 开启门控激活 $g_{\text{step}} = -\exp(A_{\log})\mathrm{softplus}(g + \mathrm{dt\_bias})$ 及其对 $g, A_{\log}, \mathrm{dt\_bias}$ 的反向 |
| `use_beta_sigmoid_in_kernel` | `bool = True` | 开启 $\beta_{\text{eff}} = \sigma(\beta)$（`allow_neg_eigval=True` 时乘 2）及其反向 |
| `allow_neg_eigval` | `bool = False` | 仅当 `use_beta_sigmoid_in_kernel=True` 时允许为 `True`，将有效 $\beta$ 缩放 $2\times$ |
| `disable_recompute` | `bool = False` | `False` 走全核内重计算；`True` 消费前向缓存张量，跳过前向状态递推 |
| `layout` | `str = "TND"` | 取 `"TND"`、`"BSND"`、`"BNSD"` |

## 输出

固定返回 8 元组 `(dq, dk, dv, dh0, dg, dbeta, dA_log, dBias)`：

| 槽位 | 名称 | Shape / Dtype | 说明 |
| --- | --- | --- | --- |
| 0 | `dq` | 与 `q` 同 shape；`BF16`（连续） | Query 梯度 |
| 1 | `dk` | 与 `k` 同 shape；`BF16`（连续） | Key 梯度 |
| 2 | `dv` | 与 `v` 同 shape；`BF16`（连续） | Value 梯度 |
| 3 | `dh0` | 提供 `initial_state` 时为 `[Nseq, HV, K, V]` `FP32`；否则 `None` | 初始状态梯度 |
| 4 | `dg` | 与 `g` 同 shape 与 dtype（连续） | 门控梯度 |
| 5 | `dbeta` | 与 `beta` 同 shape 与 dtype（连续） | Beta 梯度 |
| 6 | `dA_log` | `use_gate_in_kernel=True` 且提供 `A_log` 时为 `[HV]` `FP32`；否则 `None` | `A_log` 梯度 |
| 7 | `dBias` | `use_gate_in_kernel=True` 且提供 `dt_bias` 时为 `[HV]` `FP32`；否则 `None` | `dt_bias` 梯度 |

## 数学语义

对每个逻辑序列的每个长度至多为 $n \le 32$ 的 chunk（末尾不足 32 的尾块有效长度为 $m_c$，无效位置严格置零）：

1. **前向递推（自然指数）**：
   - 归一化：$\hat{q}_i = q_i / \sqrt{\|q_i\|_2^2 + 10^{-6}}$，$\hat{k}_i = k_i / \sqrt{\|k_i\|_2^2 + 10^{-6}}$（若开启 `use_qk_l2norm_in_kernel`）。
   - 门控：$g_{\text{step},i} = -\exp(A_{\log}) \cdot \mathrm{softplus}(g_i + \mathrm{dt\_bias})$（若开启 `use_gate_in_kernel`，否则 $g_{\text{step},i}=g_i$）；chunk 内前缀和 $G_i = \sum_{t=0}^i g_{\text{step},t}$，$\gamma_i = \exp(G_i)$，$\lambda = \gamma_{m_c-1}$，$r_i = \exp(G_{m_c-1} - G_i)$。
   - Beta：$\beta_i = \alpha \cdot \sigma(\beta_{\text{raw},i})$（$\alpha = 2$ 若 `allow_neg_eigval` 否则 $1$；关闭时 $\beta_i = \beta_{\text{raw},i}$）。
   - 块内三角残差系统：$M = I + L$，$L_{ij} = \mathbf{1}_{i>j}\beta_i \exp(G_i - G_j)\langle \hat{k}_i, \hat{k}_j\rangle$，$A = M^{-1}$。
   - 修正值与状态转移：$R = A(\mathrm{diag}(\beta)V - \mathrm{diag}(\beta\gamma)\hat{K}S)$，$S_+ = \lambda S + (\mathrm{diag}(r)\hat{K})^\top R$。
   - 输出：$C_q = \mathrm{scale}\cdot \mathcal{L}_\le(\hat{Q}\hat{K}^\top \odot \exp(G_i - G_j))$，$O = \mathrm{scale}\cdot \mathrm{diag}(\gamma)\hat{Q}S + C_q R$。
2. **ReWY + Gram-Free 反向**：
   - $\bar{R} = C_q^\top \bar{O} + (\mathrm{diag}(r)\hat{K})\bar{S}_+$
   - 共享敏感度：$P = A^\top \bar{R}$，直接给出 $\bar{V} = \mathrm{diag}(\beta) P$、$\bar{E}_{\text{dir}} = -PS^\top$、$D = -\mathcal{L}_<(P R^\top)$
   - 输出系数：$H_q = \mathcal{L}_\le(\bar{O} R^\top)$
   - 门控加权系数：$\Gamma^{(q)}_{ij} = \mathrm{scale}\cdot (H_q)_{ij}\exp(G_i - G_j)$（$i \ge j$），$\Gamma^{(k)}_{ij} = D_{ij}\exp(G_i - G_j)$（$i > j$）
   - 块内收缩：$A_Q = \Gamma^{(q)}\hat{K}$，$B_Q = (\Gamma^{(q)})^\top \hat{Q}$，$A_K = \Gamma^{(k)}\hat{K}$，$B_K = (\Gamma^{(k)})^\top(\mathrm{diag}(\beta)\hat{K})$
   - 梯度合成：
     - $\bar{\hat{Q}} = \mathrm{scale}\cdot \mathrm{diag}(\gamma)(\bar{O} S^\top) + A_Q$
     - $\bar{\hat{K}} = \mathrm{diag}(\beta\gamma)\bar{E}_{\text{dir}} + \mathrm{diag}(r)(R \bar{S}_+^\top) + B_Q + \mathrm{diag}(\beta)A_K + B_K$
     - $b^{\text{erase}}_i = \gamma_i\langle \hat{k}_i, (\bar{E}_{\text{dir}})_i\rangle + \langle \hat{k}_i, (A_K)_i\rangle$
     - $\bar{\beta}_{\text{eff},i} = \langle v_i, P_i\rangle + b^{\text{erase}}_i$
     - $\bar{G}_i = \langle \bar{\hat{Q}}_i, \hat{q}_i\rangle - \langle \bar{\hat{K}}_i, \hat{k}_i\rangle + 2\beta_i b^{\text{erase}}_i + \mathbf{1}_{i=m_c-1}\big(\lambda\langle S, \bar{S}_+\rangle_F + \sum_t r_t \langle \hat{k}_t, (R\bar{S}_+^\top)_t\rangle\big)$
     - $\bar{g}_{\text{step},t} = \sum_{i=t}^{m_c-1}\bar{G}_i$
     - $\bar{S} = \lambda \bar{S}_+ + (\mathrm{scale}\cdot\mathrm{diag}(\gamma)\hat{Q})^\top \bar{O} - (\mathrm{diag}(\beta\gamma)\hat{K})^\top P$
   - 外层链式法则：L2Norm 反向还原 $\bar{Q},\bar{K}$、门控激活反向还原 $\bar{g}, \overline{A_{\log}}, \overline{\mathrm{dt\_bias}}$、Beta sigmoid 反向还原 $\bar{\beta}$。

## 错误返回码

所有不支持的参数/形状/dtype/layout/开关/平台组合在 L2 Host 校验或 tiling 阶段返回对应错误码，并使用 `OP_LOGE_FOR_INVALID_*` 打印参数名、实际值与约束原因：

- `ACLNN_ERR_PARAM_NULLPTR` (161001)：必选输入/输出指针为空、或启用对应功能缺少必选可选参数（如 `disable_recompute=True` 缺缓存张量、`use_gate_in_kernel=True` 缺 `A_log`、`TND` 缺 `cu_seqlens`/`cu_seqlens_cpu`）。
- `ACLNN_ERR_PARAM_INVALID` (161002)：非 A2/A3 平台、不支持的 `layout`、`K/V` 非 16 倍数或超过 128、`HV % HK != 0`、`allow_neg_eigval=True` 但 `use_beta_sigmoid_in_kernel=False`、非空 `metadata`/`seqused`、非法 `cu_seqlens`、dtype 不合法、shape 不匹配、非有限 `scale` 或 workspace 超过 200 MB。
