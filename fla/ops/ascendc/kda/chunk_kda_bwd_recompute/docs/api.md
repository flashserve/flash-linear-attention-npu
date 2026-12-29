# ChunkKdaBwdRecompute API

公开语义与支持范围以本文和 [算子 README](../README.md) 为准；流水、存储与同步见
[设计文档](design.md)。

## Python

```python
from fla_npu.ops.ascendc import npu_chunk_kda_bwd_recompute

gk, w, u, qg, kg = npu_chunk_kda_bwd_recompute(
    q,
    k,
    v,
    g,
    beta,
    A,
    chunk_size=64,
    A_log=A_log,
    dt_bias=dt_bias,
    cu_seqlens=None,
    chunk_indices=None,
    use_gate_in_kernel=True,
    use_exp2=True,
    lower_bound=-5.0,
    input_layout="BNSD",
)
```

这是 Stable-ABI / ctypes 直调 `aclnnChunkKdaBwdRecompute` 的稳定入口。
同一实现也以 `npu_chunk_kda_bwd_recompute` 暴露。Python 返回顺序以 `gk`
开头；aclnn 输出登记顺序为 `w/u/qg/kg/gk`，适配层在返回前重排。

### 参数

| 名称 | 默认 | 类型 / Shape | 说明 |
| --- | --- | --- | --- |
| `q` / `k` | 必选 | `[B, HK, T, 128]`；BF16 | query / key；GQA 要求 `HV % HK == 0` |
| `v` | 必选 | `[B, HV, T, 128]`；BF16 | value |
| `g` | 必选 | `[B, HV, T, 128]`；BF16/FP32 | raw gate；`use_gate_in_kernel=true` 时与 `A_log`/`dt_bias` 一起算 safe-gate |
| `beta` | 必选 | `[B, HV, T]`；BF16/FP32 | delta 系数（已生效，kernel 内不再 sigmoid） |
| `A` | 必选 | `[B, HV, T, chunk_size]`；BF16 | 前向保存的三角系统解（`Akk` 或等价量）；`chunk_size=64` 时最后一维为 64，Ascend950 `chunk_size=32` 时为 32 |
| `chunk_size` | `64` | int | 支持 `64`；在 Ascend950（A5，`arch35`）的独立算子上额外支持 `32` |
| `A_log` | `None` | `[HV]`；FP32 | `use_gate_in_kernel=true` 时必选 |
| `dt_bias` | `None` | `[HV, 128]` 或等价扁平；FP32 | 可选 gate bias |
| `cu_seqlens` | `None` | host int array `[N+1]` | 变长边界；须与 `chunk_indices` 同时提供 |
| `chunk_indices` | `None` | host int array `[2*N_c]` | sequence-major `(seq_id, local_chunk_id)` |
| `use_gate_in_kernel` | `True` | bool | true 时 kernel 内算 gate 并产出 `gk` |
| `use_exp2` | `True` | bool | true 时累计 gate 落在 log2 域（乘 `1/ln(2)`） |
| `lower_bound` | `-5.0` | float | safe-gate 下界，须位于 `[-5, 0)` |
| `input_layout` | `"BNSD"` | str | 仅接受 `BNSD` / `NTD`；不触发布局转换 |

输入须为非私有 ND 格式；L2 会对非连续输入做连续化。独立入口与 ATK 主路径
以定长 dense BNSD 为主。Shape 符号见
[KDA 模型符号表](../../README.md#model-shape-symbols)。

### 返回

Python 固定五元组：

```text
(gk, w, u, qg, kg)
```

| 输出 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `gk` | `[B, HV, T, 128]` | FP32 | chunk 内累计 gate；`use_gate_in_kernel=false` 时 Python 可为 `None` |
| `w` / `qg` / `kg` | `[B, HV, T, 128]` | BF16 | 反向检查点 |
| `u` | `[B, HV, T, 128]` | BF16 | 反向检查点 |

## aclnn

```cpp
aclnnStatus aclnnChunkKdaBwdRecomputeGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *a,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    int64_t chunkSize,
    bool useExp2,
    double lowerBound,
    const char *inputLayout,
    const aclTensor *wOut,
    const aclTensor *uOut,
    const aclTensor *qgOut,
    const aclTensor *kgOut,
    const aclTensor *gkOutOptional,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnChunkKdaBwdRecompute(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

`q/k/v/g/beta/a` 与 `wOut/uOut/qgOut/kgOut` 必传。`inputLayout` 仅精确接受
`BNSD`/`NTD`。独立 L2 用「`gkOutOptional` 是否非空」推导
`useGateInKernel`：非空则开启 gate 并写出 `gk`；为空则分配内部 FP32 缓冲
占位，不作为公开输出。L0 仍接收显式 `useGateInKernel` 布尔属性。

L0 签名：

```cpp
const std::array<const aclTensor *, 5> l0op::ChunkKdaBwdRecompute(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *g, const aclTensor *beta, const aclTensor *a,
    const aclTensor *aLogOptional, const aclTensor *dtBiasOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    int64_t chunkSize, bool useGateInKernel, bool useExp2,
    double lowerBound, const char *inputLayout,
    const aclTensor *wOut, const aclTensor *uOut,
    const aclTensor *qgOut, const aclTensor *kgOut,
    const aclTensor *gkOut, aclOpExecutor *executor,
    const char *modelLayout = "", bool qkHeadMajor = false);
```

返回数组顺序为 `{wOut, uOut, qgOut, kgOut, gkOut}`。`inputLayout` 仅接受
`BNSD/NTD`。独立入口使用空 `modelLayout`，保持 rank-4 head-major 契约。

反向 V2 通过内部 L0 属性 `modelLayout` 传入 `BSND/BNSD/TND/NTD`。此时 q/k/v
按模型布局读取，成对提供 rstd 时 `qkHeadMajor=true`，q/k 为 head-major 的
q_hat/k_hat。g 固定 token-major，beta、A 和五个输出固定 head-major。
packed 张量由调用方补 B=1 视图。两个属性均不对独立 Python/ACLNN 入口开放。

## 数学边界

令 `x = g + dt_bias`。`use_gate_in_kernel=true` 时：

```text
gate = lower_bound * sigmoid(exp(A_log) * x)
gk_i = cumsum(gate)_i * (1 / ln(2))    # use_exp2=true；实现里折入 gateScale
```

随后按 GQA 将 `q/k` 展开到 `HV`，每个 chunk：

```text
e2  = exp2(gk)
qg  = q_hv * e2
kbg = k_hv * beta * e2
vb  = v * beta
kg  = k_hv * exp2(gk_last - gk)
w   = A @ kbg
u   = A @ vb
```

`w/u` 以 BF16 操作数进入 Cube、FP32 累加后 Fixpipe 为 BF16。尾 chunk 只消费
有效行/列。完整精度与 Stage 划分见 [设计文档](design.md#数学与精度)。

## 支持范围

| 维度 | 支持 |
| --- | --- |
| SoC | 注册 A2 / A3 / A5 / A6；A6 走 arch92 和 1:1 MIX，正式验收待补齐 |
| `K` / `V` | 固定 `128` |
| `chunk_size` | `64`（全部注册 SoC）；`32`（仅 Ascend950 独立入口与 L0/L2，见下） |
| head | `0 < HK <= HV` 且 `HV % HK == 0` |
| dtype | `q/k/v/A` 为 BF16；`g/beta` 为 BF16 或 FP32；`A_log`/`dt_bias`/`gk` 为 FP32 |
| layout | `input_layout ∈ {BNSD, NTD}`；独立入口张量为 dense BNSD rank-4 |
| 变长 | 可选 `cu_seqlens` + `chunk_indices`；当前 ATK 主路径为定长 |

`chunk_size=32` 仅在 Ascend950（`isAscend950=true`）开启，要求 `A` 满足 `[B, HV, T, 32]`；`chunk_size=64` 同样要求 `A` 为 `[B, HV, T, 64]`。
架构判据 `isAscend950` 的来源明确为 NPU 架构号查询：`aclnn` L2 入口使用 `op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510`
（`op_host/op_api/aclnn_chunk_kda_bwd_recompute.cpp`），tiling 侧 `isAscend950` 使用
`ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510`（`op_host/op_tiling/chunk_kda_bwd_recompute_tiling.cpp`），
kernel 编译侧对应 `__NPU_ARCH__ == 3510`（`arch35` 头文件同时有 `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` 编译期保护）。
三者判定同一硬件（Ascend950 / A5，SoC `ascend950*`），不依赖 socVersion 字符串前缀。

校验分两层，均在调用方入口执行：
1. **L2 `aclnn` 参数预检 `CheckChunkSpec`**（在必传指针非空、`workspaceSize`/`executor` 非空检查之后、`ParamsDataContiguous`/`l0op` 之前）：
   对 `chunk_size` 非 `64` 且不满足 `(isAscend950 && chunk_size == 32)`、`A` 非四维或四维形状不等于 `[B, HV, T, chunk_size]`、
   `HV % HK != 0`（或 `HV/HK <= 0`），直接记录带 `Reason: ...` 的错误日志并返回 `ACLNN_ERR_PARAM_INVALID`（`161002`），
   对应原因串分别为 `chunkSize must be 64 (or 32 on Ascend950)`、`A shape mismatch`（附 `shape must be [B,Hv,T,chunkSize]=...`）、
   `Hv must be positive and divisible by Hk`。
2. **L0 tiling `CheckSpec` 纵深防御**：同样的条件在 `op_host/chunk_kda_bwd_recompute_tiling_processor.h` 中保留二次校验。

Host 契约单测：[`tests/atk/chunk_kda_bwd_recompute/host/tiling_contract_test.cpp`](../../../../../../tests/atk/chunk_kda_bwd_recompute/host/tiling_contract_test.cpp)（一键脚本 `scripts/run_host_contract_test.py`，纯 CPU 运行，无需 NPU）直接以 `isAscend950=true` 覆盖 A5 正例（`chunk_size=32/64` 放行），以 `isAscend950=false` 覆盖非 A5 拒绝 `chunk_size=32`（即使 `A` 末维为 32 也拒绝）及非 A5 放行 `chunk_size=64`，并覆盖非法 `chunk_size`、`A` 各维不匹配/非四维、`HV % HK != 0` 等拒绝分支。

关于 `A` 四维收紧对合法调用的兼容性：arch35 kernel 索引 `A` 的 GM 地址时硬编码末维步长为 `chunkSize_`
（`op_kernel/arch35/chunk_kda_bwd_recompute_cube.h` 中 `(h * T_ + bos) * chunkSize_`，`layoutA` 亦为 `MakeLayout(chunkSize_, chunkSize_)`），
即 kernel 契约本来就要求 `A` 最后一维等于 `chunk_size`；原 host 只查 `A` 第 1 维属于漏检，传入末维不等于 `chunk_size` 的 `A` 本来就是非法调用。
对满足契约的 `chunk_size=64`（以及 Ascend950 上合法的 `chunk_size=32`）调用完全等价。

**整体 `chunk_kda_bwd` / `chunk_kda_bwd_v2` 总接口的 `chunk_size=64` 限制保持不变**，本 PR 不修改总接口源码。总接口对 `chunk_size=32` 的拦截层与返回码如下：
- `aclnnChunkKdaBwd`（L2，`fla/ops/ascendc/kda/chunk_kda_bwd/op_host/op_api/aclnn_chunk_kda_bwd.cpp:690`）：`chunkSize != 64` 在 **L2 aclnn 入口参数校验层**即返回 `ACLNN_ERR_PARAM_INVALID`（`161002`），原因串 `ChunkKdaBwd requires chunkSize=64`；此外该入口 `disable_recompute=false` 也在同层 L2 返回 `ACLNN_ERR_PARAM_INVALID`（原因串 `disable_recompute=false is reserved but not supported`）。因此总接口根本不会走到内部 recompute L0 或 `ChunkKdaBwdRecompute` 的 tiling。
- `aclnnChunkKdaBwdV2`（L2，`fla/ops/ascendc/kda/chunk_kda_bwd/op_host/op_api/aclnn_chunk_kda_bwd_v2.cpp:202`）：`!(chunkSize == 64 && safeGate && useExp2 && !stateVFirst)` 在 **V2 L2 aclnn 入口参数校验层**返回 `ACLNN_ERR_PARAM_INVALID`（`161002`），同样在进入 recompute tiling 前被拦截。

A2/A3 tiling 要求公开 `gk` 输出缓冲存在；A5/A6 允许 `gk` 为空并由 L2 分配
内部占位。在整体 `chunk_kda_bwd` 的 A2/A3 编排中，本算子位于
`Recompute → FwdH → Prepare → Dhu → Finalize` 链的起点，见
[`../chunk_kda_bwd/docs/A2A3_design.md`](../chunk_kda_bwd/docs/A2A3_design.md)。

## 返回码

| 返回码 | 触发条件 |
| --- | --- |
| `ACLNN_SUCCESS` | workspace 查询和执行成功 |
| `ACLNN_ERR_PARAM_NULLPTR` | 必传输入/输出或 `workspaceSize`/`executor` 为空 |
| `ACLNN_ERR_PARAM_INVALID`（`161002`） | `input_layout` 非 `BNSD`/`NTD`，或 L2 `CheckChunkSpec` 预检发现 `chunk_size` 非 `64`（或非 Ascend950 上为 `32`）、`A` 非 `[B, HV, T, chunk_size]`、`HV % HK != 0`；其余 dtype/shape/不连续参数错误亦由此码返回 |
| `ACLNN_ERR_INNER_CREATE_EXECUTOR` | executor 创建失败 |
| `ACLNN_ERR_INNER_NULLPTR`（`561103`） | 中间 descriptor / 内部 `gk` 缓冲创建失败、`ParamsDataContiguous` 或 L0 执行器调用失败（`l0op` 返回空指针，如绕过 L2 直达 L0 且未通过 `CheckSpec` 时的包装返回码） |

## 验证

ATK：[`tests/atk/chunk_kda_bwd_recompute`](../../../../../../tests/atk/chunk_kda_bwd_recompute/README.md)。
离线冒烟：`torch_custom/fla_npu/test/test_npu_chunk_kda_bwd_recompute.py`。

精度门限（相对融合 CPU 标杆的 max abs diff）：`gk/qg/kg < 0.05`，
`w/u < 0.15`。
