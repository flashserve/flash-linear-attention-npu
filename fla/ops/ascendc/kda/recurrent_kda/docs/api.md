# RecurrentKda API 与调用示例

## 1. API 总览

| 通路 | API/入口 | 支持情况 |
| --- | --- | --- |
| Python 主入口 | `fla_npu.ops.ascendc.recurrent_kda` | 支持 |
| aclnn | `aclnnRecurrentKdaGetWorkspaceSize` / `aclnnRecurrentKda` | 支持 |
| Ascend C `<<<>>>` | `recurrent_kda<KERNEL_MODE><<<blockDim, nullptr, stream>>>` | 支持 |
| legacy | `torch.ops.npu.npu_recurrent_kda` | 不支持 |

各入口表达同一个 fused recurrent KDA 前向语义。算子计算本身在一个 AICore kernel 内完成，不把
`KdaGateCumsum + recurrent` 暴露为两段式公共实现。

## 2. 公共参数与约束

Shape 符号统一引用 [KDA 模型符号表](../../README.md#model-shape-symbols)。

### 2.1 输入

| 名称 | 必选/可选 | Shape | Dtype | Layout | 说明 |
| --- | --- | --- | --- | --- | --- |
| `q` | 必选 | `BSND=[B,T,H_k,K]` 或 `TND=[T,H_k,K]` | A2/A3: BF16/FP16/FP32；A5/A6: BF16 | BSND/TND | query |
| `k` | 必选 | 与 `q` 相同 | 与 `q` 相同 | BSND/TND | key |
| `v` | 必选 | `BSND=[B,T,H_v,V]` 或 `TND=[T,H_v,V]` | 与 `q` 相同 | BSND/TND | value |
| `g` | 必选 | `BSND=[B,T,H_v,K]` 或 `TND=[T,H_v,K]` | FP32/BF16/FP16 | BSND/TND | 预计算 step log gate 或 raw gate |
| `beta` | 必选 | `BSND=[B,T,H_v]` 或 `TND=[T,H_v]` | FP32/BF16/FP16 | BSND/TND | delta 更新系数 |
| `initial_state` | 必选 | V-first `[state_capacity,H_v,V,K]` 或 K-first `[state_capacity,H_v,K,V]` | FP32/BF16 | ND | 初始状态池；原位和非原位模式均须显式传入非 `None` 张量 |
| `cu_seqlens` | 可选 | `[seq_num+1]` | INT32/INT64 | ND | 提供时，按 `cu_seqlens` 划分序列；为空时 BSND 按 batch 行划分，TND 视为一条序列 |
| `ssm_state_indices` | 可选 | packed `[>=T]` 或 speculative `[seq_num,max_step]` | INT32/INT64 | ND | 每个 token 对应的 state pool 槽索引 |
| `A_log` | 条件必选 | `[H_v]` | FP32 | ND | `use_gate_in_kernel=True` 时，A5/A6 必选；A2/A3 可省略（等价于单位衰减 `exp(0)=1`） |
| `dt_bias` | 可选 | `[H_v*K]` 或 `[H_v,K]` | FP32 | ND | raw gate 偏置 |
| `num_accepted_tokens` | 可选 | `[seq_num]` | INT32/INT64 | ND | 必须与 `ssm_state_indices` 一起传 |
| `out` | 可选（Python 主入口） | 与 `v` 相同 | 与 `v` 相同 | BSND/TND | 预分配连续输出缓冲区；传入时通过 `npu_recurrent_kda.out` 写入并返回同一张量，禁止与 `initial_state` 或任何输入张量内存重叠（允许同 storage 不重叠切片） |

### 2.2 输出

| 名称 | Shape | Dtype | 说明 |
| --- | --- | --- | --- |
| `out` | 与 `v` 相同 | 与 `v` 相同 | recurrent 输出 |
| `final_state` | 原位或无索引非原位时与 `initial_state` 同 shape/dtype；A2/A3 传入 `ssm_state_indices` 且 `inplace_final_state=False, output_final_state=True` 时严格要求 `[total_tokens,H_v,V/K,K/V]`（逐 token 写回） | 原生 API 保持与 `initial_state` 相同（FP32/BF16）；上游 `fla_npu.adapters.recurrent_kda` 非原位返回原生 FP32 | 原位模式与输入 alias；非原位模式为独立输出；`output_final_state=False` 时 Python 主入口不返回 state |

### 2.3 属性

| 名称 | 类型 | 默认值 | 取值范围 | 说明 |
| --- | --- | --- | --- | --- |
| `layout` | str | `BSND` | `{"BSND", "TND"}` | 输入布局 |
| `scale` | float? | Python 为 `K ** -0.5`；aclnn 由调用方传入 | 有限浮点数 | 乘到 query 上；NaN/Inf 在 host 侧拒绝 |
| `output_final_state` | bool | `false` | `{false, true}` | Python 主入口是否返回最终状态 |
| `inplace_final_state` | bool | `true` | `{false, true}` | 是否把最终状态写回 `initial_state` |
| `use_qk_l2norm_in_kernel` | bool | `false` | `{false, true}` | 是否在 kernel 内对 q/k 做 L2 normalize |
| `use_gate_in_kernel` | bool | `false` | `{false, true}` | 是否把 `g` 解释为 raw gate（采用数值稳定 softplus，避免极小负值下的 FP32 精度抵消） |
| `use_beta_sigmoid_in_kernel` | bool | `false` | `{false, true}` | 是否在 kernel 内计算 `sigmoid(beta)` |
| `allow_neg_eigval` | bool | `false` | `{false, true}` | beta sigmoid 后是否乘 2 |
| `safe_gate` | bool | `false` | `{false, true}` | raw gate 的 safe 分支 |
| `lower_bound` | float? | `-5.0` | 有限值且 `[-5,0)` when `safe_gate=True` | safe gate 下界；NaN/Inf/越界在 host 侧拒绝 |
| `state_v_first` | bool | `false` | `{false, true}` | true 为 `[state_capacity,H_v,V,K]`，false 为 `[state_capacity,H_v,K,V]` |

## 3. aclnn API

### 3.1 接口签名

```cpp
aclnnStatus aclnnRecurrentKdaGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key,
    const aclTensor *value,
    const aclTensor *gate,
    const aclTensor *beta,
    aclTensor *initialStateRef,
    const aclTensor *cuSeqlensOptional,
    const aclTensor *ssmStateIndicesOptional,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclTensor *numAcceptedTokensOptional,
    const char *layout,
    double scale,
    bool outputFinalState,
    bool inplaceFinalState,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool safeGate,
    double lowerBound,
    bool stateVFirst,
    const aclTensor *attnOut,
    const aclTensor *finalState,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnRecurrentKda(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

`GetWorkspaceSize` 完成参数校验、Q/K/V stride 判定、其余非 state tensor 连续化预处理和 executor
创建；第二段在传入 stream 上异步执行。满足约束的非连续 Q/K/V 与 state 均通过 `CreateView` 保留
shape、storage、stride 和 offset，kernel 按 tiling
中的真实 stride 直接访问。原位模式直接写回输入 view；非原位模式直接写入 `finalState` view。原位模式若调用者
另外传入独立的 `finalState` 输出，仅为该输出保留一次必要的 `ViewCopy`。`cuSeqlensOptional` 为空时，BSND
按 batch 行划分序列，TND 视为一条序列；提供时仅在 host 检查 rank/dtype，具体 offset 值由 device kernel 读取，
因而可在 ACLGraph capture/replay 中变化。首项必须为 0，offset 必须单调不减，末项不得超过输入 token capacity，
A2/A3、A5 和 A6 均按固定时间窗口处理每段序列，不再限制每段长度为 8。
输入、输出、workspace 和 executor 必须保持有效，直到 stream 完成。

### 3.2 调用示例

```cpp
// 按 2.1/2.2 的 shape、dtype 和 layout 创建输入/输出 aclTensor。
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
ACLNN_CHECK(aclnnRecurrentKdaGetWorkspaceSize(
    q, k, v, g, beta, state, cuSeqlens, ssmStateIndices,
    aLog, dtBias, numAcceptedTokens, "BSND", scale, true, true, true,
    true, true, false, false, -5.0, true, out, finalState,
    &workspaceSize, &executor));
void *workspace = nullptr;
if (workspaceSize != 0) {
    ACL_CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
}
ACLNN_CHECK(aclnnRecurrentKda(workspace, workspaceSize, executor, stream));
ACL_CHECK(aclrtSynchronizeStream(stream));
```

## 4. `fla_npu.ops.ascendc` API

### 4.1 接口签名

```python
recurrent_kda(q, k, v, g, beta, initial_state=None, *,
              cu_seqlens=None, ssm_state_indices=None, A_log=None,
              dt_bias=None, num_accepted_tokens=None, layout="BSND",
              scale=None, output_final_state=False,
              inplace_final_state=True,
              use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
              use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
              safe_gate=False, lower_bound=None, state_v_first=False,
              out=None)
```

稳定入口经 Stable-ABI 适配层调用 aclnn（纯 Python `ctypes` 直调保留为参考实现与回退），不依赖 legacy `torch.ops.npu` 注册。
Stable dispatcher 保持原有 23 参数默认入口 `fla_npu_stable::npu_recurrent_kda`（`out=None` 时走零额外开销的 23 参数快路径），并以附加重载 `fla_npu_stable::npu_recurrent_kda.out`（24 参数，`stream` 仍在末尾）支持预分配 `out` 缓冲区，不改变现有 ACLNN C ABI。
`initial_state` 必须显式传入非 `None` 张量。
签名保留 `initial_state=None` 默认值以保持调用形状兼容；省略该参数或显式传入 `None` 时，
原位和非原位模式均在 Python 层抛出 `RuntimeError`，消息为
`npu_recurrent_kda: initial_state must not be None`。
使用零初态时，由调用方创建与 `q` 同设备、符合 `state_v_first` 布局的零状态池，
容量须满足序列数和索引约束。显式传入的非连续 state view 由 kernel 按真实 stride 直接访问；满足第 7 节约束的 Q/K/V view
同样保留 storage offset 并直接读取，不满足时自动连续化。原位模式返回与输入相同 storage/stride
的 state。非原位模式直接读取输入状态池，保持其数值和版本计数不变；仅在
`output_final_state=True` 时分配并返回同 shape/dtype 的独立状态池。kernel 只写入实际处理的状态槽位，
未写入的输出槽位（包括空序列对应槽位）内容未定义，不保证复制输入池；调用方不得依赖这些值。
`inplace_final_state=False, output_final_state=False` 不分配状态输出池，也不写回状态，返回的最终状态为 `None`。

### 4.2 调用示例

```python
import torch
from fla_npu.ops.ascendc import recurrent_kda

B, T, H, H_v, K, V = 2, 2, 2, 4, 128, 128
q = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn(B, T, H_v, V, device="npu", dtype=torch.bfloat16)
g = torch.randn(B, T, H_v, K, device="npu", dtype=torch.float32)
beta = torch.randn(B, T, H_v, device="npu", dtype=torch.float32)
A_log = torch.randn(H_v, device="npu", dtype=torch.float32)
state = torch.zeros(B, H_v, V, K, device="npu", dtype=torch.float32)
cu_seqlens = torch.arange(B + 1, device="npu", dtype=torch.int32) * T

out, final_state = recurrent_kda(
    q, k, v, g, beta, state, cu_seqlens=cu_seqlens,
    A_log=A_log, layout="BSND",
    output_final_state=True, use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True, state_v_first=True)
torch.npu.synchronize()
```

## 5. Ascend C `<<<>>>` 直调

`blockDim`、workspace 和序列化 tiling data 必须来自同一组 host tiling 结果。kernel 是函数模板，调用时必须显式给出 `KERNEL_MODE`；该模板参数无法从 GM 地址推导。以下为 A5 V-first 通用模式的实例：

```cpp
#include "recurrent_kda_tiling_key.h"

recurrent_kda<RKDA_TPL_V_FIRST><<<blockDim, nullptr, stream>>>(
    q, k, v, g, beta, initialState, cuSeqlens, ssmStateIndices,
    aLog, dtBias, numAcceptedTokens, out, initialStateOut, finalState, workspace, tiling);
```

该实例的 State/gate/beta dtype 编译定义也必须与输入一致。host 通过 `GET_TPL_TILING_KEY(KERNEL_MODE)` 编码模板选择，不能将编码后的 key 直接当作模板参数。模式对应关系如下：

| `KERNEL_MODE` | 适用平台/路径 | host 选择条件 |
| --- | --- | --- |
| `RKDA_TPL_COMPAT` (0) | A2/A3 | 非 A5、非 A6 |
| `RKDA_TPL_V_FIRST` (1) | A5/A6 V-first 通用 | `state_v_first=true`，不满足常用融合条件 |
| `RKDA_TPL_K_FIRST` (2) | A5/A6 K-first 通用 | `state_v_first=false`，不满足常用融合条件 |
| `RKDA_TPL_V_FIRST_FUSED` (3) | A5/A6 V-first 常用融合 | `state_v_first=true`，满足常用融合条件 |
| `RKDA_TPL_K_FIRST_FUSED` (4) | A5/A6 K-first 常用融合 | `state_v_first=false`，满足常用融合条件 |

常用融合条件为 norm、raw gate、dt_bias、beta sigmoid 同时开启，且 `allow_neg_eigval=false`、
`safe_gate=false`；A5 由 host 的 `a5VfFlags` 决定，A6 直接按上述属性组合判定。
A5/A6 的 V=128/V=256 共用上述四种模式，FP32/BF16 State 使用各自的 dtype 编译实例。
A6 的 V=256 在 arch92 engine 内按 128 切片串行处理。

直调通路只作为 route/诊断入口；公开 Python 和 aclnn API 负责完整参数校验。直调通路按连续物理地址或 tiling data 中的 Q/K/V/state stride 解释 GM 地址；非连续直调必须使用
与实际 view shape、stride 和首地址匹配的 host tiling 结果。

## 6. legacy `torch.ops.npu` 通路

`torch.ops.npu.npu_recurrent_kda` 不属于当前支持范围，也不提供兼容性保证。请使用
`fla_npu.ops.ascendc` 的稳定入口或 aclnn API。

## 7. 允许输入范围、已真机覆盖矩阵与已知限制

### 7.1 允许输入范围与平台覆盖状态

| 维度 | 允许输入范围（Host/Tiling 契约） | A2（`ascend910b` / 910B3）真机已验证规格 | A3（`ascend910_93`）状态 | A5/A6 平台隔离 |
| --- | --- | --- | --- | --- |
| `q/k/v/out` dtype | A2/A3: `BF16` / `FP16` / `FP32`（四者一致） | 覆盖全部三种 dtype（`BF16` / `FP16` / `FP32`） | 仅编译验证（`.run` 与 54 个 kernel 对象），真机待验 | 保持仅 `BF16`，未改动 `arch35/arch92` |
| `g/beta` dtype | `FP32` / `BF16` / `FP16` | 覆盖 `FP32` / `BF16` / `FP16` 组合 | 仅编译验证，真机待验 | 保持原契约 |
| `initial_state` dtype | `FP32` / `BF16` | 原生 API 覆盖 `FP32` / `BF16`；上游 adapter 非原位返回原生 `FP32` | 仅编译验证，真机待验 | 保持原契约 |
| `(K, V)` 维度 | A2/A3: `1 <= K <= 128`, `1 <= V <= 256` | 已真机覆盖 `(7,7)`, `(8,8)`, `(9,9)`, `(16,16)`, `(32,24)`, `(60,60)`, `(60,100)`, `(60,160)`, `(64,64)`, `(100,100)`, `(128,128)`, `(128,256)` | 仅编译验证，真机待验 | 保持仅 `(128,128)` 与 `(128,256)` |
| 布局与模式 | `BSND` / `TND`、`cu_seqlens`、1D/2D `ssm_state_indices`、`num_accepted_tokens`、K-first/V-first、原位/非原位/无状态输出、预分配 `out` | 上游 45/45 Recurrent 用例（`FLA_CI_ENV=0`）、原有 10/10 回归及 `test_npu_recurrent_kda_a2a3.py` 边界/精度/兼容性回归全量通过 | 仅编译验证，真机待验 | A5/A6 tiling/kernel 逻辑保持隔离 |

### 7.2 边界校验与已知限制

- `q/k/v/out` 在 A2/A3 支持 BF16/FP16/FP32（四者 dtype 须一致）；A5/A6 当前仅支持 BF16。
- `K/V` 在 A2/A3 支持 `1 <= K <= 128` 且 `1 <= V <= 256`；A5/A6 当前仅支持 `K=128,V=128` 或 `K=128,V=256`。
- A2/A3 非原位无索引 varlen 空序列按位透传对应 `initial_state` 至 `final_state`；带 `ssm_state_indices` 的空序列仍不读取 `ssm_state_indices/num_accepted_tokens`，也不修改状态池。
- A2/A3 传入 `ssm_state_indices` 且 `inplace_final_state=False, output_final_state=True` 时，启用逐 token 状态输出，host 侧（ACLNN / InferShape / Tiling / Stable）严格校验 `final_state` 形状为 `[total_tokens,H_v,V/K,K/V]` 且位于 storage 合法范围内；容量不足或形状不匹配在 host 侧直接以 `ACLNN_ERR_PARAM_INVALID (161002)` 拒绝。
- Dense 2D `ssm_state_indices` 在需要逐 token 写回状态池的模式（`inplace_final_state=True` 或非逐 token 输出模式）下，host 侧严格校验行宽 `dim1 >= T`；在 A2/A3 `separate`（逐 token 输出）或 `output_final_state=False, inplace_final_state=False` 模式下，仅读取初始槽位，允许行宽 `< T`。device 侧每次读取索引与写回状态前均保留防御性边界检查。
- `out` 缓冲区在 Stable 与 ACLNN host 侧均执行字节区间重叠校验，禁止与 `initial_state`、`final_state` 或任意输入张量内存重叠（包括完全别名、部分重叠与非零 offset 重叠），允许同一底层 storage 的不重叠切片。
- `scale` 与 `safe_gate=True` 时的 `lower_bound` 均须为有限浮点数（`lower_bound` 须满足 `-5.0 <= lower_bound < 0.0`），NaN/Inf 在 host 侧拒绝。
- 上游兼容适配器 `fla_npu.adapters.recurrent_kda` 对齐上游 `fused_recurrent_kda` 契约：非原位且输入状态池非 FP32（如 BF16）时，直接以无损 FP32 初始状态进入 AscendC 计算并返回原生 FP32 `final_state`，不先落盘 BF16 再转回 FP32，且保持调用方输入状态池逐位不变；原生 `fla_npu.ops.ascendc.npu_recurrent_kda` 保持与 `initial_state` 一致的返回状态 dtype 契约。
- Python/aclnn 入口支持符合 stride 约束的非连续 Q/K/V 与 `initial_state`。
- Q/K/V 直接访问要求 feature stride=1、head/token 区间不重叠、stride 为正；BSND `B>1` 时
  `batchStride == T * tokenStride`。已验证的 feature-gap、zero-stride、batch-gap view 由 ACLNN
  回退连续化；token/head 置换或正 stride 重叠 descriptor 返回参数错误。
- 未传 `ssm_state_indices` 时 `state_capacity=seq_num`；传入后容量可大于序列数，所有有效 slot 必须位于 `[0,state_capacity)`。
- `ssm_state_indices` 支持 packed `[T]` 和 speculative `[seq_num,max_step]`；活跃序列不得共享正在写入的 state slot。
- 空序列不读取 `ssm_state_indices/num_accepted_tokens`，也不读写 state pool。
- `cu_seqlens` 可选；为空时 BSND 按 batch 行划分，TND 视为一条序列。提供时首项必须为 0，offset
  必须单调不减，末项为有效 token 数且不得超过输入
  token capacity；相邻差值为序列长度。这些值约束由 device kernel 检查，host 只检查 shape/dtype。
- 末项小于 capacity 时，kernel 仅处理有效前缀并逐行跳过零长度序列；padding tail 输出不作保证。
- state 支持 V-first 与 K-first，支持 FP32/BF16，以及原位/非原位 final state。
- 非连续 state 仅允许 slot/head 外层维存在间隔，最后两维必须为行主序稠密矩阵，且外层地址区间不得重叠。
- A2/A3 支持超过 8 token 的 dense/varlen 序列，内部以最多 8 token 的窗口顺序递推；
  A5 的 V=128/V=256 路径均支持长序列，内部以最多 4 token 的窗口顺序递推；
  A6（`ascend960dt`）的 V=128/V=256 按 token 直接递推，不限制每段长度。Token 容量和元数据宽度
  须能由现有 uint32 tiling 字段表示，地址计算使用 64 位并保留容量校验。
- 仅支持 `layout="BSND"` 和 `layout="TND"`。ACLNN `layout=nullptr` 返回
  `161002`（`ACLNN_ERR_PARAM_INVALID`）。
- `use_gate_in_kernel=false` 时 `A_log/dt_bias/safe_gate` 必须为空或 false。

## 8. 异常与返回码

| 条件 | 返回码/异常 |
| --- | --- |
| workspaceSize 或 executor 为空 | `ACLNN_ERR_PARAM_NULLPTR` |
| 必选 tensor 为空 | `ACLNN_ERR_PARAM_NULLPTR` |
| rank/shape/dtype/layout 或属性组合非法 | `ACLNN_ERR_PARAM_INVALID` |
| 内部 tensor 创建或 L0 调用失败 | `ACLNN_ERR_INNER_NULLPTR` |
| Python 输入不是 NPU tensor 或 runtime/op_api 未加载 | `RuntimeError` |

参数错误由 Python wrapper 与 aclnn `GetWorkspaceSize` 按各自接口约束返回。
