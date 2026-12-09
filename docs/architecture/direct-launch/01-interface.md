# KDA / GDN 大融合直调：接口定义

> 实施状态：完整 SDK 为设计提案。现有代码可构建四算子所需的独立 stage launcher，并已在 A2/A5 做最小设备诊断；`launch_backend`、完整 C SDK、Stable direct bridge、有界 workspace 和完整 GVA 尚未实现。不能据此认定 #675—#678 已解决或已通过验收。

适用需求：[KDA 正向 #675](https://github.com/flashserve/flash-linear-attention-npu/issues/675)、[KDA 反向 #676](https://github.com/flashserve/flash-linear-attention-npu/issues/676)、[GDN 正向 #677](https://github.com/flashserve/flash-linear-attention-npu/issues/677)、[GDN 反向 #678](https://github.com/flashserve/flash-linear-attention-npu/issues/678)。

本文为待实现的接口方案，先定义调用契约；[修改方案与详细设计](02-design.md)随后展开实现。源码依据固定为 `main@da487f99bcdcc73a65ffb61773eb45d41d2a91c2`（2026-12-07），不把 issue 的 open 状态解释为代码中完全没有相关能力。

## 1. 对外接口先定下来

### 1.1 Python：原四个函数保持原型，新增后端选择接口

```python
from fla_npu.ops import ascendc

# 新增接口，返回 context manager；有效值为 "aclnn" / "direct"。
with ascendc.launch_backend("direct"):
    result = ascendc.chunk_kda_fwd(...)
    # 同一上下文也适用于其余三个函数。
```

`launch_backend(name: str = "aclnn") -> ContextManager[None]` 的规则：

| 项目 | 契约 |
| --- | --- |
| 默认值 | `aclnn`，维持当前执行路径 |
| `direct` | Python 参数整理 → Stable ABI → 专用 launcher → Ascend C `<<<>>>`；实际调用中不能再落回 ACLNN 执行器 |
| 生效范围 | 当前执行上下文，使用 `ContextVar`，支持嵌套并在退出时恢复；不得使用全局可变开关 |
| 不支持的配置 | 调用前明确报错，不能静默改算法、改 dtype 或回退 ACLNN |
| 加载时机 | direct 库首次使用时延迟加载；普通导入不要求额外扩展已存在 |
| 执行方式 | 向当前 device 的 current stream 异步提交，不在函数内同步 |
| 自动求导 | 原低层 fwd/bwd 函数仍为显式算子；已有模型的 autograd 连接逻辑复用原约定，不承诺新增自动求导注册 |
| 图捕获 | 先在捕获外准备 plan、常量和缓冲；捕获时固定后端与 shape，捕获结束后切换上下文不改变已捕获图 |

这样能从 issue 指定的 `fla_npu.ops.ascendc` 入口验收，也能在相同输入上切换两种执行路径。后端选择解决调用方式，KDA 反向的 `implementation` 继续表达该算子既有的平台实现选择，不能混成同一参数。

### 1.2 四个完整 Python 签名

下列签名来自上述固定版本的 `_stable.py`，作为兼容基线；本次不在四个函数上增加 `backend` 参数。

**#675：KDA 正向。**

```python
def chunk_kda_fwd(
    q, k, v, g, beta, scale, chunk_size=64, *,
    layout="BSND", initial_state=None,
    output_final_state=False, cu_seqlens=None, chunk_indices=None,
    safe_gate=False, lower_bound=None, use_gate_in_kernel=False,
    A_log=None, dt_bias=None, disable_recompute=False,
    return_intermediate_states=False, state_v_first=False,
    epsilon=1e-6, use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    use_exp2=True, q_hat_out=None, k_hat_out=None,
    q_rstd_out=None, k_rstd_out=None, beta_eff_out=None,
): ...
```

固定返回 12 槽：

```text
(attn_out, final_state, gk, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state)
```

**#676：KDA 反向。**

```python
def chunk_kda_bwd(
    q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h, d_o,
    scale, *, raw_g=None, A_log=None, dt_bias=None,
    initial_state=None, dht=None, cu_seqlens=None, chunk_indices=None,
    chunk_size=64, safe_gate=True, lower_bound=-5.0,
    use_gate_in_kernel=True, disable_recompute=True, use_exp2=True,
    state_v_first=False, implementation="auto",
    q_rstd=None, k_rstd=None, layout="BNSD",
    use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    beta_eff=None,
): ...
```

固定返回 8 槽：

```text
(dq, dk, dv, db, dg, dh0, dA, dbias)
```

**#677：GDN 正向。**

```python
def chunk_gated_delta_rule_fwd(
    q, k, v, g, beta, *, initial_state=None,
    output_final_state=False, chunk_size=64,
    cu_seqlens=None, chunk_indices=None, scale=None, use_exp2=False,
    use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    disable_recompute=True, return_intermediate_states=False,
    state_v_first=False, a_log=None, dt_bias=None, layout="BNSD",
): ...
```

固定返回 10 槽：

```text
(o, final_state, g_cumsum, A, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd)
```

**#678：GDN 反向。**

```python
def chunk_gated_delta_rule_bwd(
    q, k, v, g, beta, A, d_o, scale, *,
    chunk_size=64, cu_seqlens=None, chunk_indices=None,
    initial_state=None, dht=None, q_rstd=None, k_rstd=None,
    beta_raw=None, use_exp2=False, use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False, return_intermediate_states=False,
    state_v_first=False, a_log=None, dt_bias=None, layout="BNSD",
): ...
```

固定返回 8 槽：

```text
(dq, dk, dv, d_beta, d_g, dh0, d_a_log, d_dt_bias)
```

带 `npu_` 前缀的现有别名与无前缀入口应使用相同参数整理和后端选择。GDN 反向最后两个返回槽保留为 `None`。

### 1.3 已实现的内部 C stage 接口

```c
#include "fla/ops/ascendc/common/direct_launch/stage_api.h"
int FlaDirectLaunchStage(const FlaDirectStage* stage);
```

调用方显式提供 `block_dim`、编译 key、原 device 顺序的参数数组、设备 workspace、
设备 tiling 和 stream；库不分配、不复制、不同步。返回 0 表示 envelope/key 检查通过且
启动表达式已返回，1 表示 envelope 不合法，2 表示该库未编译所给 key；该原型没有
单独传回 CANN enqueue 状态，调用方还须检查运行时错误及 stream/event 完成状态。
完整十项参数顺序见 [stage 接口说明](../../../fla/ops/ascendc/common/direct_launch/README.md)。
这是依赖可信 Host tiling 的内部边界，不是下面的完整 SDK；原 KDA backward fused
stage 的部分梯度固定 FP32，不能直接使用公开 A5 V2 的 BF16 输出存储。

### 1.4 C/C++ SDK 提案：plan + 四个显式 launcher

完整、可独立包含的声明见 [api-proposal.h](api-proposal.h)。这是一份接口草案，尚无对应实现。

```cpp
FlaStatus FlaCreateDirectPlan(
    const FlaOptions* options, const void* tensor_bundle,
    const FlaSequenceMetadata* sequences, FlaDirectPlan** plan);

FlaStatus FlaGetDirectPlanInfo(const FlaDirectPlan* plan, FlaPlanInfo* info);
FlaStatus FlaPrepareDirectPlan(
    const FlaDirectPlan* plan, FlaBuffer constants, FlaStream stream);

FlaStatus FlaLaunchKdaFwd(const FlaDirectPlan*, const FlaKdaFwdTensors*,
                        FlaBuffer constants, FlaBuffer workspace, FlaStream);
FlaStatus FlaLaunchKdaBwd(const FlaDirectPlan*, const FlaKdaBwdTensors*,
                        FlaBuffer constants, FlaBuffer workspace, FlaStream);
FlaStatus FlaLaunchGdnFwd(const FlaDirectPlan*, const FlaGdnFwdTensors*,
                        FlaBuffer constants, FlaBuffer workspace, FlaStream);
FlaStatus FlaLaunchGdnBwd(const FlaDirectPlan*, const FlaGdnBwdTensors*,
                        FlaBuffer constants, FlaBuffer workspace, FlaStream);

const char* FlaGetDirectLastError(void);
void FlaDestroyDirectPlan(FlaDirectPlan* plan);
```

| 对象 / 阶段 | 输入、输出与所有权 |
| --- | --- |
| `FlaTensor` | 逻辑首元素的 device 地址、可访问字节数、rank、dtype、shape、以元素计的 stride、device；`storage_offset` 已吸收进地址 |
| 可选 Tensor | descriptor 指针为 `nullptr` 表示不提供，不能用未分配的占位 Tensor 冒充 |
| `FlaOptions` | 显式填入已解析的默认属性；`struct_size`、`abi_version` 和预留字段检查用于阻止混用不同 ABI |
| tensor bundle | 四种 bundle 均带 `struct_size`，必须先核对大小再读取具体字段；reserved 清零；当前 device 与所有 tensor descriptor 的 device 必须相同 |
| `CreatePlan` | 根据 `op` 解释对应的四种 bundle；复制 descriptor、属性与 Host INT64 元数据，只规划和查询平台，不分配 NPU Tensor 或启动计算 |
| `PlanInfo` | 返回常量区、scratch、对齐要求、临时显存峰值上界和 launch 数；全部容量为字节 |
| `PreparePlan` | 把 plan 的元数据、tiling 上传到调用方提供的常量区，异步执行，图捕获前完成 |
| `Launch*` | 使用调用方提供的输出和 scratch；metadata 必须与 plan 一致，允许 tensor 地址变化；不同 op 的 plan 不可混用 |
| 输出 | 除文档注明的 Python 透传别名外，预分配、连续、同设备、彼此与输入不重叠；Python 默认分配新存储 |
| plan 生命周期 | Host 元数据复制后原数组可释放；plan、常量、输入输出与 scratch 保留到异步执行结束；图持有相应对象直到图销毁 |
| 并发 | immutable plan 和已准备常量可复用；每个并发执行使用独立 scratch，跨 stream 的 Prepare/Launch 由 event 建立依赖 |
| 同步 | launcher 不隐式同步；返回成功只表示校验和提交成功，异步设备错误在调用方同步处报告 |

创建 plan 后修改原始 cu_seqlens 不会改变 plan。变长内容发生变化必须重建 plan；不能仅按长度缓存。CPU descriptor 的拷贝不延长 tensor storage 生命周期，调用方仍须持有 storage。

## 2. 张量的 shape、dtype 与数学含义

### 2.1 全局符号和输入布局

`B` 为物理 batch；`T` 为每个物理 batch 的 token 维；`HK/HV` 为 QK/V 头数；`R=HV/HK`；`K=V=128`；`C=64`；`Nseq` 为逻辑序列数；`Nc=Σseq ceil(Lseq/C)` 为总有效 chunk 数。定长时 `Nseq=B`。

| 场景 | Q/K | V | 必要元数据 |
| --- | --- | --- | --- |
| BNSD 定长 | `[B,HK,T,128]` | `[B,HV,T,128]` | 无 |
| BSND 定长 | `[B,T,HK,128]` | `[B,T,HV,128]` | 无 |
| KDA NTD 变长 | `[HK,T,128]` | `[HV,T,128]` | cu_seqlens；chunk_indices 可推导 |
| KDA TND 变长 | `[T,HK,128]` | `[T,HV,128]` | 同上 |
| KDA rank-4 变长 | 上述 BNSD/BSND，`B=1` | 同左 | 同上 |
| GDN 变长 | 始终 rank-4，物理 `B=1` | 同左 | 同上；`NTD/TND` 是 rank-4 布局别名 |

GDN 的 `NTD/TND` 不能套用 KDA 的 rank-3 解释。Q/K/V 均为 BF16；`HK>0`，`HV%HK=0`，`1≤R≤16`。本次 direct 必须覆盖四个 issue 的这组公共规格；其余现有规格仍由默认 ACLNN 路径承接。

Q/K 的源头映射固定为 `hk = hv // R`，每组连续的 R 个 V 头共享一个 Q/K 头，不能使用 `hv % HK`。

### 2.2 四类调用的数据约定

| 参数 / 输出 | KDA 正向 | KDA 反向 | GDN 正向 | GDN 反向 |
| --- | --- | --- | --- | --- |
| `g` / `raw_g` | `g` 随输入布局，头数 HV，带 K 维，BF16/FP32 | `raw_g` 固定 token-major `[B,T,HV,128]` 或 `[T,HV,128]`，BF16/FP32 | `g` 固定 `[B,T,HV]`，逐 token 对数衰减，BF16/FP32 | `g` 固定 `[B,T,HV]`，传前向的 `g_cumsum`，BF16/FP32 |
| `beta` | 随输入布局，头数 HV，不带 K 维，BF16/FP32 | 固定 token-major `[B,T,HV]` / `[T,HV]`，BF16/FP32 | 固定 `[B,T,HV]`，BF16/FP32 | 同前向，传有效 beta；若启用 sigmoid 反向，另传 `beta_raw` |
| `gk` | FP32，固定 head-major，HV 头；累计 gate | 保存模式必传；重算模式传 None，由 raw_g 恢复 | 不适用 | 不适用 |
| `Aqk/Akk` | BF16，固定 `[B,HV,T,64]` / `[HV,T,64]` | 两项必传，与同次前向一致 | 不适用 | 不适用 |
| `A` | 不适用 | 不适用 | BF16 `[B,HV,T,64]` | 必传，同一次前向输出 |
| `w/u/qg/kg/v_new` | BF16，固定 head-major，HV 头，末维 128 | `w/qg/kg/v_new` 保存时必传，重算时为 None | 内部 compute 数据，不增加公开返回槽 | 内部重算，不要求调用方传入 |
| `h` | BF16，dense `[B,ceil(T/64),HV,128,128]`，packed `[Nc,HV,128,128]` | 保存时必传，重算时为 None | dense 同左；packed `[1,Nc,HV,128,128]` | 当前总接口内部重算 |
| `attn_out/o` | BF16，固定 BSND / packed TND | 上游 `d_o` 固定 token-major BF16 | BF16，固定 `[B,T,HV,128]` | `d_o` 同前向输出布局、BF16 |
| `dq/dk/dv` | — | 随公开 layout；dq/dk 为 HK 头，dv 为 HV 头；BF16 | — | 同左 |
| `db/dg` | — | 固定 token-major，分别跟随 beta/raw_g dtype | — | 固定 `[B,T,HV]`，分别跟随 beta/g dtype |

KDA 正向的 `g` 是未累计 gate 或 gate logits；旧直调样例的输入 `gk` 是已累计值，两者不能同名替换。`gk` 的具体对数底转换由沿用的 gate 算法定义，尤其当前 key-wise 状态扫描使用 log2 缓存；调用方不自行再次除以 ln(2)。

GDN 反向的 `g` 是前向的块内累计缓存。`d_g` 仍按现有 Finalize 的 reverse-cumsum 约定，对应累计前逐 token gate 的梯度；不能把它改为对输入缓存独立元素的梯度。启用 `use_exp2` 时沿用相应链式系数，不额外手工乘除 ln(2)。

### 2.3 norm / sigmoid / gate 的配套规则

| 项目 | 确定的接口行为 |
| --- | --- |
| Q/K L2Norm | `hat=x*rsqrt(sum(x²)+epsilon)`，写出时转 BF16；rstd 保持 FP32，头数 HK；反向传 hats/rstd，不再次归一化 |
| KDA norm 保存值 | 五个 `*_out` 是调用方提供的额外出口，不增加 12 槽返回长度；hats/rstd 固定 head-major |
| GDN norm 保存值 | 正向十元组中导出；hats 跟随 Q/K 输入布局，rstd 始终 `[B,HK,T]` |
| beta sigmoid | 普通 sigmoid 或 `2*sigmoid`；后者必须同时打开 `allow_neg_eigval`。反向的原始 beta 与有效 beta 不能混用 |
| KDA gate 激活 | `use_gate_in_kernel=True` 时使用 `A_log`；safe gate 为 `lower_bound*sigmoid(exp(A_log)*(raw_g+dt_bias))`，沿用原计算 dtype 与顺序 |
| KDA 参数 | `A_log=[HV]` FP32，`dt_bias` 连续 `HV*128` 个 FP32 元素；反向输出 dA/dbias 为 FP32，与原输入 shape 约定一致 |
| GDN gate 参数 | 按当前稳定 Python 入口：`use_gate_in_kernel=False`、`a_log=None`、`dt_bias=None`。ACLNN 内部已有更多能力不自动扩大本次 Python 支持域 |
| 不同开关 | 必须在 plan 中冻结，不能为了共用 kernel 偷换默认值；GDN 默认自然指数，KDA 默认 exp2 |

KDA 反向第一版延续 `safe_gate=True`、`use_gate_in_kernel=True`、`use_exp2=True`、`state_v_first=False` 和 `-5≤lower_bound<0`。A5 的 beta sigmoid 反向目前预留，仍要求 `beta_eff=None`、两个 sigmoid 选项为 False；A2/A3 的既有支持可以复用。`implementation="legacy"` 在 direct 后端显式拒绝，`auto/optimized` 按 capability 选择直接 kernel，不调用 legacy 扩展。

GDN 反向当前 Python 签名中的 `allow_neg_eigval` 没有下传，`a_log/dt_bias` 也是预留项；不能因为签名存在就声明其数学功能已实现。direct V1 明确要求 `allow_neg_eigval=False`、`a_log=None`、`dt_bias=None`；`return_intermediate_states` 按既有兼容行为接受但不增加返回值。若需 `2*sigmoid` 的 GDN 训练闭环，应先补齐两个后端同一链式导数并单独回归，不在本次包装中静默消费该开关。

### 2.4 输出保留、None 与别名

| 算子 | 规则 |
| --- | --- |
| KDA 正向 | chunk64 的 Aqk/Akk 保留；`disable_recompute=True` 导出 w/u/qg/kg/v_new，并保留 h；`return_intermediate_states=True` 可单独要求 h；gk 槽遵循 gate/保存开关的既有策略；最后一槽是原 initial_state 对象 |
| GDN 正向 | `disable_recompute=True` 导出 g_cumsum/A；核内 norm 时同时导出 hats/rstd；关闭 norm 时 hats 是输入别名、rstd 为 None；`disable_recompute=False` 时这六项为 None |
| GDN 其余输出 | final_state / beta_eff / h 分别受 output_final_state / sigmoid / return_intermediate_states 控制，独立于 disable_recompute |
| KDA 反向 | `disable_recompute=True` 读保存缓存；False 时六项 gk/w/qg/kg/v_new/h 均为 None，由重算恢复；不能混传半套缓存 |
| GDN 反向 | initial_state 存在才返回 dh0；仅有 dht 而无 initial_state 时 dh0 仍为 None；最后两槽固定 None |

KDA 文档把 initial_state 描述为就地更新，而当前 wrapper 能直接确认的是“尾槽透传原对象”；V2 调度还使用独立状态结果。这两点不能仅凭返回别名等同。实施前须对各路径做前后内容快照，按既有路径的真实 mutation 行为建回归；本方案不额外增加一次回写来解释该尾槽。KDA 反向当前不支持 initial_state/dht/dh0，本次不顺带增加；前向非零初态不能冒充已支持的 KDA 训练闭环。

GDN 前向可使用 BF16/FP32 初态；末状态沿用初态 dtype，无初态为 FP32。当前 GDN 反向 state IO 为 BF16。训练闭环按 BF16 状态验证，不能把 FP32 末状态无损直连 BF16 反向当作既有契约。状态末两维由 `state_v_first` 决定，K/V 都为 128 时也必须按数据含义转换，不能只凭 shape 相等省略。

## 3. 变长、边界和异常

### 3.1 变长元数据

Python 接收整数列表或 CPU INT64 Tensor；捕获热路径不从 NPU Tensor `.cpu()` / `.tolist()`。底层 plan 只接收 Host INT64 数组。

1. `cu[0]=0`、`cu[-1]=T`，非递减；rank-4 packed 的 B=1。
2. `chunk_indices` 为 `(seq_id, local_chunk_id)` 的展平序列，按 seq/chunk 升序；缺省时由 plan 推导。
3. `chunk_offsets[0]=0`，`chunk_offsets[s+1]=chunk_offsets[s]+ceil((cu[s+1]-cu[s])/64)`。
4. chunk 的起点 `t0=cu[s]+64*c`，有效行数 `min(64,cu[s+1]-t0)`；不能跨逻辑序列补满。
5. 空逻辑序列不生成 chunk；保留序列编号和 state 槽，不允许压缩后丢失状态映射。

例：`cu=[0,64,64,130]`，`chunk_indices=[0,0,2,0,2,1]`，总 chunk 数为 3。最后一个 chunk 的有效行数是 2。空序列的前向末状态等于初态；无初态时为零。GDN 反向对应的 dh0 等于 dht，缺省 dht 时为零。

本方案要求 direct 支持 tail 和 packed 空逻辑序列。总 T=0 不纳入四个 issue 的必须场景：direct V1 在任何设备提交前明确拒绝；默认 ACLNN 入口原有的零 shape 行为单独保持。后续扩展空总输入不应依靠 launcher 误启动一个空 grid。

### 3.2 错误行为

| 错误 | Python | C 接口 |
| --- | --- | --- |
| dtype、shape、head ratio、stride、cu/ci 非法或 optional 配对缺失 | 与既有校验兼容的 ValueError/RuntimeError，带参数名与实际值 | `FLA_INVALID_ARGUMENT` |
| SoC、开关或 direct V1 范围不支持 | RuntimeError，说明具体 capability | `FLA_UNSUPPORTED` |
| 常量或 scratch 不足 / 未按 plan 对齐 | RuntimeError，报告需要与实际字节数 | `FLA_BUFFER_TOO_SMALL` |
| plan op、版本、struct_size 或 bundle 不匹配 | RuntimeError | `FLA_ABI_MISMATCH` / `FLA_INVALID_ARGUMENT` |
| CANN enqueue 失败 | RuntimeError，保留底层错误码到诊断文本 | `FLA_RUNTIME_ERROR` |

所有尺寸、字节数、offset 运算先做有符号非负检查与 uint64 溢出检查，再形成地址；不能先乘法溢出再比较。direct 原始输出要求独立存储，拒绝 alias；默认 ACLNN 已有的非连续/重叠输出处理不通过这个新 C 接口冒充支持。

## 4. 支持目标与当前实现的差距

| 项目 | 本次交付目标 | 源码基线现状 |
| --- | --- | --- |
| SoC | A2/A3 的 arch22、A5 的 arch35；各平台分别验证 | 主线有相应实现；A6 源码接入状态单独记录，本次不声明 A6 通过 |
| QKV / gate | QKV BF16；g/beta 各自 BF16/FP32，覆盖四种组合 | 旧 KDA 直调只收 FP32 gk/beta，不能直接满足 |
| GVA | 四个算子均支持整数 R=1…16 | KDA 反向总接口目前等头数；必须改校验、索引和梯度归约 |
| GDN 反向 GVA | arch22/arch35 均验证 R=1…16 | API 文档写 A2/A3 为 1…4、A5 为 1…16；当前 L2 guard 已放到 16，须核对各子 kernel 并统一文档与实测 |
| chunk / K / V | 64 / 128 / 128 | 其它公开规格不作为本次 direct 验收范围 |
| 布局 | BNSD/BSND，及上述各自的 packed 语义 | KDA 旧直调仅 dense BNSD |
| 性能 | 同输入同功能，direct 不劣于 Python 基线 | 未实测，不以去掉 ACLNN 推导性能必然提升 |
| 内存 | 按详设同时报告绝对临时峰值、适配层新增峰值与总 live 峰值 | 旧样例完整序列 scratch 在长序列上远超 200M |

本接口定义的 R=1…16 是计划完成后的目标，不是对当前二进制的支持声明。新 GVA 域必须先补齐 Python/ACLNN 的公共数学路径，再与 direct 共用，防止“直接入口通过，Python 验收入口不支持”。

## 5. 固定版本的接口证据

- [四个 Python 包装函数及默认参数](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1406)
- [KDA 正向 API、返回策略与布局](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/kda/chunk_kda_fwd/docs/api.md)
- [KDA 反向 API 与平台限制](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/kda/chunk_kda_bwd/docs/api.md)
- [GDN 正向 API、十元组与状态规则](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/README.md)
- [GDN 反向 API、八元组与 GVA 文档](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd/docs/api.md)
- [GDN 反向 L2 实际校验与调度](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd/op_host/op_api/aclnn_chunk_gated_delta_rule_bwd.cpp)
