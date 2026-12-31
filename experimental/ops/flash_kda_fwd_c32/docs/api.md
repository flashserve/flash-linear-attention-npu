# FlashKdaFwdC32：experimental C32 KDA完整前向接口契约

2026年12月7日。动态lower/cu与状态接口已在A2真实20/40验证，精度脚本与原始结果单独归档。A3本轮未编包或上板；历史attention-only的A3结果不作为本版本通过证据。

本文件描述本算子的公开Python及ACLNN契约；精度脚本与原始结果单独归档，不随本算子目录交付。

## 1. 命名与目录

用户已确认命名为 `flash_kda_fwd_c32`，各层统一使用以下名称：

| 层级 | 名称 / 位置 |
| --- | --- |
| 算子目录 / 构建名 | `experimental/ops/flash_kda_fwd_c32/` / `flash_kda_fwd_c32` |
| 对外算子名 / 公共CANN OpType | `FlashKdaFwdC32` |
| Python主要入口 | `fla_npu_experimental.flash_kda_fwd_c32` |
| 共用导入入口的便捷别名 | `fla_npu.ops.ascendc.flash_kda_fwd_c32`、`npu_flash_kda_fwd_c32`；由实验包导出机制提供，仍装载实验实现 |
| 实验dispatcher名称 | `npu_flash_kda_fwd_c32`；使用实验包当前选中的namespace |
| ACLNN第一段 | `aclnnFlashKdaFwdC32GetWorkspaceSize` |
| ACLNN第二段 | `aclnnFlashKdaFwdC32` |
| ACLNN公开头文件 | `op_host/op_api/aclnn_flash_kda_fwd_c32.h` |

`C32`表示本算子的固定分块语义，**不是一个客户可配置的参数**。名称不加入核数、性能倍率、H4/H8或A2/A3后缀：这些属于支持范围和内部调度，不成为客户的选路责任。

截至本次只读检查，指定main的 `experimental/ops` 只有 `fused_recurrent_rwkv8`，新名称没有与该目录现有算子冲突。上游快照为 `1f812bb7fff4df607f944f65ee50fb4d66d1f6fb`。这是命名依据，不是已在上游创建目录的声明。

## 2. 用户要求与首版能力边界

### 2.1 本次确定的硬约束

1. 新算子位于 `experimental/ops/`，使用实验包、实验vendor和实验launcher。
2. 仅支持A2/A3；不向A5/A6或其它架构分发。
3. query/key/value的head数必须相等，且 **H只能为4或8**；不支持GQA/GVA扩展。
4. **内部始终C32**，Python、dispatcher、ACLNN和公开OpDef属性均无 `chunk_size` / `chunkSize`。
5. **不得调用C64作为后备**。不支持的请求明确拒绝，或在后续完成独立验收后走同语义的C32后备。
6. 本轮不改旧 `chunk_kda_fwd` 的签名、默认路由、C64实现和原八项对象；新旧入口独立存在。

这里的“不接受C64”指不提供chunk64算法，不是禁止使用CPU FP64标杆。精度验收仍使用原CPU FP64参考和原mixed比较器。

### 2.2 首版按已有验证能力收口的范围

首版支持范围如下：

| 项目 | 首版契约 |
| --- | --- |
| 任务 | 完整KDA推理前向：含Prepare、state递推和最终attention输出 |
| batch / layout | `B=1`，公开layout先固定为 `BSND`；内部可将其视图变为TND |
| 通道 | `K=V=128` |
| q/k/v | BF16、ND、连续、同一NPU设备 |
| g/beta | FP32、ND、连续、同设备；传入未激活的raw值 |
| A_log / dt_bias | FP32、ND、连续、同设备；首版两者必须提供 |
| 初态 / 状态导出 | 可选FP32初态及末态，KV/VK；内部BF16递推，默认零初态、不导出 |
| 训练保存值 | 不导出，不提供反向支持 |
| scale / lower_bound / epsilon | scale/epsilon保持`128**-0.5`/`1e-6`；lower_bound实际执行有限值`[-5,0)` |
| norm / beta / gate | 核内Q/K L2 norm、beta sigmoid、safe gate；不接受预先激活后冒充raw输入 |
| T目标 | `1 <= T <= 131072`，不要求客户按32补齐；以T泛化最终验收的C32范围为迁移底座 |

状态接口dtype为FP32，内部保持现有BF16递推：初态舍入BF16，真实末态BF16快照上转FP32。它不承诺FP32主状态精度；历史辅助FP32末态strict失败仍单列。

本版本在A2真实20/40完成动态参数矩阵、原20项字节回归及原八项完整性能验证。A3、真实24/48与CANN9.2本轮未验证，默认保留已测20核策略。

### 2.3 变长范围与C64禁用的关系

- `cu_seqlens=None`：单序列定长；`[0,T]`为等价显式写法。
- 显式cu为Host INT64边界`[0,...,T]`，从0开始、以T结束、严格递增。`Nseq=len(cu)-1`，每段长度为正，最大Nseq为T。空段应由调用方compact，算子明确拒绝。
- 不限制段数、段长顺序或比例。原三段且`ceil(L0/32)+ceil(L1/32)<=ceil(L2/32)`保留原专用快路径；其它合法分段进入通用C32路径。
- 任意段的末块都处理真实尾长，不丢token，不跨序列递推。通用路径在一次MIX内依次执行各序列，复用dense尾块流水；不在Python逐段调用，不退C64。
- 通用路径增加每序列metadata帧与全gang轮次同步，大量短序列可能明显慢于专用快路径。原八项的性能数据不代表任意cu性能。

## 3. Python公开签名

为尽量保留此前调用方式，保留旧接口参数名称、前六个位置参数、keyword-only边界和12槽返回顺序；**唯一删除的分块选择参数是 `chunk_size`**。首版只接受的固定开关，在签名中用其合法值作默认值。

公开Python签名如下：

```python
from fla_npu_experimental import flash_kda_fwd_c32

def flash_kda_fwd_c32(
    q,
    k,
    v,
    g,
    beta,
    scale,
    *,
    layout="BSND",
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    chunk_indices=None,
    safe_gate=True,
    lower_bound=None,
    use_gate_in_kernel=True,
    A_log=None,
    dt_bias=None,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=False,
    epsilon=1e-6,
    use_qk_l2norm_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    use_exp2=True,
    q_hat_out=None,
    k_hat_out=None,
    q_rstd_out=None,
    k_rstd_out=None,
    beta_eff_out=None,
):
    ...
```

`npu_flash_kda_fwd_c32`若作为便捷别名导出，必须与此函数同签名、同返回、同验证，不能建立另一套默认策略。

本签名有意保留旧接口中的固定/暂不支持参数，使旧调用能逐项迁移且错误清楚。**保留参数不等于支持其非默认功能**；Python仅负责默认值解析、参数表示适配和路由；不合规取值统一由ACLNN校验并拒绝。

### 3.1 输入张量

令 `T` 为总token数、`H∈{4,8}`，无独立的H参数，从descriptor读取：

| Python名 | 必选性 | shape | dtype | 语义 |
| --- | --- | --- | --- | --- |
| q | 必选 | `[1,T,H,128]` | BF16 | raw query；算子内归一化 |
| k | 必选 | `[1,T,H,128]` | BF16 | raw key；算子内归一化 |
| v | 必选 | `[1,T,H,128]` | BF16 | raw value |
| g | 必选 | `[1,T,H,128]` | FP32 | safe gate的raw输入，不是prefix或已取exp的衰减 |
| beta | 必选 | `[1,T,H]` | FP32 | raw beta logit，算子内sigmoid |
| A_log | 必选；签名保留None便于报错 | `[H]` | FP32 | 每head的gate参数 |
| dt_bias | 首版必选；签名保留None便于报错 | `[H*128]` | FP32 | `dt_bias[h*128+d]`，逐K通道广播 |

可选初态与末态均使用`[Nseq,H,128,128]` FP32连续张量，其中Nseq由实际cu确定为`len(cu)-1`，无cu时为1。`state_v_first=False`解释为KV，True解释为VK。初态只读，末态独立分配；ACLNN直调要求末态指针与`output_final_state`一致，状态与数值IO/workspace不能重叠。状态导出不开放其它训练中间输出。

数据张量全部同一NPU、ND连续；不自动把CPU数据传到NPU，不接受隐式dtype转换，不自动把不连续数据复制后当作“单kernel性能”。后续若增加连续化适配，需在接口和完整性能口径中同时登记。

`A_log=None`或`dt_bias=None`首版明确报缺失。虽然旧通用C32分支曾有dt缺省补零语义，但当前A3快路径入口实际要求提供dt_bias；新算子先不把补零launch、缓存寿命和新属性组合隐藏进迁移。本设计将这一差异显式列入兼容表。

### 3.2 metadata

| 参数 | 默认 | 允许形式及约束 |
| --- | --- | --- |
| layout | `"BSND"` | 首版仅该值；rank4、B1 |
| cu_seqlens | None | Host整数列表/元组，或CPU连续rank1 INT64 Tensor；仅接受§2.3范围；不隐式D2H读取NPU metadata |
| chunk_indices | None | 如不传，内部由cu和固定32推导；如传，必须是Host整数序列/CPU rank1 INT64 Tensor，且逐项等于canonical顺序 |

canonical chunk_indices是展平的 `(seq_id, local_chunk_id)` 对，sequence-major，每段有 `ceil(length/32)` 个块。例：`cu=[0,32,64,160]`对应：

```text
[0,0, 1,0, 2,0, 2,1, 2,2]
```

cu必须从0开始、以T结束、严格递增、各项为可表示的INT64整数。首版不接受空段。`chunk_indices`没有cu时只接受None，不给定长虚构一个外部任务序。

metadata由Python表示为Host INT64 tensor descriptor并原样传ACLNN；ACLNN检查placement、dtype、rank、连续性及范围后，构造executor调用所需的 `aclIntArray`。合法性规则统一在ACLNN，不在Python重复实现。

### 3.3 标量、开关与当前合法值

| 参数 | Python默认 / 归一化 | 首版仅接受 | 不合规行为 |
| --- | --- | --- | --- |
| scale | 必传float | 转为FP32后等于 `float32(128**-0.5)` | 明确报错，不忽略，也不偷偷换C64 |
| safe_gate | True | True | False拒绝 |
| lower_bound | None归一为-5.0 | 有限值`[-5,0)` | 实际传入gate；FP32算术，0/正数/小于-5/非有限拒绝 |
| use_gate_in_kernel | True | True | False拒绝 |
| epsilon | 1e-6；None按旧习惯归一为1e-6 | 1e-6 | 其它值拒绝 |
| use_qk_l2norm_in_kernel | True | True | False拒绝 |
| use_beta_sigmoid_in_kernel | True | True | False拒绝 |
| allow_neg_eigval | False | False | True拒绝 |
| use_exp2 | True | True | False拒绝；这是继承的公开语义开关，内部等价natural-exp实现不要求所有指令都名为Exp2 |
| initial_state | None | None或FP32 `[Nseq,H,128,128]` | 只读；连续、同设备、独立范围，非None先舍入BF16 |
| output_final_state | False | True/False | True返回独立FP32末态，False返回None |
| disable_recompute | False | False | True拒绝，不提供反向保存值 |
| return_intermediate_states | False | False | True拒绝 |
| state_v_first | False | True/False | False为KV，True为VK，转换在kernel端点内完成 |
| q_hat_out / k_hat_out / q_rstd_out / k_rstd_out / beta_eff_out | None | 全部None | 任一非None拒绝，不写入其storage |

所有标量必须类型可接受且有限；不接受NaN/Inf代替scale/lower_bound/epsilon。bool参数按明确的bool契约验证，不把任意非空对象解释成True。

scale固定不是KDA数学要求，而是当前内核的已验数值能力。保留参数是为了让旧调用的缩放意图能被检查；本轮不新增任意scale计算。

### 3.4 返回值：保持旧12槽

```text
(
    attn_out, final_state, gk, Aqk, Akk,
    w, u, qg, kg, v_new, h, initial_state
)
```

| 索引 | 名称 | 首版实际值 |
| --- | --- | --- |
| 0 | attn_out | `[1,T,H,128]` BF16、ND连续，新分配输出 |
| 1 | final_state | 导出时为独立FP32 `[Nseq,H,128,128]`，否则None |
| 2 | gk | None |
| 3 | Aqk | None |
| 4 | Akk | None |
| 5 | w | None |
| 6 | u | None |
| 7 | qg | None |
| 8 | kg | None |
| 9 | v_new | None |
| 10 | h | None |
| 11 | initial_state | None；本推理接口不返回训练保存初态 |

中间量在kernel内部可能存在，但不是可访问的返回值。不能用临时workspace地址或1元素占位tensor冒充这些输出。

不修改q/k/v/g/beta/A_log/dt_bias，不与输入storage别名。Python没有额外的out参数。仅前向推理，不注册可训练的反向；ACLNN本身没有autograd标记；不在Python检查requires_grad，调用方负责遵守推理前向边界，不得将该接口当作可微训练算子。

## 4. Python调用示例

公开入口示例：

```python
# 独立实验环境：按experimental README先启用匹配的实验vendor；
# 需要时在初始化NPU前先导入实验包。
from fla_npu_experimental import flash_kda_fwd_c32

result = flash_kda_fwd_c32(
    q, k, v, g, beta, 128 ** -0.5,
    A_log=A_log,
    dt_bias=dt_bias,
)
attn_out = result[0]
assert len(result) == 12
assert all(x is None for x in result[1:])

# 原三段varlen；当T=8192时cu=(0,1024,3072,8192)。
var_result = flash_kda_fwd_c32(
    q, k, v, g, beta, 128 ** -0.5,
    A_log=A_log,
    dt_bias=dt_bias,
    cu_seqlens=(0, T // 8, 3 * T // 8, T),
)
```

旧调用中的 `chunk_size=32` **删除即可，不换成另一个参数**。传 `chunk_size=32/64` 都是未知keyword，应产生TypeError。原第七个位置参数若是32/64，也因keyword-only边界产生TypeError。

## 5. ACLNN完整两段式接口

### 5.1 第一段：GetWorkspaceSize

为与此前L2签名和可选槽位逐项对照，新ACLNN保留原参数顺序及可选tensor位置，删除 `chunkSize`，使用独立符号。**保留的非支持输入/输出必须为空或取固定合法值，不能只在Python拒绝而ACLNN直调接受。**

公开ACLNN声明如下：

```cpp
#include "aclnn/aclnn_base.h"

extern "C" {

aclnnStatus aclnnFlashKdaFwdC32GetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclTensor *initialStateOptional,
    const aclTensor *cuSeqlensOptional,
    const aclTensor *chunkIndicesOptional,
    const char *layout,
    double scale,
    bool safeGate,
    double lowerBound,
    bool useGateInKernel,
    bool stateVFirst,
    double epsilon,
    bool useQkL2normInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool useExp2,
    bool outputFinalState,
    bool disableRecompute,
    bool returnIntermediateStates,
    const aclTensor *attnOut,
    const aclTensor *finalStateOut,
    const aclTensor *gkOut,
    const aclTensor *aqkOut,
    const aclTensor *akkOut,
    const aclTensor *wOut,
    const aclTensor *uOut,
    const aclTensor *qgOut,
    const aclTensor *kgOut,
    const aclTensor *vNewOut,
    const aclTensor *hOut,
    const aclTensor *qHatOut,
    const aclTensor *kHatOut,
    const aclTensor *qRstdOut,
    const aclTensor *kRstdOut,
    const aclTensor *betaEffOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnFlashKdaFwdC32(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

}
```

使用 `const aclTensor *` 标注输出沿用原KDA L2 API风格：descriptor本身不修改，**其指向的device storage会被写入**。不因为const而把它误解成只读payload。导出可见性宏按实际CANN构建头文件接入，不在此假定某个宏由所有版本自动提供。

### 5.2 ACLNN输入、输出和属性约束

| ACLNN名 | 与Python的映射 / 首版要求 |
| --- | --- |
| q/k/v/g/beta | 与§3.1完全相同的公开BSND shape、dtype、设备和连续性 |
| aLogOptional | 对应A_log；虽沿旧形参名带Optional，首版非空且FP32 `[H]` |
| dtBiasOptional | 对应dt_bias；首版非空且FP32 `[H*128]` |
| initialStateOptional | nullptr表示零初态；非空时为同设备连续FP32 `[Nseq,H,128,128]`，只读，按stateVFirst解释KV/VK，装入时舍入BF16 |
| cuSeqlensOptional | nullptr或连续rank1 Host INT64 aclTensor，内容满足§2.3 |
| chunkIndicesOptional | nullptr时内部推导；非空时必须与固定32的canonical信息完全一致 |
| layout | 非空C字符串，首版只接受 `"BSND"` |
| scale / lowerBound / epsilon | 同§3.3；double用于ABI传参，内核只执行已验FP32口径；禁止静默丢弃不等价值 |
| safeGate / useGateInKernel / useQkL2normInKernel / useBetaSigmoidInKernel / useExp2 | 全部true |
| stateVFirst | false为KV，true为VK；同时作用于初态和末态 |
| allowNegEigval | 必须false |
| attnOut | 非空，BF16、ND连续、`[1,T,H,128]`，调用方分配device storage，与输入和workspace不重叠 |
| finalStateOut | outputFinalState=true时为调用方独立分配的同设备连续FP32 `[Nseq,H,128,128]`，否则必须nullptr |
| gkOut / aqkOut / akkOut / wOut / uOut / qgOut / kgOut / vNewOut / hOut | 全部nullptr |
| qHatOut / kHatOut / qRstdOut / kRstdOut / betaEffOut | 首版全部nullptr |
| workspaceSize / executor | 必须为有效Host输出指针 |

`outputFinalState`允许true/false，且必须与finalStateOut指针是否非空一致；`disableRecompute/returnIntermediateStates`必须为false。不支持的训练中间tensor输出必须为nullptr。请求和指针均由ACLNN检查，不能被适配层忽略。

本PR尚未发布：第一段改为42参数，cu/CI使用Host tensor descriptor而非aclIntArray，以保留dtype、rank、连续性、offset及真实placement供ACLNN检查。C直调方须使用本头文件重新编译；旧39参数调用不可混用。第二段四参数及Python公开签名不变。

### 5.3 第二段：Launch

- 第一段成功后获得所需workspace大小和executor，调用方在同设备分配足量workspace。
- 第二段传该executor、同设备stream和足量workspace；workspace与所有输入/输出不重叠。
- 对返回大小为0的情况按实际ACLNN协议处理；非零大小却传nullptr必须报错，不能把系统workspace漏算成0。
- 第二段在stream上异步提交；调用方在依赖其结果的Host操作前同步。张量、workspace、metadata对应的执行依赖必须活到实际执行完成，遵守所用CANN executor生命周期，不擅自假定跨调用或跨stream复用安全。
- 成功返回值为 `ACLNN_SUCCESS`；参数、平台、资源错误由第一段尽早拒绝，底层执行失败按实际ACLNN状态传播。

无论Python还是ACLNN直调，本算子都覆盖Prepare、递推和最终输出。workspace查询、shape读取和metadata组织不是把数学Prepare提前到计时外的理由。

## 6. Python、dispatcher与ACLNN如何一一对应

建议链路：

```text
fla_npu_experimental.flash_kda_fwd_c32
  → Python参数转发及Host metadata表示转换
  → 实验Stable dispatcher: npu_flash_kda_fwd_c32
  → aclnnFlashKdaFwdC32GetWorkspaceSize / aclnnFlashKdaFwdC32
  → 实验L2检查 + 同一份C32计划选择与共享tiling
  → 实验内部whole/tail family
  → 完整C32前向
```

与原Stable适配层一致，dispatcher可保留旧schema顺序，删掉 `int chunk_size`，返回前11槽；Python再补第12个None槽。`stream`是适配层内部参数，不向客户公开。

内部可将B1 BSND公开tensor变成TND视图，并构造必需的Host cu tensor；不能用“视图适配”名义在计时外执行norm、gate、inverse、Prepare或Finalize。所有算子参数检查统一放在ACLNN L2，在SDK缓存命中之前执行。Stable只构造真实descriptor、分配输出并转发请求；Python不重复shape/dtype/device/属性/metadata检查，也不隐式做D2H或连续化。列表/tuple仅转成CPU tensor表示，已有tensor原样传递。

### 不得复用旧C64分发器来偷渡后备

新L2不能把不支持的请求转给原 `aclnnChunkKdaFwdV2`，再靠chunk参数/环境变量决定实际算法。旧函数中存在C64组合和其它平台路径；新入口必须有自己的封闭选择边界。

若需要复用数学helper，在experimental中收拢私有实现；不让实验包运行依赖正式vendor的KDA符号。保留旧正式实现作为回退资产供开发核对，**不等于新客户入口可以静默退回旧C64**。

## 7. 数学语义与精度口径

本算子接收raw输入。以一个head解释理想实数KDA语义，K行、V列表示state，忽略为高效分块增加的中间量名称：

```text
qhat_t = FP32(q_t) / sqrt(sum(FP32(q_t)^2) + epsilon)
khat_t = FP32(k_t) / sqrt(sum(FP32(k_t)^2) + epsilon)
b_t    = sigmoid(FP32(beta_t))
ell_t[d] = lower_bound * sigmoid(exp(A_log[h]) * (g_t[d] + dt_bias[h,d]))

Sbar_t   = diag(exp(ell_t)) @ S_(t-1)
deltaV_t = b_t * (v_t - khat_t^T @ Sbar_t)
S_t      = Sbar_t + khat_t @ deltaV_t^T
o_t      = scale * qhat_t^T @ S_t
S_start  = 对应seq的initial_state；未提供时为0，每条seq独立装入
```

实际高性能C32把这些计算组织为M/Ccorr/Y、Cube内state递推和片上输出；矩阵输入、gamma和state存在既有BF16断点，Cube累加与部分Vector步骤为FP32。上述实数公式不是承诺逐token FP32或与C64逐位相同。

- `use_exp2=True`沿用此前接口的gate解释；内部可用自然log prefix及等价Exp计算，不得把同一raw gate多乘/少乘ln2。
- 不增加近似state收敛阈值、时间CP、summary后缀跳算或按seed选路；此次是现有自主快路径迁移，不混入暂停CP路线的近似变量。
- 原模型attention仍按原CPU FP64/case508 mixed参数验收；NRMSE是诊断指标，不是拿来替换原mixed阈值的新标准。
- q/k/v BF16输入并不表示矩阵累加为BF16，也不表示最终结果无精度取舍。精度声明限定为已验的attention输出及支持属性范围。
- 数据有限性与极端值范围继承原标杆/用例；未对任意NaN/Inf数据定义额外的数值保证，不以Host遍历读取所有NPU数据作为常规校验。

## 8. 边界与错误行为

| 条件 | Python行为 | ACLNN行为 |
| --- | --- | --- |
| 传chunk_size keyword或额外第7个位置参数 | TypeError | ABI根本无此参数，不存在C64选择 |
| H不是4/8，或q/k/v head不一致 | 参数错误 | `ACLNN_ERR_PARAM_INVALID` |
| 不属于A2/A3，或资源/架构不兼容 | 明确平台错误 | 参数/平台错误，绝不改投A5/C64 |
| B≠1、K/V≠128、layout不支持 | 参数/能力错误 | `ACLNN_ERR_PARAM_INVALID` |
| T=0、负维、T>131072 | 首版明确拒绝 | `ACLNN_ERR_PARAM_INVALID` |
| T或段长不被32整除，但属于已验尾块范围 | C32尾块处理 | 同样C32尾块处理，不能只在Python补齐 |
| cu越界、起止不符、乱序、非整数 | 参数错误 | `ACLNN_ERR_PARAM_INVALID` |
| 其它合法但未支持的cu结构 | 明确“不支持的C32序列组织” | `ACLNN_ERR_PARAM_INVALID`并附具体约束，不能悄悄退C64 |
| g/beta dtype或shape错误、非ND/非连续、设备不一致 | 类型/参数错误 | `ACLNN_ERR_PARAM_INVALID` |
| 缺少必需tensor/Host输出指针 | 缺失参数错误 | `ACLNN_ERR_PARAM_NULLPTR` |
| 状态shape/dtype/设备/范围或导出指针与开关不符 | ACLNN参数错误，launch前拒绝 | 同样拒绝，不忽略输出 |
| 训练中间输出或非固定属性被请求 | 能力错误，launch前拒绝 | 同样拒绝，不忽略输出 |
| SDK/backend/package缺失、实际kernel不可用 | 明确装载/执行错误 | 传播实际CANN错误，不能伪造成功 |

Python不作算子参数校验。可表示的请求统一交给ACLNN，其参数错误通过Stable执行框架传播；未知keyword、参数个数或无法表示的Python对象仍由Python/dispatcher绑定机制报错，装载错误仍由运行时报告。上述表中“Python行为”的参数/能力错误均指ACLNN错误的传播，不代表独立的Python预检。

所有不支持请求都必须由ACLNN独立拒绝，包括非法H、平台、dtype/shape/device、cu/CI、状态descriptor或指针/开关组合，以及训练输出槽和recompute开关。Host metadata必须在确认Host placement、INT64、rank1、连续及真实storage范围后才读取；NPU metadata不得隐式D2H。

## 9. 与此前Python接口的兼容差异

| 项目 | 原chunk_kda_fwd | 新flash_kda_fwd_c32 |
| --- | --- | --- |
| 入口 | 正式包原名称 | 独立experimental名称 |
| q/k/v/g/beta/scale | 前6位置参数 | 名称与顺序保留 |
| chunk_size | 公开32/64选择 | 删除，内部固定32 |
| 返回顺序 | 固定12槽 | 保留12槽，attention与可选末态；其余None |
| 默认safe_gate/use_gate/norm/beta sigmoid | 通用接口默认False | 新专用接口默认True；显式False拒绝 |
| H/平台 | 原通用范围及平台分发 | 仅H4/H8、A2/A3 |
| layout/batch | 通用多layout及部分batch能力 | 首版BSND/B1 |
| scale/gate属性 | 某些原路径允许其它值 | 首版固定已验口径，显式校验 |
| dt_bias=None | 原通用C32语义曾补零；当前A3快路入口实际要求非空 | 首版统一明确要求非空，避免隐式补零计算 |
| 不支持native的合法请求 | 当前旧入口某些场景可能走C64组合 | 新入口不允许C64；只接受已验C32范围 |
| state/训练输出 | 原通用接口可提供部分功能 | 支持可选FP32初末态及KV/VK布局，内部BF16递推；训练中间输出仍拒绝 |

这是新专用算子，不宣称替换旧通用函数的全部能力。旧客户只在满足新契约时迁移；不能仅把旧函数名替换后认为任何属性都可照旧使用。

## 10. 实验包、平台与后续核数泛化

按指定main的experimental框架组织：

```text
experimental/ops/flash_kda_fwd_c32/
  CMakeLists.txt
  README.md
  docs/api.md                    # 本契约最终归档位置
  docs/design.md
  op_host/
    op_api/aclnn_flash_kda_fwd_c32.h/.cpp
    ...InferShape / shared tiling / OpDef...
  op_kernel/
    ...私有whole/tail family及公共数学helper...
  ...实验adapter与手动验证资产...
```

- 实验Python包为 `fla_npu_experimental`，dispatcher/vendor/launcher保持实验身份；共用Python导入别名不代表加载正式算子。
- 基础实验vendor沿用框架的 `fla_npu_experimental_transformer`。不覆盖正式wheel/OPP，不修改原C64符号。
- 公开CANN OpType、内部family名和ACLNN导出符号都检查冲突；若正式树已有 `KdaC32H4DenseShort` 等内部名，迁入实验时要改为实验私有唯一身份，不能因Python新命名就认为底层已隔离。
- 实验依赖闭合在experimental树内；可使用仓库构建允许的通用基础设施，但不在runtime调用正式KDA算子或私自依赖其未打包helper路径。
- 只注册A2/A3兼容配置（当前相应构建族为ascend910b/ascend910_93）；同时依据实际平台信息和已验资源检查，不靠字符串“Ascend910”宽匹配放行所有产品。
- 当前20/40是既有实现要求，不成为Python/ACLNN的公开参数。后续按已经整理的实际AIC/AIV与H/T方案，在Host内部选择20/40或24/48；新核数不改变本接口、不新增客户配比参数。
- 若某设备资源不足以运行已验计划，先明确拒绝/使用已验C32方案；不得用“接受A2/A3”掩盖常驻资源不足，也不默认所有24/48设备自动获得新性能。

## 11. 迁移与发布前验收清单

本轮按接口确认→原标杆绑定→设计→实现→测试推进，保留现有八项和T底座；下述结果须分别绑定实际证据。

1. **接口一致性**：Python签名、别名、dispatcher、ACLNN声明/实现、OpDef、InferShape和共享tiling逐参数核对；所有公开层无chunk选择，未知chunk keyword不能被kwargs吞掉。
2. **能力闭合**：Python和ACLNN直调分别验证H4/H8、A2/A3、固定标量、可选初末态/两布局、合法cu、尾块和unsupported拒绝；直接绕过Python不能进入C64或其它平台。
3. **完整迁移身份**：原八项所选数学、实际对象与输入/CPU收据冻结；若改名/包装导致codegen变化，在同机做旧/新控制，不用新名字声称对象与旧版相同。
4. **T完整性**：继承C32 whole/tail范围；8K、原16K/128K、短于流水深度、32边界两侧和各seq尾块均保留。通用C32控制处理其它正长度分段，非法边界与空段明确拒绝。
5. **精度**：原八项及继承T矩阵按原CPU FP64/mixed比较whole/head/seq首尾、NF=0，检查output/workspace canary与重复调用。状态布局、BF16递推快照和真实recurrent接续独立验收；原FP32主状态strict误差只作辅助诊断，不声明FP32主状态精度。
6. **完整性能**：A2/A3各自同机对完整C64作基准测量；使用C64只是测试对照，不能出现在新算子的实际调用窗口中。C64每call有序P/H/F先sum再median；C32记录未过滤全部任务、tail/适配开销、wall/setup/workspace，不跨平台拼倍率。
7. **实际装载**：证明加载的是实验wheel/launcher/vendor和新ACLNN符号；同进程与正式C64并存且不冲突。新算子调用期没有正规C64Prepare/H/Finalize等附加数学task。
8. **回退与恢复**：旧正式八项、独立环境与未采用候选保留；实验版本失败不破坏旧包。未完成性能或精度门禁时不提升新版本。

本契约已用于S3迁移实施；实现、实际包、设备精度/性能分别以对应交付回执为准，不能仅根据本API文档认定通过。

## 12. 核对来源

### 上游目录与框架

- [用户指定experimental/ops目录](https://github.com/flashserve/flash-linear-attention-npu/tree/1f812bb7fff4df607f944f65ee50fb4d66d1f6fb/experimental/ops)
- [该main快照的experimental说明](https://github.com/flashserve/flash-linear-attention-npu/blob/1f812bb7fff4df607f944f65ee50fb4d66d1f6fb/experimental/README.md)：独立打包、装载、目录发现和Python入口规则。
- [RWKV8接口参考](https://github.com/flashserve/flash-linear-attention-npu/blob/1f812bb7fff4df607f944f65ee50fb4d66d1f6fb/experimental/ops/fused_recurrent_rwkv8/docs/api.md)及[两段式ACLNN声明](https://github.com/flashserve/flash-linear-attention-npu/blob/1f812bb7fff4df607f944f65ee50fb4d66d1f6fb/experimental/ops/fused_recurrent_rwkv8/op_host/op_api/aclnn_fused_recurrent_rwkv8.h)。本算子复用框架方式，不复用RWKV8的数学/shape契约。

### 实现与参考来源

- [公开ACLNN头文件](../op_host/op_api/aclnn_flash_kda_fwd_c32.h)
- [Host契约与资源校验](../op_host/flash_kda_fwd_c32_contract.h)

Torch默认公开格式0及2/30/47的公开连续格式采用无padding存储。Stable通过元数据dispatcher查询实际物理格式并原样构造descriptor；ACLNN检查格式、dtype、shape、stride、storage offset和设备，拒绝私有格式（例如29/FRACTAL_NZ）。通过检查后，L0只在executor自有view中规范化为ND，保持调用方元数据和数据不变；不进行format cast或隐式复制。

本算子只注册推理前向，没有autograd/backward实现；`requires_grad`是PyTorch元数据，不属于ACL tensor契约，不在Python另设拦截。可选末态用于推理接续，不代表支持训练或训练中间状态。

### 两段句柄与workspace约定

`executor`是不透明且只供本算子第二段使用的一次性准备结果。workspace实际分配及传入字节数均须至少为第一段返回的大小，
与全部输入/输出范围不相交，并处于同一NPU device。workspace参数校验失败时该准备结果未消费，调用方可更正后重试；
成功提交后句柄消费，须重新准备下一次调用。不可跨算子使用、调用SDK内部成员/通用执行器接口或在成功提交后再次复用。
这些约定不增加公开参数或核数控制；源码实现用每次调用独立的准备记录适配SDK cache-wrap协议。
