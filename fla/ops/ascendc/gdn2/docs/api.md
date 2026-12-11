# GDN2 chunk 前向接口契约

本文件正文记录当前实现。验收清单扩展依据见 [前向目标与接口差异](full_chunk_contract_proposal.md)。

状态（2026-12-10）：接口目标以本文件和验收清单前向扩展稿为准。A3 已完成扩展规格的
30 组 CPU FP64 混合容差诊断、5 组边界/GVA 诊断和 3 组旧路径 reset 诊断；固定 FLA 双标杆
CT 0.6.1 L1 目前覆盖 2 组配置的 `attn_out`/`final_state`，共 4 项通过。完整扩展矩阵的 CT、
最新代码对原 27 个模型 case 的精度和性能回归、A2/A5 实机验证及正式 ATK 验收仍未完成。
此前 A3 31 例/341 项 CT L1 是历史代表矩阵结果，不能替代上述新增范围的验收。
最新逐项结果见 [validation.md](validation.md)。A5 旧版本 27 例性能结果仅作为优化背景，
不能代表本次扩展代码在 A5 上的表现。精度设备判定按用户确认使用 CT 0.6.1 L1 双标杆，
混合容差只作开发诊断。

## 1. 入口与实现范围

算子实现位于 `fla/ops/ascendc/gdn2/`。公开入口为
`fla_npu.ops.ascendc.npu_chunk_gdn2_fwd`，通过 Python wrapper、C++ Stable schema/run 调用
CANN aclnn；不增加 ctypes 适配。不改变既有 KDA ABI。

目标平台：A2/Ascend910B、A3/Ascend910_93、A5/Ascend950。
目标为组合路径与融合路径按能力及工作量分派；两路都必须执行 GDN2 数学。
融合路径不保证只有一次物理 launch，辅助连续化、转置、回写纳入整链成本。

当前公开签名：

```python
npu_chunk_gdn2_fwd(
    q, k, v, g, b_gate, w_gate, scale=None, chunk_size=64, *,
    layout="BSND", initial_state=None, output_final_state=False,
    cu_seqlens=None, chunk_indices=None,
    safe_gate=False, lower_bound=None, use_gate_in_kernel=False,
    A_log=None, dt_bias=None, disable_recompute=False,
    return_intermediate_states=False, state_v_first=False,
    epsilon=1e-6, use_qk_l2norm_in_kernel=False, use_exp2=True,
    q_hat_out=None, k_hat_out=None, q_rstd_out=None, k_rstd_out=None,
    cu_seqlens_cpu=None,
)
```

按用户确认删除 beta、use_beta_sigmoid_in_kernel、allow_neg_eigval、beta_eff_out。
Q/K 归一化四个 caller-provided 保存输出沿用 KDA 形式，支持路径须在设计中明确。
仅前向；不注册 backward、不实现独立 recurrent/decode 接口或 CP 通信。

## 2. 输入

K/V 独立取 32、48、64、128 或 256，chunk_size 只允许 64。q/k/v 使用同一种
BF16、FP16 或 FP32 dtype。新增规格的实现与验证状态见 [扩展验证记录](validation.md)。
`scale=None` 取逻辑 `K**-0.5`，显式传 0 保留为 0。
沿 KDA 支持关系计划保留 `HV>=HK>0`、`HV%HK=0`、HK/HV≤128，
value head hv 对应 q/k head `hv//(HV/HK)`。这一分组扩展相对 FLA 原始同 head
GDN2 需独立验证，不能用 FLA 同 head case 代表其通过。

| layout | q/k | v |
| --- | --- | --- |
| BSND | `[B,S,HK,K]` | `[B,S,HV,V]` |
| BNSD | `[B,HK,S,K]` | `[B,HV,S,V]` |
| TND | `[T,HK,K]` | `[T,HV,V]` |
| NTD | `[HK,T,K]` | `[HV,T,V]` |

gate 输入仅由 cu_seqlens 是否传入解释，公开不增加 gate_layout：

| cu_seqlens | g/b_gate | w_gate |
| --- | --- | --- |
| None | `[B,S,HV,K]`，BSND | `[B,S,HV,V]`，BSND |
| 传入 | `[T,HV,K]`，TND | `[T,HV,V]`，TND |

rank-3 qkv 无 cu 时 B=1、S=T，gate 仍为 rank-4 BSND。
rank-4 qkv 有 cu 时沿 KDA 要求 B=1、S=T，为 packed 容器，不支持 B>1 padding 映射。
Host 接受 g/b_gate/w_gate 各自为 FP16、BF16 或 FP32。进入 kernel 前分别提升为 FP32，
符合序列优先直读条件的 FP32 输入可直接使用。

定长输入的序列维必须大于零。传入 cu 时允许 token 容量为零。输入非连续时沿 KDA 逐 tensor
连续化，公开不新增 stride 参数；
连续化保留各自逻辑布局，不将 BNSD/NTD 自动解释成 sequence-major。
不声明任意重叠或异常 stride 的支持。

## 3. 序列、状态和 chunk

cu_seqlens 为非递减累计 token 边界，至少两个元素，首元素 0，末元素不超过 token 容量 T。
逻辑序列数
`Nseq=len(cu)-1`。无 cu 时 Nseq=B，rank-3 qkv 视为单序列。
chunk_indices 使用 canonical `(sequence_id, local_chunk_id)` 顺序，与 cu 配套；
无 cu 时不允许单独传入 chunk_indices。Python/Stable 形态沿用 host int64 数组转换。
可选 `cu_seqlens_cpu` 是与 cu_seqlens 同边界的一维 CPU int64 tensor。提供时，wrapper 使用它派生
Host cu 和缺省 chunk_indices，通过现有 Stable 元数据参数下传。设备镜像的一致性由调用方保证。

每条序列长度 Li 独立产生 ceil(Li/64) 个 chunk，不能将多序列拼接后用 ceil(T/64) 代替。
tail 只访问有效 token，状态传播在序列边界重新起始。

initial_state 为 FP32 `[Nseq,HV,K,V]`，state_v_first 时末两维为 `[V,K]`。
缺省使用零状态。final_state shape 与 initial_state 相同，dtype FP32。
CPU参考与当前产品两路均读取输入状态、单独写final_state；已测initial_state调用前后逐位相同，
公开第12槽保留调用方原对象，不执行原地状态更新。

重复边界的序列产生零个 chunk，final_state 为对应 h0，缺省 h0 时为零。
cu 末值之后的存储是无效尾区，通用 kernel 跳过尾区输入，并将对应的 token 输出置零。

## 4. 数学语义

b_gate 和 w_gate 为输入门值，不再执行 beta sigmoid 或倍乘。自然指数域的逐 token 递推为：

```text
Sd = exp(g_t)[:,None] * S_prev
delta = w_gate_t * v_t - (b_gate_t * k_t) @ Sd
S_next = Sd + k_t[:,None] * delta[None,:]
o_t = scale * q_t @ S_next
```

启用 Q/K L2Norm 时，先逐行计算 `x/sqrt(sum(x*x)+epsilon)`，epsilon 为正有限值。
实际归一化和 score 的 BF16/FP16 cast 点须在设计中对齐，CPU FP64 不模拟设备舍入。

use_gate_in_kernel=False：g 是逐 token、自然 log 域的衰减量，尚未做 chunk cumsum。
True：对 raw g 计算激活。令 `x=g+dt_bias`，按 HV/K 广播：

- safe_gate=False 且 lower_bound=None：`g_activated=-exp(A_log)*softplus(x)`。
- safe_gate=False 且显式传下界，或 safe_gate=True：`g_activated=lower_bound*sigmoid(a*x)`。
  有 A_log 时 `a=exp(A_log)`，否则 `a=1`。

dt_bias 缺省为 0，提供时沿 KDA 为扁平 FP32 `[HV*K]`。A_log 为 FP32 `[HV]`。
softplus 要求 A_log，bounded sigmoid 允许省略。
沿当前 KDA Host 行为，safe_gate=True 且启用 raw-g 时有效 lower_bound 必须在 `[-5,0)`。
2026-12-10 确认，省略或传 None 等价于显式传 `-5.0`，这也是扩展验收口径。
未启用 raw-g 时 safe_gate/A_log/dt_bias 不参与激活计算，不因此重新解释已激活的 g。

对一个 chunk，G 为激活后 g 的 chunk 内自然域 cumsum，构造严格下三角 L：

```text
L_ij = sum_d b_id*k_id*k_jd*exp(G_id-G_jd), j<i
A = (I+L)^(-1)
X = b_gate*k*exp(G); Y = w_gate*v
W = A@X; U = A@Y
QG = q*exp(G); KG = k*exp(G_last-G)
Aqk_ij = scale*sum_d q_id*k_jd*exp(G_id-G_jd), j<=i
v_new = U-W@H
o = scale*QG@H + Aqk@v_new
H_next = exp(G_last)[:,None]*H + KG.T@v_new
```

输出 Akk 指 A，不是求逆前的 L。b_gate 不进入 Aqk 或 KG。
use_exp2 的内部指数域以及公开 gk 域需按 KDA 两路核对一致；默认 True 使用 base-2 gk，
对应 `G/log(2)`。不能把自然 exp 和 exp2 系数重复使用。

## 5. 返回

保留 KDA 的十二槽策略：

```text
(attn_out, final_state, gk, Aqk, Akk,
 w, u, qg, kg, v_new, h, initial_state)
```

attn_out 对 rank-4 qkv 固定 `[B,S,HV,V]`，rank-3 为 `[T,HV,V]`。
gk/w/qg/kg 为 head-major `[B,HV,S,K]` 或 `[HV,T,K]`；u/v_new 对应 V 维。
Aqk/Akk 末维固定 64，尾块无效列填零。h 为 KDA chunk-major，状态末两维遵循 state_v_first。
output_final_state=False 时槽 2 为 None；disable_recompute=False 时 w/u/qg/kg/v_new 为 None，
且 use_gate_in_kernel=True 时 gk 为 None。h 在 disable_recompute 或 return_intermediate_states
为 True 时导出。initial_state 槽保留原 wrapper 追加输入的约定。
显式 `return_intermediate_states=True` 要求 `torch.inference_mode()` 且 `disable_recompute=False`。

输出 dtype：attn/Aqk/Akk/W/U/qg/kg/v_new/h 沿 qkv，gk/final_state 为 FP32。
caller-provided q_hat/k_hat 输出按 q/k head 布局保存，rstd 为 FP32；具体可用路径由设计声明。

## 6. 版本、误差和阶段状态

数学来源：FLA commit `b0de6fc886300ef99b019591cd67abca3f77527b`。
工程来源：本仓 KDA commit `67dc99d77381ba5940783626a5a1839ea74ea424`。
CPU 候选标杆位于 `tests/atk/chunk_gdn2_fwd/scripts/cpu_reference.py`，不作为 NPU fallback。
性能主 case 与用户确认的 A2/A3≥0.5×H200、A5≥1.0×H200 目标继续保留。

A3此前安装后Stable的31例/341项CT L1通过，见
[代表矩阵](evidence/stable_complete_representative_20261118.json)。A2/A5交叉构建通过；
完整属性矩阵、正式ATK、全部27个模型case和A2/A5实机验证仍未完成。


## 选路与状态行为

匹配旧模板的 BF16/FP16、D64/D128 使用现有融合与组合选路。组合能力要求 BF16 D128、
无空序列且有效长度等于容量。具备组合能力时，非默认 norm/epsilon/use_exp2、工作量达到 4096
或 A5 定长且 S 是 64 的倍数可走三算子。扩展 K/V、FP32、空序列、无效尾区，以及旧模板
不支持的 norm/epsilon/use_exp2 组合进入通用融合模板。
BF16 D64 带 cu 的调用也走通用融合，保留状态递推和输出乘加的 FP32 中间量。

融合与组合路径均读取输入状态并单独写 final_state。已测用例的 initial_state 调用前后
逐位相同，公开第12槽保留调用方原始对象；不承诺原地更新。证据见
[原组合检查](evidence/forward_summary_20261118.json)和
[安装后矩阵](evidence/stable_matrix_20261118.json)，均不是正式 ATK 验收。
