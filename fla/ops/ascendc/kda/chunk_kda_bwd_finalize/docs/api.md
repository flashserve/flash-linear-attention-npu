# ChunkKdaBwdFinalize 输出约定

沿用现有 Python/ACLNN 签名及七个返回值顺序 `(dq, dk, dv, db, dg, dA, dbias)`。
独立接口的输入与输出头数、可选属性和 dtype 约束见下文。

`output_layout` 在 A2/A3/A5/A6 统一控制 dq/dk/dv/dg/db，db 省略末尾 D 维。
独立接口的 q/k 输入采用 head-major，头数为 HK。v 和逐 value-head 的中间量输入按 HV。

| output_layout | dq/dk | dv/dg | db |
| --- | --- | --- | --- |
| BNSD | [B,HK,T,K] | [B,HV,T,D] | [B,HV,T] |
| BSND | [B,T,HK,K] | [B,T,HV,D] | [B,T,HV] |
| NTD | [HK,T,K] | [HV,T,D] | [HV,T] |
| TND | [T,HK,K] | [T,HV,D] | [T,HV] |

Python 不传 output_layout 时，rank-4 输入默认 BNSD，rank-3 默认 NTD。
输出 dtype：dq/dk/dv 为 BF16，db 跟随 beta，dg 跟随 raw_g，dA/dbias 固定 FP32。
dA/dbias 不受 output_layout 控制。非法布局、rank 或输出 shape 在 Host 拒绝。

相对 #962，小接口的 db/dg 不再固定 token-major。直接使用该接口的调用方必须
按 output_layout 接收输出；旧反向总接口客户仍保持原有布局处理。

## Gate parameter dtype contract

On A2/A3 and A5/A6 direct Finalize, raw_g and beta independently accept BF16 or
FP32 (four combinations); dg/db follow their respective input dtypes.
A_log/dt_bias and their gradients are always FP32.
This is an intentional gradient dtype change; layouts and return ordering stay
unchanged. In sigmoid mode beta is the saved FP32 beta_eff, not the original
projection; this input restriction remains. q/k/v and their gradients are BF16.

FP32 gate math and parameter-gradient partials are retained. BF16 inputs are
converted on-chip in Stage11; dg/db are converted on writeback as needed.
Stage12 reduces and writes dA/dbias in FP32.
No GM cast intermediate is allocated for Finalize. L0 and public ACLNN both
require gradient descriptors to match their respective inputs. The total
recompute branch retains its own FP32 conversions and passes original inputs
to Finalize. A5 legacy keeps its existing dt_bias restrictions and implementation.

## 独立 Finalize 的平台支持

| 平台 | GVA 比例 R=HV/HK | 融合 beta sigmoid 反向 |
| --- | --- | --- |
| A2 / A3 | 1–16 的整数 | 支持，beta 为前向保存的 FP32 beta_eff |
| A5 | 1–16 的整数 | 支持，beta 为前向保存的 FP32 beta_eff |
| A6（DAV_9201） | 1 | `use_beta_sigmoid_in_kernel=False`，`allow_neg_eigval=False` |

所有平台要求 Q/K 头数相同且为正，K=V=128，chunk_size=64。上表的 D=128。
dq_raw 按 HV 保存为 FP32，q_rstd/k_rstd 按 HK 成对提供，参数梯度按 HV 归约。
现有总反向接口要求 Q/K/V 等头数。设备验证范围见 [validation.md](validation.md)。

Q/K contributions are summed in FP32 in ascending value-head order before
optional q/k norm backward and final BF16 conversion. Gate gradients consume
individual value-head contributions. No floating atomic accumulation or full
Q/K repeat is used. A2/A3 use keys 101/102 for R=1 and key 103 for R>1.
A5 uses keys 1–4 with its 192-byte raw tiling ABI.
