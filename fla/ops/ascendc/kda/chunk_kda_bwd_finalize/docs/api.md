# ChunkKdaBwdFinalize 输出约定

沿用现有 Python/ACLNN 签名及七个返回值顺序 `(dq, dk, dv, db, dg, dA, dbias)`。
输入 shape、可选属性和数学语义不变；参数 dtype 支持范围见下文。

`output_layout` 在 A2/A3/A5/A6 统一控制 dq/dk/dv/dg/db；db 省略末尾 D 维。
A6 沿用 A5 的属性、shape 和 dtype 契约；当前为源码实现，设备验证状态见
[validation.md](validation.md)。

| output_layout | dq/dk/dv/dg | db |
| --- | --- | --- |
| BNSD | [B,H,T,D] | [B,H,T] |
| BSND | [B,T,H,D] | [B,T,H] |
| NTD | [H,T,D] | [H,T] |
| TND | [T,H,D] | [T,H] |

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


## 输出约束

- 输出张量不支持非连续（带 stride/offset），调用方需保证输出连续。
