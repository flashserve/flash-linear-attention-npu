# FlashGdnFwd 算子说明

## 功能

`FlashGdnFwd` 将 GDN 前向的打分、状态递推和输出计算融合为一次调用，返回输出 `O` 和 FP32 末状态 `HT`。

## 输入

- `q/k/v`：BF16，定长为四维，packed 为三维，最后一维固定为 128。
- `g/beta`：FP32，与 token/head 轴匹配。
- `cu_seqlens`：packed 输入必选的 INT64 序列边界。
- `initial_state`：可选 FP32 `[N,Hv,128,128]` 初始状态。

## 输出

- `O`：BF16，定长为 `[B,T,Hv,128]`，packed 为 `[T,Hv,128]`。
- `HT`：FP32 `[N,Hv,128,128]` 末状态。
- 扩展模式沿用三段式十元组返回契约，按参数返回 `g_cumsum`、`A`、`beta_eff`、`h`、
  `q_hat`、`k_hat`、`q_rstd` 和 `k_rstd`。

## 属性

- `scale`：有限 FP32 标量，省略时由 Python 入口补为 `128**-0.5`。
- `layout`：`BSND`、`BNSD`、`TND` 或 `NTD`，省略时沿用默认 layout。

## 支持范围

- `arch22`，对应 `ascend910b` 和 `ascend910_93`。
- Q/K/V/O 为 BF16，g/beta 为 FP32。
- `K=V=128`，`Hv` 是 `Hk` 的正整数倍，chunk size 固定为 32。
- packed 输入使用 `TND/NTD` 和 `cu_seqlens`，定长输入使用 `BSND/BNSD`。

## 已知限制

- 当前实现面向 A2/A3 的 arch22 路径，其他 SoC 不在本算子支持范围内。
- layout、shape、dtype 和属性错误由 ACLNN/L2/tiling 统一返回结构化参数错误。

Python 入口对齐 A2/A3 三段式扩展参数。Q/K L2Norm、beta sigmoid、gate-in-kernel、
`allow_neg_eigval`、`stateVFirst` 和中间状态输出均可通过扩展参数请求。默认固定模式使用
Stream32 融合流水，扩展模式使用三段式兼容执行路径。

示例和验证矩阵见 [docs/api.md](docs/api.md)、[docs/design.md](docs/design.md) 及 `tests/atk/flashgdn_fwd/`。
