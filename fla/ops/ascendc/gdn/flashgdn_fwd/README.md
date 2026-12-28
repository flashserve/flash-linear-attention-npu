# FlashGdnFwd 算子说明

## 功能

`FlashGdnFwd` 在一个 FlashGdn 计算任务内完成门控、打分、状态递推和输出计算。所有合法模式均由自身的 Stream32 流水计算 `O` 和 `HT`；可选中间量在同一个 kernel 中产生，不调用其他 GDN 算子。

## 输入

- `q/k/v`：BF16，定长为四维，packed 为三维，最后一维固定为 128。
- `g/beta`：FP32 或 BF16，与 token/head 轴匹配，计算使用 FP32。
- `cu_seqlens`：packed 输入必选的 INT64 序列边界。
- `initial_state`：可选 FP32 或 BF16 `[N,Hv,128,128]` 初始状态。
- `a_log/dt_bias`：仅启用核内 gate 时提供，形状均为 `[Hv]`；`dt_bias` 可省略。

## 输出

- `O`：BF16，定长为 `[B,T,Hv,128]`，packed 为 `[T,Hv,128]`。
- `HT`：`[N,Hv,128,128]` 末状态，跟随初态 dtype，无初态时为 FP32。`output_final_state=False` 时不写回 HT。
- 扩展模式沿用三段式十元组返回契约，按参数返回 `g_cumsum`、`A`、`beta_eff`、`h`、
  `q_hat`、`k_hat`、`q_rstd` 和 `k_rstd`。

## 属性

- `scale`：有限 FP32 标量，省略时由 Python 入口补为 `128**-0.5`。
- `layout`：`BSND`、`BNSD`、`TND` 或 `NTD`，省略时沿用默认 layout。

## 支持范围

- `arch22`，对应 `ascend910b` 和 `ascend910_93`。
- Q/K/V/O 为 BF16，g/beta 为 FP32。
- `K=V=128`，`Hv` 是 `Hk` 的正整数倍。逻辑分块为 32、64 或 128，内部递推步长固定为 32。
- packed 输入使用 `TND/NTD` 和 `cu_seqlens`，定长输入使用 `BSND/BNSD`。

## 已知限制

- 当前实现面向 A2/A3 的 arch22 路径，其他 SoC 不在本算子支持范围内。
- layout、shape、dtype 和属性错误由 ACLNN/L2/tiling 统一返回结构化参数错误。

传入初态、非默认块长或启用扩展开关时，按[接口说明](docs/api.md)解包十个槽位。
`use_exp2=True` 在本架构报参数错误；`allow_neg_eigval` 要求同时开启 beta sigmoid。

示例和验证矩阵见 [docs/api.md](docs/api.md)、[docs/design.md](docs/design.md) 及 `tests/atk/flashgdn_fwd/`。
