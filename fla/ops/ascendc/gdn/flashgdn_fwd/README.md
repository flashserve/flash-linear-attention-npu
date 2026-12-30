# FlashGdnFwd 算子说明

## 功能

`FlashGdnFwd` 在一个 FlashGdn 计算任务内完成门控、打分、状态递推和输出计算。所有合法模式均由自身的 Stream32 流水计算 `O` 和 `HT`；可选中间量在同一个 kernel 中产生，不调用其他 GDN 算子。

## 输入

- `q/k/v`：BF16，定长为四维，变长为三维或保留首维 1 的四维，最后一维固定为 128。
- `g/beta`：FP32 或 BF16，与 token/head 轴匹配，计算使用 FP32。
- `cu_seqlens`：packed 输入必选的 INT64 序列边界。
- `chunk_indices` 为可选的变长块索引，省略时根据序列边界自动生成。
- `initial_state`：可选 FP32 或 BF16 `[N,Hv,128,128]` 初始状态。
- `a_log/dt_bias`：仅启用核内 gate 时提供，形状均为 `[Hv]`，每个可用 FP32、BF16 或 FP16；`dt_bias` 可省略。

## 输出

- `O`：BF16，定长为 `[B,T,Hv,128]`，变长为 `[T,Hv,128]` 或 `[1,T,Hv,128]`，与输入维数一致。
- `HT`：`[N,Hv,128,128]` 末状态，跟随初态 dtype，无初态时为 FP32。`output_final_state=False` 时不写回 HT。
- 固定返回十元组，未请求项为 `None`，其余八项为 `g_cumsum`、`A`、`beta_eff`、`h`、
  `q_hat`、`k_hat`、`q_rstd` 和 `k_rstd`。

## 属性

- `scale`：有限 FP32 标量，省略时由 Python 入口补为 `128**-0.5`。
- `layout`：`BSND`、`BNSD`、`TND` 或 `NTD`，默认 `BNSD`。

## 支持范围

- `arch22`，对应 `ascend910b` 和 `ascend910_93`。
- Q/K/V/O 为 BF16，g/beta 各为 FP32 或 BF16。
- `K=V=128`，`Hv` 是 `Hk` 的正整数倍。`chunk_size` 仅支持 32。
- 变长输入提供 `cu_seqlens`，四维变长还可用 `BSND/BNSD`。

## 已知限制

- 当前实现面向 A2/A3 的 arch22 路径，其他 SoC 不在本算子支持范围内。
- Python 校验可选索引，ACLNN 校验布局、形状、类型和属性。

默认 `disable_recompute=True`、`output_final_state=False`。按[接口说明](docs/api.md)解包十个槽位。
`use_exp2=True` 在本架构报参数错误；`allow_neg_eigval` 要求同时开启 beta sigmoid。

示例和验证矩阵见 [docs/api.md](docs/api.md)、[docs/design.md](docs/design.md) 及 `tests/atk/flashgdn_fwd/`。

## 形状符号

`B` 是物理批数，`T` 是每批 token 数，变长时 B=1、T 是拼接后的总长度。`N` 是独立序列数，包含空段，定长时等于 B。`Hk` 是 Q/K 头数，`Hv` 是 V 头数；布局名字中的 `N` 表示头轴，不是此处的序列数。`NT` 是每批 32 行块数，变长时对每段独立向上取整后相加。`K`、`V` 表示状态矩阵的两个特征维，均为 128。
