# FlashKdaFwd 内部接口

使用 CANN 生成的 `aclnnInnerFlashKdaFwdGetWorkspaceSize` 查询工作空间，
再调用 `aclnnInnerFlashKdaFwd`。序列信息可用 INT64 的 `aclIntArray` 传入。
Tensor 形式的查询入口为 `aclnnInnerFlashKdaFwdTensorGetWorkspaceSize`，共用同一执行入口。

仓内私有调度入口 `_flash_kda_fwd` 按下表顺序接收预分配的输出张量，使用调用方的流。
布局编码 0、1、2、3 依次对应 BSND、BNSD、TND、NTD。序列信息使用具有独立存储的连续
一维 CPU INT32 或 INT64 张量，其余张量必须位于同一 NPU。

## 输入

`D = 128`，查询头数为 `HK`，值头数为 `HV`。两者均为正数且 `HV % HK == 0`。
下表中 Q/K 的 `H = HK`，V 的 `H = HV`。定长时 `N = B`，变长时 `N = len(cu_seqlens) - 1`。

| layout | q / k / v | g | beta | attn |
| --- | --- | --- | --- | --- |
| BSND | B, S, H, D | B, S, HV, D | B, S, HV | B, S, HV, D |
| BNSD | B, H, S, D | B, S, HV, D | B, S, HV | B, S, HV, D |
| TND | T, H, D | T, HV, D | T, HV | T, HV, D |
| NTD | H, T, D | HV, T, D | HV, T | T, HV, D |

- `q`、`k`、`v` 为 BF16。末维步长必须为 1，外层支持无重叠的正步长视图。其余张量采用连续 ND。
- `g` 和 `beta` 各自支持 BF16 或 FP32。
- 定长输入可传 `seqused[B]`，值在 `[0, S]` 内。变长输入须传非降序的 `cu_seqlens[N+1]`，首尾为 0 和 T。空序列保留初态。
- 可选的 `initial_state` 与 `final_state` 均为 `[N, HV, D, D]`，各自支持 BF16 或 FP32。缺省初态为零。`state_v_first=true` 时末两维顺序为 V、K，反之为 K、V。
- `use_gate_in_kernel=true` 时须传 FP32 的 `a_log[HV]`。可选的 FP32 `dt_bias` 形状为 `[HV, D]` 或 `[HV * D]`。关闭时省略二者，直接使用输入的对数门值。

## 计算属性

`scale` 是有限的注意力缩放系数。`use_qk_l2norm_in_kernel` 打开时逐行计算
`x / sqrt(sum(x²) + epsilon)`，其中 `epsilon` 必须为正且有限。

令 `x = g + dt_bias`，缺省偏置取零。核内门控在 `has_lower_bound=false` 时计算
`-exp(a_log) * softplus(x)`，为真时计算 `lower_bound * sigmoid(exp(a_log) * x)`。
后者要求开启门控且 `-5 <= lower_bound < 0`。

`use_beta_sigmoid_in_kernel` 控制是否对 beta 取 sigmoid。
仅在开启 sigmoid 时可设置 `allow_neg_eigval=true`，此时将激活结果乘以 2。

## 输出

仅 `attn` 必选。下表中的 `P(H)` 在定长时为 `[B, H, S]`，在变长时为 `[H, T]`。
`C` 在定长时为 `ceil(S / 32)`，在变长时为 `ceil(T / 32) + N`。

| 输出 | 类型 | 形状 |
| --- | --- | --- |
| attn | BF16 | 见输入表 |
| final_state | BF16 / FP32 | N, HV, D, D |
| chunk_states | BF16 | 定长 [B, C, HV, D, D]，变长 [C, HV, D, D] |
| aqk、akk | BF16 | P(HV) 后接 32 |
| w、u、qg、kg、v_new | BF16 | P(HV) 后接 D |
| g_cumsum | FP32 | P(HV) 后接 D |
| q_norm、k_norm | BF16 | 与 q 的逻辑形状相同 |
| q_rstd、k_rstd | FP32 | P(HK) |
| beta_activated | FP32 | P(HV) |

归一化结果和 L2 范数的倒数仅在开启 Q/K 归一化时可选。激活后的 beta 需要开启 sigmoid。
`chunk_states` 保存块入口状态。变长序列 `i` 的首块索引为 `floor(cu_seqlens[i] / 32) + i`。
只有有效 token 和有效块对应的区域会被写入，需要零填充时由调用方预先清零。
