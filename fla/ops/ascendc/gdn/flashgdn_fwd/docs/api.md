# FlashGdnFwd 前向接口

公开入口为 `fla_npu.ops.ascendc.npu_flashgdn_fwd`。默认和扩展模式都使用 `FlashGdnFwd`；扩展 ACLNN 符号 `aclnnFlashGdnFwdV2` 与原符号共用一个 L0 注册和设备入口，原 ACLNN 签名不变。

```python
npu_flashgdn_fwd(q, k, v, g, beta, *, cu_seqlens=None,
                initial_state=None, scale=None, layout=None, chunk_size=32,
                use_exp2=False, use_qk_l2norm_in_kernel=False,
                use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                allow_neg_eigval=False, disable_recompute=False,
                return_intermediate_states=False, state_v_first=False,
                a_log=None, dt_bias=None, output_final_state=True)
```

## 布局和边界

| layout | Q/K/V | g/beta | cu_seqlens | O |
| --- | --- | --- | --- | --- |
| `None` | 沿用 BSND/TND 调用 | 沿用原调用 | 可选 | 沿用原调用 |
| `BSND` | `[B,T,H,D]` | `[B,T,Hv]` | 省略 | `[B,T,Hv,128]` |
| `BNSD` | `[B,H,T,D]` | `[B,T,Hv]` | 省略 | `[B,T,Hv,128]` |
| `TND` | `[T,H,D]` | `[T,Hv]` | 必选 | `[T,Hv,128]` |
| `NTD` | `[H,T,D]` | `[T,Hv]` | 必选 | `[T,Hv,128]` |

`layout` 只描述 Q/K/V，沿用 main@1358c20 的门控和输出次序。packed 接口使用三维容器，main 大接口的 packed 调用使用四维且 `B=1`。

支持 A2/A3 arch22。Q/K/V/O 为 BF16，`K=V=128`，B、T、Hk、Hv 为正整数，`Hv` 是 `Hk` 的整数倍。g/beta 各自为 FP32 或 BF16，按 FP32 计算。定长 `N=B`，packed `N=len(cu_seqlens)-1`，边界必须从 0 单调不降到 T。空段没有块，末态等于初态或零。`scale=None` 取 `128**-0.5`，其他值必须可表示为有限 FP32。

显式 layout 会作为属性传入 ACLNN/L2，layout、rank 和 `cu_seqlens` 组合不合法时由后端返回结构化参数错误。Python 入口只在 rank 已满足对应布局时交换共享存储的 view，避免提前复制数据。

BNSD/NTD 通过 Python 交换 token/head 轴的 view 适配到 BSND/TND ABI，保留 storage、offset 和 stride。连续 head-major Q/K/V 由 kernel 直接读取，其他不规则 stride 由 ACLNN 处理。

## 数学语义和开关

- `chunk_size` 为 32、64 或 128，决定每段内前缀重置、A 和块首状态的边界。每 32 行的内部更新不改变逻辑边界。`use_exp2=True` 在 A2/A3 上报参数错误。
- `use_qk_l2norm_in_kernel`：各行以 `1/sqrt(sum(x²)+1e-6)` 缩放，按 BF16 舍入后用于打分和递推。关闭时直接读原 Q/K。
- `use_gate_in_kernel`：只在开启时传 `[Hv]` 的 `a_log` 和可选的 `dt_bias`，支持 FP32、FP16、BF16。自然域门控增量为 `-exp(a_log)*softplus(g+dt_bias)`，省略偏置视为零。关闭时 g 已是增量，不接受上述两个参数。
- `use_beta_sigmoid_in_kernel`：开启时使用 `sigmoid(beta)`，否则 beta 已是有效值。`allow_neg_eigval` 要求同时开启 sigmoid，将结果乘 2。
- 每个 V 头 `h` 对应 K 头 `h // (Hv/Hk)`。令 `D = exp(g_eff) * S_prev`，则 `S = D + k ⊗ (beta_eff * (v - k @ D))`，`O = scale * q @ S`。定长每批、变长每段独立初始化。`state_v_first` 为真时初态、末态和 h 的物理末两轴按 `[V,K]` 排列，否则为 `[K,V]`。

## 返回值

未提供初态、块长 32 且所有开关为默认值时返回 `(O, HT)`。布局、scale 和变长边界本身不改变返回数量。传入初态、非默认块长、关闭末态输出或开启任一合法扩展开关时固定返回下表十槽，未请求的槽位为 `None`。packed 仅 O 去掉物理 batch 维；下表其余输出取 `B=1`。

| 槽位 | dtype / 形状 | 条件 |
|---|---|---|
| O | BF16，见布局表 | 始终 |
| HT | `[N,Hv,128,128]`，与 FP32/BF16 初态相同；无初态为 FP32 | `output_final_state`，默认开启 |
| g_cumsum | FP32 `[B,T,Hv]`，每个逻辑块重置 | `disable_recompute` |
| A | BF16 `[B,Hv,T,chunk_size]`，尾部无效列置零 | `disable_recompute` |
| beta_eff | FP32 `[B,T,Hv]` | `use_beta_sigmoid_in_kernel` |
| h | BF16 `[B,NT,Hv,128,128]`，逻辑块开始前的状态 | `return_intermediate_states` |
| q_hat、k_hat | BF16，沿用 Q/K 布局；不归一化时为输入别名 | `disable_recompute` |
| q_rstd、k_rstd | FP32 `[B,Hk,T]` | `disable_recompute` 且开启 L2Norm |

定长 `NT=ceil(T/chunk_size)`，packed 为各段块数之和。块内 `A=(I+L)⁻¹`，严格下三角 `L[i,j]=beta_eff[i] * dot(k[i],k[j]) * exp(g_cumsum[i]-g_cumsum[j])`。没有开启 sigmoid 时这里的有效系数是输入 beta。
