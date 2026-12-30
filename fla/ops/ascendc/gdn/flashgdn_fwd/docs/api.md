# FlashGdnFwd 前向接口

公开入口 `fla_npu.ops.ascendc.npu_flashgdn_fwd` 使用同一套两阶段 ACLNN 接口：
先调用 `aclnnFlashGdnFwdGetWorkspaceSize` 查询工作区并创建执行器，再调用 `aclnnFlashGdnFwd` 执行。
完整声明见 [ACLNN 头文件](../op_host/op_api/aclnn_flash_gdn_fwd.h)。

> 开发版迁移：此前双入口构建中的短签名与当前同名查询函数不兼容。C/C++ 调用方须按新头文件重新编译，
> 动态绑定须同时更新两阶段符号和参数列表。请配套更新 Stable 库和 OPP，重启进程，不要混装历史开发包。

```python
npu_flashgdn_fwd(q, k, v, g, beta, *, cu_seqlens=None, chunk_indices=None,
                 initial_state=None, scale=None, layout="BNSD", chunk_size=32,
                 use_exp2=False, use_qk_l2norm_in_kernel=False,
                 use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                 allow_neg_eigval=False, disable_recompute=True,
                 return_intermediate_states=False, state_v_first=False,
                 a_log=None, dt_bias=None, output_final_state=False)
```

## 布局和边界

`layout` 只描述 Q/K/V。省略时为 `BNSD`，显式传 `None` 按是否提供 `cu_seqlens` 选择 `BSND` 或 `TND`。H 对于 Q/K 为 Hk，对于 V 为 Hv。

| 场景 | layout | Q/K/V | g/beta | O |
| --- | --- | --- | --- | --- |
| 定长 | `BNSD` | `[B,H,T,128]` | `[B,T,Hv]` | `[B,T,Hv,128]` |
| 定长 | `BSND` | `[B,T,H,128]` | `[B,T,Hv]` | `[B,T,Hv,128]` |
| 变长 | `NTD` | `[H,T,128]` | `[T,Hv]` | `[T,Hv,128]` |
| 变长 | `TND` | `[T,H,128]` | `[T,Hv]` | `[T,Hv,128]` |
| 变长 | `BNSD` 或 `NTD` | `[1,H,T,128]` | `[1,T,Hv]` | `[1,T,Hv,128]` |
| 变长 | `BSND` 或 `TND` | `[1,T,H,128]` | `[1,T,Hv]` | `[1,T,Hv,128]` |

变长时必须提供 `cu_seqlens`。`chunk_indices` 可省略，传入时按序列依次列出展平的 `(序列号, 段内块号)`，两者从 0 开始，空段跳过。例如 `[0,0,33,34]` 对应 `[1,0,1,1,2,0]`。两种元数据均接受一维整数列表、元组或 INT64 张量。定长时省略两者。

支持 A2/A3 arch22。Q/K/V/O 为 BF16，`K=V=128`，B、T、Hk、Hv 为正整数，`Hv` 是 `Hk` 的整数倍。g/beta 各自为 FP32 或 BF16，按 FP32 计算。定长 `N=B`，packed `N=len(cu_seqlens)-1`，边界必须从 0 单调不降到 T。空段没有块，末态等于初态或零。`scale=None` 取 `128**-0.5`，其他值必须可表示为有限 FP32。

公开 API 校验可选块索引。ACLNN 依据序列边界构造设备索引。四维变长调用通过视图移除首维 1 后进入三维 ACLNN 接口，返回时恢复 O 的首维。

BNSD/NTD 通过 Python 交换 token/head 轴的 view 适配到 BSND/TND ABI，保留 storage、offset 和 stride。连续 head-major Q/K/V 由 kernel 直接读取，其他不规则 stride 由 ACLNN 处理。

## 数学语义和开关

- `chunk_size` 仅接受 32，每段从头分块，尾块按实际长度处理。`use_exp2=True` 在 A2/A3 上报参数错误。
- `use_qk_l2norm_in_kernel`：各行以 `1/sqrt(sum(x²)+1e-6)` 缩放，按 BF16 舍入后用于打分和递推。关闭时直接读原 Q/K。
- `use_gate_in_kernel`：只在开启时传 `[Hv]` 的 `a_log` 和可选的 `dt_bias`，支持 FP32、FP16、BF16。自然域门控增量为 `-exp(a_log)*softplus(g+dt_bias)`，省略偏置视为零。关闭时 g 已是增量，不接受上述两个参数。
- `use_beta_sigmoid_in_kernel`：开启时使用 `sigmoid(beta)`，否则 beta 已是有效值。`allow_neg_eigval` 要求同时开启 sigmoid，将结果乘 2。
- 每个 V 头 `h` 对应 K 头 `h // (Hv/Hk)`。令 `D = exp(g_eff) * S_prev`，则 `S = D + k ⊗ (beta_eff * (v - k @ D))`，`O = scale * q @ S`。定长每批、变长每段独立初始化。`state_v_first` 为真时初态、末态和 h 的物理末两轴按 `[V,K]` 排列，否则为 `[K,V]`。

## 返回值

固定返回 `(O, HT, g_cumsum, A, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd)`。未请求的槽位为 `None`。默认保存中间量并关闭 HT。变长时中间量保留 `B=1`，HT 的首维为序列数。

直接调用 ACLNN 时只要求 `o` 必传；`ht` 传 `nullptr` 表示不写末态。其余输出指针必须与下表开关匹配，
关闭时传 `nullptr`。未开启归一化时，`q_hat`、`k_hat` 的输入别名由 Python 入口返回，ACLNN 不写这两个槽。

仅取 O 和 HT 时显式指定开关。以下示例的输入为定长 BSND。

```python
O, HT, *_ = npu_flashgdn_fwd(q, k, v, g, beta, layout="BSND",
                             disable_recompute=False, output_final_state=True)
```

| 槽位 | dtype / 形状 | 条件 |
|---|---|---|
| O | BF16，见布局表 | 始终 |
| HT | `[N,Hv,128,128]`，与 FP32/BF16 初态相同；无初态为 FP32 | `output_final_state`，默认关闭 |
| g_cumsum | FP32 `[B,T,Hv]`，每个逻辑块重置 | `disable_recompute` |
| A | BF16 `[B,Hv,T,chunk_size]`，尾部无效列置零 | `disable_recompute` |
| beta_eff | FP32 `[B,T,Hv]` | `use_beta_sigmoid_in_kernel` |
| h | BF16 `[B,NT,Hv,128,128]`，逻辑块开始前的状态 | `return_intermediate_states` |
| q_hat、k_hat | BF16，沿用 Q/K 布局；不归一化时为输入别名 | `disable_recompute` |
| q_rstd、k_rstd | FP32 `[B,Hk,T]` | `disable_recompute` 且开启 L2Norm |

定长 `NT=ceil(T/chunk_size)`，packed 为各段块数之和。块内 `A=(I+L)⁻¹`，严格下三角 `L[i,j]=beta_eff[i] * dot(k[i],k[j]) * exp(g_cumsum[i]-g_cumsum[j])`。没有开启 sigmoid 时这里的有效系数是输入 beta。
