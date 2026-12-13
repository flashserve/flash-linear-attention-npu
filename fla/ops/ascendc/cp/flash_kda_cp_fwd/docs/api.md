# FlashKdaCpFwd 接口

## Python 与 ACLNN 参数

`create_flash_kda_cp_session(cp_group=..., num_heads=...)` owns a
forward SHMEM window on the current NPU and stream. `num_heads` is the
slot capacity. Each forward uses the same actual head count on all CP ranks
and may use fewer heads than the session reserves.
`build_flash_kda_cp_context(cu_seqlens, session=...)` binds one equal
contiguous packed batch to that window. Build a new batch context when the
global cuts change. All ranks submit forwards in the same order.
An optional `cu_seqlens_cpu` supplies a trusted host copy of device
boundaries. Its length must match the one-dimensional INT32 or INT64
device tensor. When the primary input is already on the host, the
builder checks that both inputs contain the same offsets.

The Torch entry is `flash_kda_cp(..., cp_context=batch)` and returns
`FlashKdaCpFwdResult`. Use `fwd.out` and `fwd.final_state`. The batch is
a required keyword argument. The fourteen remaining fields are
`H0, aqk, akk, gk, w, qg, kg, v_new, h, q_hat, k_hat, q_rstd, k_rstd, beta_eff`.
The default layout is BSND. Stable forwards
the caller's layout to ACLNN and describes each input with its original
storage offset and strides. TND and NTD take three-dimensional Q/K/V and
return token-major output. Native row loads consume the view in window-sized
tiles. The private Stable `_kcp_fwd` receives the session ID and stream,
then the local inputs, boundaries, counts and forward options. The session
supplies its device communication descriptor. A cached host-derived chunk
count sizes `h` whenever it is requested, without reading back device offsets.
Stable dispatches to
`aclnnFlashKdaCpFwdGetWorkspaceSize` and `aclnnFlashKdaCpFwd`.
The scoped operator build target for these symbols is `flash_kda_cp_fwd`.
With `SHMEM_ROOT` pointing to SHMEM 1.7.0, the scoped wheel also builds
the C++ host companion `libkcp_shmem_forward_host.so`.
The query receives device INT32 `localCuSeqlens`, Host aclIntArray
`preNumRanksByPart` and `postNumRanksByPart`, and
`partitionLayout`, `frontNumSeqs`, `exchangeMode` and `epoch`.
The query takes `useQkL2NormInKernel` and `useBetaSigmoidInKernel` after
`useGateInKernel`, then `disableRecompute` and the existing outputs.
Use the matching Stable library and OPP, which share the forward ABI marker
`flaKcpForwardPreprocessedInputsAbi`. Recompile native callers against the installed header.
The two arrays each contain a single local count for contiguous CP.
The device session descriptor is `INT64[5 + ranks]` with fields
`windowFormat, logicalRank, arenaBase, arenaBytes, headCapacity, rankToPe[]`.
The wheel loads the private Host ABI v2 in `libkcp_shmem_forward_host.so`
through ctypes when creating a session. The process assigned SHMEM PE 0
obtains bootstrap bytes and broadcasts them on the CPU control group.
The Host library initializes SHMEM with the PE map, reserves the forward
arena and owns the device descriptor. Python passes the current NPU and
stream when opening the session. The Host preflight queries the current
NPU architecture through CANN and records whether forward caches are
available. The library links to SHMEM and CANN and can also be called
from a native C++ program.
Stable resolves the same installed library and borrows the live device
descriptor for ACLNN. The Host session assigns the epoch and manages the forward window.
The internal configuration `FLA_NPU_KCP_EXCHANGE_MODE` selects a strategy at
session creation. The descriptor carries the strategy value and the corresponding
window size.

| Value | Strategy | Window and exchange |
| --- | --- | --- |
| 1 | `all_gather_em` | Source-indexed window, full READY/FREE exchange and all active summaries sent to all peers |
| 2 | `ptp_scan_em` | Round-indexed window and doubling scan |
| 3 | `ptp_direct_em` | Comparison mode with payload and READY/FREE only on dependency edges |
| 4 | `all_gather_pruned_em` (default) | Source-indexed window, payload only on dependency edges and full READY/FREE exchange |

A batch without a cross-rank dependency uses `0=NONE`. The Host session
generates `epoch` independently of the batch. The source-indexed paths use
the same ACLNN signature and support the existing forward cache policies.

The session reserves fixed-size worker scratch based on head capacity,
with up to 32 groups at 256 KiB each. A5 schedules up to 32 groups over
the available AICs. When all groups have head work, one group's two
AIVs handle communication before returning to their local forward work.
Arch22 uses up to 16 compute groups and reserves a separate group for
an active exchange.
The scratch size is independent of the token count.

At session creation, `FLA_NPU_KCP_SHMEM_ENGINE` selects `mte`,
`rdma` or `mte-roce`. The default `mte` requires same-host placement.
RoCE modes require a matching SHMEM runtime with RDMA enabled and
working device links. The session reports bootstrap or connection
failures before it can dispatch the forward operator.
On Ascend950, build the wheel against the SHMEM library for the deployed
RoCE NIC. KCP uses the backend recorded by the linked SHMEM build. For a
prebuilt library without a CMake cache, set `FLA_KCP_A5_RDMA_BACKEND`
to the library's `XSCALE` or `HNS_1825` backend when building the wheel.
Deploy that same SHMEM backend with the wheel.
See [forward validation](validation.md) for the platform test matrix.
The query scale defaults to `1/sqrt(128)` and is finite in FP32.
The per-layer consistency check compares the batch ID and mode before
submitting to the device. Steady-state submission without Gloo remains
a separate acceptance item.
The forward uses a zero global initial state. The default consumes caller-provided Q/K, log-space gate and effective beta.
The Python session and batch builders and the forward reject active NPU
graph capture during collective validation when the runtime reports it.
For inference and other calls without gradients, only an explicitly requested `h` is returned. With gradients enabled and a differentiable input, the explicit
A5 AllGather forward saves `H0` and the two chunk matrices. It saves
`q_hat/k_hat/q_rstd/k_rstd` only when in-kernel Q/K normalization is enabled, and
`beta_eff` only when in-kernel beta sigmoid is enabled. The other slots are null.
`disable_recompute=True` also saves
`gk, w, qg, kg, v_new, h`. All non-state caches use their fixed layouts. State layout follows the argument below.
The per-layer group check compares the selected save policy. The other
device and communication paths currently support inference.
The forward exposes caches so that an external backward implementation
can consume or recompute intermediates. Gradient execution is outside
this operator's scope.
Close first seals Host submissions on all ranks, flushes any torch_npu
host queue work and drains the saved ACL stream. After the group agrees
that draining succeeded, the Host library releases descriptors and
symmetric windows and finalizes SHMEM. A failed drain keeps the resources
alive. The completion check also drains the stream and checks the device
protocol status. Normal forward submission remains asynchronous.
Each worker supports one live SHMEM session on its bound stream.



## 返回值和诊断

ACLNN 的第一段建立 executor 和 workspace 请求，第二段在传入的 stream
上执行。必传指针为空时返回 `ACLNN_ERR_PARAM_NULLPTR`。非法布局、
属性、通信描述符、边界与缓存组合返回 `ACLNN_ERR_PARAM_INVALID`。
查询或执行失败时记录失败阶段和返回状态。各 rank 下发前交换本地预检结果，
任意 rank 的配置校验失败由整组报告。

## 前向 gate 和状态布局

| Torch | ACLNN 查询段 | 含义 |
| --- | --- | --- |
| `state_v_first=False` | `stateVFirst` | `final_state`、`H0` 和 `h` 的最后两轴为 `[K,V]` 或 `[V,K]`。两种布局都返回连续张量。 |
| `safe_gate=False` | `safeGate` | 默认使用通用相对衰减。开启后，有界 raw gate 在其余核内预处理开关也开启时保留 A5 窗口流水。 |
| `use_gate_in_kernel=False` | `useGateInKernel` | 默认 `g` 是逐 token 的非正对数衰减。核内按 chunk 累加。 |
| `use_qk_l2norm_in_kernel=False` | `useQkL2NormInKernel` | 默认直接消费 Q/K。开启后核内应用 Q/K L2Norm。 |
| `use_beta_sigmoid_in_kernel=False` | `useBetaSigmoidInKernel` | 默认直接消费有效 beta。开启后核内应用 sigmoid。 |
| `lower_bound=None` | `lowerBound` | `safe_gate=True` 且 `use_gate_in_kernel=True` 时必须显式传 `[-5,0)` 的下界。通用 raw gate 的空下界编码为原生 `0`，使用 Softplus。 |
| `A_log=None` | 可空 `aLog` | 有界激活省略时使用单位缩放。Softplus 需要 `A_log`。预计算 gate 路径直接消费 `g`。 |
| `return_intermediate_states=False` | 可空 `h` 输出 | 可单独申请 BF16 `[C_local,HV,K,V]` 或 `[C_local,HV,V,K]`。每个元素矩阵是该本地 chunk 开始前的真实入口状态。 |

当 `use_gate_in_kernel=True` 时，有下界的激活是
`lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`，无下界的激活是
`-exp(A_log) * softplus(g + dt_bias)`。关闭 `safe_gate` 同时显式提供负下界时，
仍计算有界激活，并执行通用的 chunk 数学。预计算 gate 使用同一个相对衰减计算过程。

`C_local = sum(ceil(segment_length / 32))`，按本地段、段内 chunk 顺序排列。
推理请求 `h` 时，余下训练缓存保持为空。C++ 调用方按当前 ACLNN 头文件重新编译，
并安装同一份构建产物中的 OPP。查询段参数顺序以头文件为准。

原生调用可用 `useGateInKernel=false`、`safeGate=false`、`lowerBound=0`、
`aLog=nullptr` 和 `bias=nullptr` 输入预计算 gate。将
`useQkL2NormInKernel` 和 `useBetaSigmoidInKernel` 一并置为 `false` 即与 Torch 默认一致。提供 BF16 的 `h` 输出描述符
即可获取逐 chunk 状态，其余训练缓存槽传空。传 `stateVFirst=true` 时，
按 `[C_local,HV,V,K]` 分配 `h`，按 `[S_local,HV,V,K]` 分配可选 FP32 `finalState`。

## 示例

见 [双卡多批实卡示例](../../../../../../examples/cp/README.md)。
