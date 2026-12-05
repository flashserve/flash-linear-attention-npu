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
count sizes `h` in the no-recompute path without reading back device offsets.
Stable dispatches to
`aclnnFlashKdaCpFwdGetWorkspaceSize` and `aclnnFlashKdaCpFwd`.
The scoped operator build target for these symbols is `flash_kda_cp_fwd`.
With `SHMEM_ROOT` pointing to SHMEM 1.7.0, the scoped wheel also builds
the C++ host companion `libkcp_shmem_forward_host.so`.
The query receives device INT32 `localCuSeqlens`, Host aclIntArray
`preNumRanksByPart` and `postNumRanksByPart`, and
`partitionLayout`, `frontNumSeqs`, `exchangeMode` and `epoch`.
The query takes `disableRecompute` and fourteen optional cache outputs.
Use the matching Stable library and OPP, which share the cache ABI marker.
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
The named protocol uses `1=ALL_GATHER_EM` and `2=PTP_SCAN_EM` as the
window formats. The internal configuration `FLA_NPU_KCP_EXCHANGE_MODE`
selects `all_gather_em` (default) or `ptp_scan_em` at session creation.
A batch without a cross-rank dependency uses `0=NONE`. The Host session
generates `epoch` independently of the batch.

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
The gate lower bound defaults to `-5` and lies in `[-5, 0)`.
The per-layer consistency check compares the batch ID and mode before
submitting to the device. Steady-state submission without Gloo remains
a separate acceptance item.
It requires the in-kernel activation options and zero global initial state.
The Python session and batch builders and the forward reject active NPU
graph capture during collective validation when the runtime reports it.
For inference and other calls without gradients, all cache slots are
empty. With gradients enabled and a differentiable input, the explicit
A5 AllGather forward saves `H0`, the two chunk matrices, normalization
outputs and effective beta. `disable_recompute=True` also saves
`gk, w, qg, kg, v_new, h`. Each slot uses the fixed head-major layout.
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

## 示例

见 [双卡多批实卡示例](../../../../../../examples/cp/README.md)。
