# Flash KDA CP contract

## Named SHMEM forward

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
The scoped operator build target for these symbols is `kcp_shmem_named_fwd`.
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
The wheel loads the private Host ABI v1 in `libkcp_shmem_forward_host.so`
through ctypes when creating a session. The process assigned SHMEM PE 0
obtains bootstrap bytes and broadcasts them on the CPU control group.
The Host library initializes SHMEM with the PE map, reserves the forward
arena and owns the device descriptor. Python passes the current NPU and
stream when opening the session. This library links to SHMEM and ACL
and can also be called from a native C++ program.
Stable resolves the same installed library and borrows the live device
descriptor for ACLNN. The Host session assigns distinct forward and backward
epochs. The reverse window is prepared collectively on first use when
the session was created with reverse capacity.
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
See `validation.md` for the MTE runs on 910B3 and 950PR and the state
of the RDMA and 910_93 device checks.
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
The forward exposes the caches for an explicit backward. An Autograd
wrapper can save these tensors and call the paired function from its
backward callback.
Close first seals Host submissions on all ranks, flushes any torch_npu
host queue work and drains the saved ACL stream. After the group agrees
that draining succeeded, the Host library releases descriptors and
symmetric windows and finalizes SHMEM. A failed drain keeps the resources
alive. The completion check also drains the stream and checks the device
protocol status. Normal forward submission remains asynchronous.
Each worker supports one live SHMEM session on its bound stream.

## Named SHMEM backward

`flash_kda_cp_bwd` accepts the original local forward inputs, the same
batch context and numerical options, the local output gradient and the
fourteen named caches. Pass `grad_out=None` on a rank that has no local
output-loss contribution and still participates in the boundary exchange.

```python
fwd = flash_kda_cp(q, k, v, g, beta, cp_context=batch, A_log=A_log,
                   disable_recompute=True)
grads = flash_kda_cp_bwd(
    q, k, v, g, beta, grad_out, cp_context=batch, A_log=A_log,
    disable_recompute=True,
    **{key: tensor for key, tensor in fwd._asdict().items()
       if key not in ("out", "final_state")},
)
```

The result fields are `dq, dk, dv, dg, dbeta, dA_log, ddt_bias`. The five
token gradients use the original input layouts and dtypes. Parameter
gradients are FP32 contributions from this rank. Sum them once in the
training framework. `ddt_bias` is empty when no bias was provided.

Both cache policies use an Ascend 950 AllGather session and its creation
stream. With `disable_recompute=True`, pass all six extra caches
`gk, w, qg, kg, v_new, h`. With `False`, pass all six as `None`. The
same device kernel reconstructs them from the retained forward inputs,
then performs the reverse boundary exchange and the local sweep.
External initial state and differentiable final state remain reserved.
The Python binding makes contiguous head-major views or copies of raw
V, gate and beta. The native query receives head-major inputs and caches
and token-major dOutput. The public execution symbols are
`aclnnFlashKdaCpBwdGetWorkspaceSize` and `aclnnFlashKdaCpBwd`.
The query takes the original forward pre/post counts and the all-rank
`exchangeMode`, since a rank with zero local counts can still participate
in a batch whose other ranks communicate. The reverse arena is allocated
on first use and uses a separate call counter from forward. Its device
descriptor is INT64 `[8 + ranks]`. It contains the same five header
fields as the forward descriptor, with reversed logical rank and PE
order, followed by the PE array, the reverse protocol version and two
reserved words. Both entry points accept a positive epoch through
`2^31 - 1`.
