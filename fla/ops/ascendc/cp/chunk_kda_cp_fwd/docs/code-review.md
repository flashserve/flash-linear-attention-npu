# KCP SHMEM 代码导读与重构评审

读代码先跟一次会话和一次前向。会话决定通信组、窗口和执行流，批次描述决定这一批的本地边界和跨卡依赖。模型换了 `cu_seqlens` 时，通过同一会话构造新的批次描述。AllGather 和 PTP Scan 都从同一个前向入口进入。

```text
建会话  Python create_flash_kda_cp_session → ctypes → kcp_host_create → SHMEM
换批次  Python build_flash_kda_cp_context → localCuSeqlens、pre/post、exchangeMode
跑前向  Python flash_kda_cp → Stable _kcp_fwd → 两段式 ACLNN → 设备大 kernel
关会话  seal → flush Host queue → drain the NPU stream → destroy
```

## 一次前向需要哪些对象

| 对象 | 谁创建，活多久 | 从哪里读 |
| --- | --- | --- |
| `session_id` | `kcp_host_create` 返回的进程内句柄。会话持有窗口、设备和 stream，跨层和批次复用。 | [Python 建链](../../../../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_kcp_shmem.py) · [C++ 会话与 C ABI](../shmem/forward_host/session_api.cpp) |
| `cp_context` | Python 为本批构造。它引用会话，保存本地序列边界和上下游关系。 | [公开 API](../../../../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_flash_kda_cp.py) · [切分计算](../../../../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_kcp_cp_metadata.py) |
| `commContext` | C++ 会话创建时生成的设备通信描述符，其地址由 Stable 绑定传给 ACLNN。 | [窗口初始化](../shmem/forward_host/forward_host.cpp) · [前向 ACLNN](../../kcp_shmem_named_fwd/op_host/op_api/aclnn_flash_kda_cp_fwd.h) |
| `epoch` | 每次原生提交时取号，提交成功后推进。前向与反向分别计数。设备使用它识别本轮数据，关闭会话还要排空在途任务。 | [Stable 的 `KcpSubmission`](../../../../../../torch_custom/fla_npu/csrc/src/stable_chunk_kda_cp_shmem.cpp) |

## 顺着设备入口继续读

1. [前向 kernel](../../kcp_shmem_named_fwd/op_kernel/kcp_shmem_named_fwd.cpp) 读取输入和通信描述符，再进入 [前向调度](../shmem/forward_schedule.h)。在调度里找摘要生产、收发以及真实初态放行。
2. [交换协议](../shmem/forward_exchange.h) 实现 AllGather 和 PTP Scan 各自的收发规则。[窗口布局](../shmem/forward_window.h) 说明槽位按来源或倍增轮次索引，[传输与信号](../shmem/slot_transport.h) 负责底层搬运和通知。
3. [反向 kernel](../../kcp_shmem_reverse_state/op_kernel/kcp_shmem_reverse_state.cpp) 处理 A5 AllGather 的反向路径。先对照[前反向接口契约](api.md)，再跟进保存与重算。

`chunk_kda_cp_fwd/` 里的 Host 和 device 文件是正式前反向使用的公共实现。真正注册的两个 OPP 目录是 `kcp_shmem_named_fwd/` 和 `kcp_shmem_reverse_state/`。

## 源码怎么变成交付件

| 产物 | 源码和构建入口 |
| --- | --- |
| `libkcp_shmem_forward_host.so` | [Host CMake](../shmem/forward_host/CMakeLists.txt) 编译会话管理、窗口布局和 SHMEM Host 初始化。[wheel 构建策略](../../../../../../scripts/stable_build_policy.py) 将它放进对应平台的包。 |
| `libfla_npu_stable.so` | 通用 Stable launcher，KCP 的 `_kcp_fwd` 和 `_kcp_bwd` 在 [stable_ops.cpp](../../../../../../torch_custom/fla_npu/csrc/src/stable_ops.cpp) 注册。 |
| OPP `libcust_opapi.so` 与设备 kernel | 由两个 OPP 目录下的 `op_api`、`op_tiling`、`op_kernel` 构建。A2/A3 归档 wheel 提供前向，A5 归档 wheel 还提供反向。 |

部署环境提供配套的 SHMEM 1.7.0 和 CANN。启动与实卡用例在 [examples/cp](../../../../../../examples/cp/README.md)，Python 会话与批次契约在 [test_kcp_contract.py](../../../../../../tests/test_kcp_contract.py) 和 [test_kcp_cp_metadata.py](../../../../../../tests/test_kcp_cp_metadata.py)。

## 建议的重构顺序

1. **先让会话入口和算法无关。** 本 PR 将内部 `gather_forward` 改名为 `forward`，因为它也执行 PTP Scan 和 `NONE`。同时把只有一个调用点的 `_close_named` 收进 `close()`。保留现有提交顺序、参数和核内行为。
2. **再审公共代码的目录归属。** 先列清 Host 会话、设备通信和 chunk32 计算的 include 与 CMake 依赖。确认归属后用单独的 PR 搬目录，验收 A2/A3/A5 的构建和 wheel 依赖。
3. **最后审调度和 ABI。** 若要改变窗口协议、减少缓存或合并共享库，分别给出生命周期、兼容性和对应的回归用例。
