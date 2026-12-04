# KCP SHMEM 代码导读与重构评审

读代码先跟一次会话和一次前向。会话决定通信组、窗口和执行流，批次描述决定这一批的本地边界和跨卡依赖。模型换了 `cu_seqlens` 时，通过同一会话构造新的批次描述。AllGather 和 PTP Scan 都从同一个前向入口进入。

```text
建会话  Python create_flash_kda_cp_session → ctypes → kcp_host_create → SHMEM
换批次  Python build_flash_kda_cp_context → localCuSeqlens、pre/post、exchangeMode
跑前向  Python flash_kda_cp → Stable _kcp_fwd → 两段式 ACLNN → 设备大 kernel
关会话  seal → flush Host queue → drain the NPU stream → destroy
```

## 从一次可运行的调用开始

[前向实卡用例](../../../../../../examples/cp/check_kcp_shmem_batches.py) 从创建会话开始，连续更换全局序列边界，依次验证通信、跳过通信和再次通信。[配对反向用例](../../../../../../examples/cp/check_kcp_reverse32_distributed.py) 在 A5 SHMEM AllGather 下读取同一次前向返回的缓存，对照完整缓存与重算两种策略。

各 rank 先绑定自己的 NPU，准备同一个 CP 控制组，然后按下面的顺序提交。这里以默认 BSND 和推理前向为例，`HV` 是会话预留的 value head 容量。

```python
import torch

from fla_npu.ops.ascendc import (
    build_flash_kda_cp_context,
    create_flash_kda_cp_session,
    flash_kda_cp,
)

session = create_flash_kda_cp_session(cp_group=cp_group, num_heads=HV)
try:
    batch = build_flash_kda_cp_context(global_cu_seqlens, session=session)
    with torch.inference_mode():
        fwd = flash_kda_cp(q, k, v, g, beta, A_log=A_log, cp_context=batch)
    out = fwd.out
finally:
    session.close()
```

同一批跨层复用 `batch`。下一批复用 `session`，重新计算本地边界和依赖。训练时先看[显式前反向示例](api.md#named-shmem-backward)，再读缓存由谁创建、何时被消费。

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

`chunk_kda_cp_fwd/` 里的 Host 和 device 文件是正式前反向使用的公共实现。两个 OPP 注册目录是 `kcp_shmem_named_fwd/` 和 `kcp_shmem_reverse_state/`。A5 前向复用 [KDA chunk32 的 AIC/AIV 实现](../../../kda/chunk_kda_fwd_fused/op_kernel/arch35/chunk_kda_fwd_fused)，其中的缓存绑定接口也负责把真实前向的中间量写给配对反向。

## 源码怎么变成交付件

| 产物 | 源码和构建入口 |
| --- | --- |
| `libkcp_shmem_forward_host.so` | [Host CMake](../shmem/forward_host/CMakeLists.txt) 编译会话管理、窗口布局和 SHMEM Host 初始化。[wheel 构建策略](../../../../../../scripts/stable_build_policy.py) 将它放进对应平台的包。 |
| `libfla_npu_stable.so` | 通用 Stable launcher，KCP 的 `_kcp_fwd` 和 `_kcp_bwd` 在 [stable_ops.cpp](../../../../../../torch_custom/fla_npu/csrc/src/stable_ops.cpp) 注册。 |
| OPP `libcust_opapi.so` 与设备 kernel | 由两个 OPP 目录下的 `op_api`、`op_tiling`、`op_kernel` 构建。A2/A3 归档 wheel 提供前向，A5 归档 wheel 还提供反向。 |

部署环境提供配套的 SHMEM 1.7.0 和 CANN。启动与实卡用例在 [examples/cp](../../../../../../examples/cp/README.md)，Python 会话与批次契约在 [test_kcp_contract.py](../../../../../../tests/test_kcp_contract.py) 和 [test_kcp_cp_metadata.py](../../../../../../tests/test_kcp_cp_metadata.py)。

## 建议的重构顺序

1. **先审会话和批次的边界。** 在 `session_api.h` 核对各 Host 入口、所有权和关闭顺序。再看 `_kcp_cp_metadata.py` 如何从全局边界算出本批的上下游依赖。
2. **再审核内任务和共用代码。** 从 `forward_schedule.h` 跟到 `forward_exchange.h` 和 `gather_forward.h`，核对摘要、初态和输出在什么时候可读，以及哪个阶段释放槽位。
3. **最后审前反向 ABI。** 对照两段式 ACLNN 头文件和 `FlashKdaCpFwdResult`，逐项确认缓存的生产者、消费者、传空规则和可重算范围。
