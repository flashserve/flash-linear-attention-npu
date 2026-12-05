# 前向代码导读

1. [Python CP 包](../../../../../../torch_custom/fla_npu/fla_npu/cp)
   中 `session.py` 管理 wheel 内的原生 SHMEM 会话，`context.py` 计算每批切分，
   `kda.py` 保留模型调用入口与前向缓存选项。
2. [Host C ABI](../../../../../../torch_custom/fla_npu/csrc/include/kcp_shmem/session_api.h)
   拥有共享窗口与 epoch。[Stable adapter](../../../../../../torch_custom/fla_npu/csrc/src/stable_flash_kda_cp_fwd.cpp)
   持有本次提交，并转发至两段式 [ACLNN](../op_host/op_api/aclnn_flash_kda_cp_fwd.h)。
3. [设备入口](../op_kernel/flash_kda_cp_fwd.cpp) 选择 arch22 或 arch35。
   [调度](../op_kernel/forward_schedule.h) 和 [交换](../op_kernel/forward_exchange.h)
   描述通信与计算如何串接。[窗口偏移](../../../common/kcp_shmem/forward_window.h)
   同时服务 Host 和设备。
