# Flash KDA CP

`flash_kda_cp` 在单个设备 kernel 中计算 KDA 前向并交换序列边界摘要。连续 CP 按 token 切分本批序列，每个 rank 保留全部 head。前向支持无跨卡依赖、SHMEM AllGather 摘要和 SHMEM PTP 倍增前缀扫描。配对反向目前使用 A5 的 SHMEM AllGather。

| 层 | 入口和资源 |
| --- | --- |
| Python | `create_flash_kda_cp_session` 创建长期会话，`build_flash_kda_cp_context` 构建本批切分，`flash_kda_cp` 和 `flash_kda_cp_bwd` 执行 |
| Host | `shmem/forward_host` 持有 SHMEM 窗口、设备描述符和前后向各自的调用代次 |
| OPP | `kcp_shmem_named_fwd` 提供两段式前向，`kcp_shmem_reverse_state` 提供配对反向 |
| 计算与通信 | `op_kernel/device` 与 `shmem` 提供两个算子共享的 chunk32 计算、窗口布局和交换逻辑 |

[代码导读与重构评审](docs/code-review.md) · [接口契约](docs/api.md) · [验证记录](docs/validation.md)
