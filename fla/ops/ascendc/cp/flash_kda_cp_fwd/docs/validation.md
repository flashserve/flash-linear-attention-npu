# 前向验证

当前验证以单算子 `FLA_NPU_OPS=flash_kda_cp_fwd` 的 wheel 为入口。
复跑命令见 [examples/cp](../../../../../../examples/cp/README.md)。
CPU FP64 参考和覆盖关系列在 [测试说明](../../../../../../tests/atk/flash_kda_cp_fwd/README.md)。

重构前的 A2/A3/A5 记录和配对反向保留在
[历史快照 PR #5](https://github.com/Coding-Pangolin/flash-linear-attention-npu/pull/5)。
历史结果用于比较，当前分支的实卡验证独立记录。

## 本分支实测

| 环境 | 覆盖范围 | 结果 |
| --- | --- | --- |
| Ascend 950PR，CANN 9.3 weekly，SHMEM 1.7.0，MTE | 安装 scoped wheel，CP2 AllGather（BSND）和 Scan（NTD），CP4 AllGather（TND）和 Scan（NTD） | 通过。覆盖长序列、packed 首尾段、无通信批次、批次复用和前缀槽复用。 |
| 同上，CP2 AllGather | 逐项核对两档前向缓存及 `H0`，以及 31/32/33、127/128/129 token 边界 | 通过。推理的 14 个缓存槽均保持为空。 |
| 同上，原生 C++ | 反序 PE 映射，完成两轮建立、排空、关闭和重建 | 两个 rank 通过。 |
| 同上，公开 ACLNN | 安装头文件与 Stable 调用点的参数类型和顺序，缺少 `q` 的负向调用 | ABI 无不匹配。缺少 `q` 返回 `161001` 并报告 `EZ0004` 和参数 `q`。 |
| A2 和 A3 构建目标，CANN 9.3 weekly，SHMEM 1.7.0 | 分别编译 `ascend910b`、`ascend910_93` 的 OPP 和 scoped wheel，干净目标目录安装并校验 ACLNN ABI | 两个目标均通过构建、安装和 ABI 校验。两台 A2 测试机均缺少两张同时健康且空闲的卡，A3 待目标硬件。 |
| Ascend 950PR，无 SHMEM 构建 | 构建并安装 `FLA_NPU_OPS=solve_tri` 的 wheel，核对公开 ACLNN 符号及可选 Host 库 | 通过。Wheel 保留 SolveTri 的两个 ACLNN 符号，包内无 KCP Host 库和 ACLNN 符号。 |

推理和前向缓存沿用同一个 FP64 参考。A2/A3 实卡和跨机 RDMA 需要目标环境复验。
算子在 ACLNN 和 tiling 侧报告结构化参数错误。Python 仍保留分布式下发前的一致性检查，确保任一 rank 的本地准备失败时所有 rank 一起退出。
