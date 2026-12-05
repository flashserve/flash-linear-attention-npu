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

## 隔离改造性能复测

Ascend 950PR 同机同卡，CP4，32 个 value heads，Q/K/V 为 BF16，gate 和 beta 为
FP32。各配置先预热 30 次，每窗 128 个样本。每次先取最慢 rank 的端到端时间，
再在采样窗口上取 p50 和 p95。表中为毫秒，序列长度为全局 token 数。

| AllGather 配置 | 窗口数 | 128K p50 / p95 | 512K p50 / p95 |
| --- | ---: | ---: | ---: |
| 改造前 PR #6 | 3 | 14.828 / 15.059 | 55.163 / 55.632 |
| 仅隔离 KCP 窗口代码 | 3 | 14.838 / 15.045 | 55.126 / 55.673 |

目录隔离的 p50 变化为 128K +0.07%、512K −0.07%。两档长度每 rank 抽样的输出
与 PR #6 逐元素相等。独立 chunk32 算子目录与比较基线主线一致。

### 流水诊断

同机的 CP2 诊断用每卡 32K token。仅本地计算的 KCP kernel 约 4.13 ms。
完整 SHMEM AllGather 在两个 rank 上约 13.48 和 13.73 ms。后一组同时包含摘要、
通信等待、合并和真实前向。msprof 的聚合指标可比较计算与搬运活动，
逐阶段重叠需要用核内时间戳单独确认。

### 启用 K/K 得分前移、Delta 提前放行和起始尾段末态复用

本轮从干净目标目录安装新 wheel，重编四种 gate/beta dtype 的设备二进制。
PR #5 与 PR #866 各采两个窗口，新 wheel 采三个窗口。每个小算子对照使用
PR #866 自己的对应通信算法。以下结果来自同一组卡。

| 通信 | 全局长度 | PR #5 p50 / p95 | PR #866 p50 / p95 | 新 wheel p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| AllGather | 128K | 14.847 / 15.117 | 13.574 / 13.831 | 13.575 / 13.674 |
| AllGather | 512K | 55.213 / 55.543 | 53.818 / 54.465 | 51.069 / 51.385 |
| PTP Scan | 128K | 14.490 / 14.723 | 13.479 / 13.682 | 13.713 / 13.914 |
| PTP Scan | 512K | 54.822 / 55.142 | 53.993 / 54.810 | 51.601 / 51.901 |

新 wheel 的四个 p50 均快于 PR #5，提升 5.3% 至 8.6%。和 PR #866 比，
512K 的 AllGather 和 Scan 分别降低约 5.1% 与 4.4%。
128K AllGather 的 p50 相差约 0.001 ms，Scan 的 p50 仍慢约 1.7%。
短序列的性能目标尚未全部达到。

A5 CP2 AllGather 的两档缓存与尾部边界、CP4 AllGather 的 packed 与混合 dtype、
CP4 Scan 的初态和跨批槽位复用均通过。两种通信各对照 24 份 PR #866 长序列
抽样，最大绝对误差均为 0.00146484375。A5、A2、A3 的新 wheel 均通过安装和
ACLNN ABI 检查。

CP2 全局 64K 使用同机同卡单窗作为性能护栏。AllGather 的新 wheel 为
8.754 / 8.794 ms，PR #5 为 14.038 / 14.086 ms，PR #866 为 13.035 / 13.341 ms。
Scan 的新 wheel 为 8.880 / 8.922 ms，PR #5 为 14.039 / 14.111 ms，
PR #866 为 13.297 / 13.411 ms。CP2 只有一个出站序列起始段，复用该段的真实末态后，
可以省去这次前向的独立本地摘要计算。
