# KCP SHMEM 验证记录

本页记录全量交付 PR 整理前各开发快照的验证。全量合并后的构建和测试以该 PR 的验证记录为准。

## 清理后的扩展回归

Linux 仓库单测 253 项通过、1 项跳过，CI 合约测试 313 项通过。
A5 950PR 的 MTE 前向覆盖 CP2/3/4/6/8 的 AllGather 和 PTP Scan。
测试覆盖跨 batch 跳通信、packed、四种输入布局，以及每卡 1025/2049
token 的 CP2 用例。修正诊断中的行内 `[E | M]` 解码后，CP4/CP8
的最远槽位 E 对照通过。A2 910B3 的 CP2 MTE 前向通过两种交换方式，
并覆盖窗口尾部和多波 head 任务。A2/A3/A5 wheel 的独立安装、重装及
两段式 ACLNN ABI 检查通过。

A5 AllGather 反向在 CP4、3 heads、每卡 65 token 的完整缓存和重算
用例通过。扩展矩阵发现 `dA_log` 越线。CP2、5 heads、每卡 129 token
的两档绝对误差分别为 0.00365042 和 0.00367468，清理前的 wheel
复测得到相同结果。CP8、3 heads、每卡 65 token 的完整缓存用例
在 rank 4 和 5 同样超过原混合容差。空闲卡不足，CP8 重算和
清理前 wheel 对照待验。A3 实卡和跨机 RDMA 待验。

## 移除旧路线后的验证

在干净环境安装 A2、A3 和 A5 wheel。ACLNN ABI 检查分别覆盖
A2/A3 前向和 A5 前反向，均无参数不匹配。三个 wheel 的归档清单
均只包含正式的 KCP Host 库及对应入口。

- 950PR 的 CP2/CP4 MTE AllGather、PTP Scan、跨 batch 复用和两档前向缓存检查通过。CP4 覆盖 packed 批次切换摘要来源。
- 950PR 的 CP2 AllGather 反向以 FP64 对照验证了完整缓存和重算两档，
  覆盖四个 batch，每个 batch 依次前向两层并逆序执行反向。
- 910B3 的 CP2 MTE AllGather、PTP Scan 和跨 batch 复用通过。
- 本地 KCP contract 和 Stable 测试共 106 项，105 项通过，1 项跳过。

本次清理后的 A3 实卡和跨机 RDMA 待验证。

## Host 会话 ABI v1 的基线验证（清理旧实现前）

Built the paired `kcp_shmem_named_fwd,kcp_shmem_reverse_state` wheel
for 950PR with CANN 9.3.0 weekly and SHMEM 1.7.0. A clean install
verified three ACLNN call sites with zero mismatches. The packaged
Host library links to ACL and SHMEM and has no Torch or Python linkage.

On 950PR, two pure C++ processes used reverse PE order and each completed
two create/drain/destroy cycles. The test checked both device descriptors,
rejected submission after sealing, and rejected a closed handle. The
installed Python lifecycle test disabled dispatcher lookup, then created
a session and built a batch context before closing and reopening it.

| 950PR MTE case | Layout | Max abs output error | Max abs final-state error |
|---|---|---:|---:|
| CP2 AllGather with forward cache checks | BSND | 0.000776 | 0.010385 |
| CP2 PTP Scan | NTD | 0.000776 | 0.010385 |
| CP4 packed AllGather | TND | 0.000929 | 0.015006 |
| CP4 packed PTP Scan | BNSD | 0.000880 | 0.010200 |

These runs cover communication, no exchange and communication again on
a single session. The packed CP4 cases also change the active source
and exercise the scan slot for the farthest round. CP2 AllGather
paired backward passed the CPU FP64 gradient comparison in both cache
policies with multiple batches and reverse layer order.

The forward-only 910B wheel built and passed its installed ACLNN
ABI check. On 910B3, MTE CP2 AllGather (BSND) and PTP Scan (NTD)
each passed four batches per rank with a maximum output error of
0.000782 and final-state error of 0.006819.
The forward-only 910_93 wheel built, installed and passed the ABI
check. Execution on 910_93 hardware and cross-node RDMA remain unverified.

The tiny paired smoke test (3 heads, 65 local tokens and 20 samples)
recorded full-step stream p50/p95 of 3.77/10.24 ms for full cache and
2.83/8.51 ms for recompute. These are single-run observations without
a matched performance baseline.

The KCP contract, Stable build policy and Stable gate suites ran
102 tests locally with 101 passes and one skip. The broad Stable
runtime sweep has two existing alias assertion failures for
`npu_chunk_kda_cp_fwd`, both reproduced on the prior named-forward
snapshot.
