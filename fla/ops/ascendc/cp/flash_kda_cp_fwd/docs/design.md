# FlashKdaCpFwd 设计

## 数学与分核

单段仿射描述为 `H_out = M @ H_in + E`。对前段 A 和后段 B，
按 `E = M_B @ E_A + E_B`、`M = M_B @ M_A` 合成。顺序由逻辑 CP
rank 和全局序列边界确定。一个 rank 的首段可能接上游，发送摘要的尾段
可能属于另一条序列。

| 平台 | 分核和供数 |
| --- | --- |
| arch22 | 按 head 分配最多 16 组计算，有通信时预留一组。使用 Matmul 服务和每组 GM workspace。 |
| arch35 | 按 head 分配最多 32 组，按 128 token 窗口推进 chunk32。计算占满时，末组的 AIV 在摘要、真实前向之间承担通信。 |

入口解析 tiling，使用 TilingKey 0 和 MIX AIC 1:2 启动。Host tiling 选择
工作组数、控制组和输入 stride，并算 arch22 的系统及用户 workspace。

## Stage、内存与同步

| Stage | 生产与消费 | 同步和缓冲 |
| --- | --- | --- |
| 摘要 | 计算组沿尾段生成 E/M | 摘要写入当前来源槽，通知控制组具备发送条件 |
| 交换 | 控制 AIV 执行按来源 AllGather 或按距离 PTP Scan | put 完成后发布 READY；消费结束后归还 FREE |
| 合并 | 计算组消费收到的有效前缀 | 按序合成，写各 head 的真实初态，并放行真实前向 |
| 真实前向 | 各组消费本地初态与 chunk 因子 | 输出本地结果，按缓存档位写所需的中间量 |
| 完成 | AIV 发布本次完成代次 | Host 排空 stream 后检查完成标志 |

窗口布局由 Host 与设备共用的 `forward_window.h` 计算。AllGather 每逻辑
来源一槽，Scan 每一轮一槽再加一份暂存。之后是本地状态、按组的 scratch
和信号。每次成功下发推进一次 epoch，换批继续复用窗口。无跨卡依赖时执行
本地计算并发布完成标志。关闭会话先封住后续提交，再排空 Host 队列与设备流。

## 构建及运行期开关说明

| 开关 | 缺省和范围 |
| --- | --- |
| `FLA_NPU_OPS` | wheel 构建的算子名单，空值为全量。单算子目标为 `flash_kda_cp_fwd`。 |
| `ASCEND_HOME_PATH`、`SHMEM_ROOT` | Host 库编译使用 CANN SDK 及配套 SHMEM 1.7.0。配置 SHMEM 后才启用此算子。 |
| `FLA_KCP_A5_RDMA_BACKEND` | A5 构建选项，默认从链接的 SHMEM 构建信息读取。支持 XSCALE/HNS_1825。冲突时报错。 |
| `FLA_KCP_PROFILE_STAGE` | 构建时为 1 打开 Scan 打点，缺省关闭。 |
| `FLA_KCP_SCAN_L1_SUMMARY` | 构建时缺省使用 L1 摘要，设为 0 使用 GM 摘要基线。 |
| `FLA_KCP_SCAN_PREPARE_RECEIVER`、`FLA_KCP_SCAN_PREPARE_MTE_CONTROL` | 试验构建可提前准备接收端，后一个开关依赖前一个开启。默认关闭。 |
| `FLA_KCP_SCAN_REUSE_TAIL` | 构建期试验，值为 1 时复用符合条件的尾段。默认关闭。 |
| `FLA_KCP_SCAN_SCORE_OVERLAP`、`FLA_KCP_SCAN_RELEASE_DELTA`、`FLA_KCP_SCAN_EARLY_WU` | L1 摘要的试验流水选项，默认关闭。DELTA 依赖 SCORE；EARLY_WU 按现有 SCORE 开关条件生效。 |
| `FLA_NPU_KCP_EXCHANGE_MODE`、`FLA_NPU_KCP_SHMEM_ENGINE` | 建 session 时读取，默认 `all_gather_em` 和 `mte`。各 rank 需一致，非法值会报告。 |
| `FLA_NPU_OP_API_LIBS`、`FLA_NPU_OP_API_LIB` | 既有 OPP 库定位设置，预检优先使用 wheel 的运行时库列表。 |

## 验证矩阵

连续单序列与 packed 分片，无通信和跨批次窗口复用，AllGather/Scan，
可选末态与前向缓存，跨步 NTD，以及非整 chunk 尾部。支持范围和实际
运行证据见 [接口](api.md) 和 [验证](validation.md)。
