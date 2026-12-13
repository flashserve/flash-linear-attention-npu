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

入口解析 tiling，以 MIX AIC 1:2 启动。Host tiling 选择工作组数、控制组和输入 stride，
并算 arch22 的系统及用户 workspace。arch35 根据五个输入的实际 stride 选加载路径。
符合 head-major 连续条件时用 TilingKey 1，通过编译期去掉通用 stride 分支。
TilingKey 0 保留通用布局与 arch22 路径。两条加载路径共用分核、窗口流水和通信协议。

Arch35 的本地窗口由 KCP 自己实例化。KCP 调度器确定当前本地段、head、入口状态及缓存地址，
分别向 AIC 和 AIV 下发同一组窗口。窗口代码保留 chunk32 的 128-token 窗口和两对 chunk 的供数方式。
摘要和真实前向共用 KCP 的准备原语，分别推进 FP32 仿射摘要和真实状态。
推理时，始于本 rank 且向下游延续的尾段先从零态完成真实前向，用末态作为 E，写零 M。
下游以该段的 E 初始化前缀。当前 rank 的后续调度跳过已写输出的尾段。
如果尾段本身接续上游，或调用要求保存反向缓存，则保留摘要阶段与真实前向阶段。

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

### 按需直发与收发槽复用

连续等分下，本卡首段接收 `[rank-pre, rank)` 内的摘要，本卡尾段发送给
`(rank, rank+post]`。完整的本地序列可以在传输期间先算。真实初态仍按逻辑来源
从前到后合成。出站尾段和入站首段可以属于不同序列。

`all_gather_pruned_em` 只裁剪载荷，保留原有全组 READY/FREE。
`ptp_direct_em` 的发送、接收等待和归还 FREE 都只覆盖本批实际依赖边。
本卡的 pre 和 post 都为零时，直接执行本地调度，照常写本轮完成标记。

两个策略沿用 AllGather 的来源槽和信号位置，每个槽用 FREE 标记复用权，
READY 指明当前调用代次。跳过的边不改其槽和信号，重新使用时等待已有 FREE，
按本次 epoch 验证 READY。窗口在 session 建立时分配，按 rank 和 head 容量确定。

## 构建及运行期开关说明

| 开关 | 缺省和范围 |
| --- | --- |
| `FLA_NPU_OPS` | wheel 构建的算子名单，空值为全量。单算子目标为 `flash_kda_cp_fwd`。 |
| `ASCEND_HOME_PATH`、`SHMEM_ROOT` | Host 库编译使用 CANN SDK 及配套 SHMEM 1.7.0。配置 SHMEM 后才启用此算子。 |
| `FLA_KCP_A5_RDMA_BACKEND` | A5 构建选项，默认从链接的 SHMEM 构建信息读取。支持 XSCALE/HNS_1825。冲突时报错。 |
| `FLA_KCP_PROFILE_STAGE` | 构建时为 1 打开 Scan 打点，缺省关闭。 |
| `FLA_KCP_SCAN_L1_SUMMARY` | 构建时缺省使用 L1 摘要，设为 0 使用 GM 摘要基线。 |
| `FLA_KCP_SCAN_PREPARE_RECEIVER`、`FLA_KCP_SCAN_PREPARE_MTE_CONTROL` | 试验构建可提前准备接收端，后一个开关依赖前一个开启。默认关闭。 |
| `FLA_KCP_REUSE_ZERO_TAIL` | A5 推理默认复用零初态的出站尾段。设为 0 可复测两遍路径。 |
| `FLA_KCP_SCAN_SCORE_OVERLAP`、`FLA_KCP_SCAN_RELEASE_DELTA`、`FLA_KCP_SCAN_EARLY_WU` | A5 L1 摘要的流水选项。默认开启 SCORE 和 DELTA，AIC 提前计算下一对 chunk 的 K/K 得分，AIV 在窗口缓冲可覆盖后提前放行 Delta。设为 0 可分别关闭。EARLY_WU 默认关闭。 |
| `FLA_NPU_KCP_EXCHANGE_MODE`、`FLA_NPU_KCP_SHMEM_ENGINE` | 建 session 时读取，默认 `all_gather_pruned_em` 和 `mte`。默认只裁 E/M 载荷，保留全组 READY/FREE。通信策略取值见接口说明，各 rank 需一致。 |
| `FLA_NPU_OP_API_LIBS`、`FLA_NPU_OP_API_LIB` | 既有 OPP 库定位设置，预检优先使用 wheel 的运行时库列表。 |

## 验证矩阵

连续单序列与 packed 分片，无通信和跨批次窗口复用，AllGather/Scan，
可选末态与前向缓存，跨步 NTD，以及非整 chunk 尾部。支持范围和实际
运行证据见 [接口](api.md) 和 [验证](validation.md)。

## Gate 模式和状态导出

显式开启有界 raw gate、核内 Q/K L2Norm 和 beta sigmoid 时，arch35 保留窗口流水。
默认预计算输入和混合激活配置走 arch22、arch35 共用的 chunk32 WY 路径。
准备阶段按各开关直接搬入 Q/K 和 beta 或在窗口内应用对应变换，出站摘要和真实前向使用同样的变换。每个工作组使用固定的 GM 槽，存活范围为一个 ping/pong
bank 内的两块 chunk，容量约为每组 802 KiB，不随本地序列长度增长。A5 通用路径
的 ACLNN 工作区还包含生成的 MIX 入口使用的 16 MiB 系统保留空间。连续 head-major
的显式有界路径使用独立 tiling key，仍只使用会话已有的 scratch。相对衰减
按有效三角元素累计 `sum(g[j+1:i+1])`，再取指数并计算 QK/KK。非正逐步 gate
保证这个指数的实参非正，避免先求瞬时倒数指数，再乘另一个趋近零的因子。
Softplus 使用 `max(x,0) + log1p(exp(-abs(x)))`，FP32 执行。

通信和递推状态保持 K-first。V-first 写回时，两个 AIV 分别转置自己拥有的 K
半幅并写入外部张量的不重叠列。arch35 转置使用在两个临时槽之后的一个 256 B UB 行，
在下一行覆盖之前等待 MTE3 消费。arch22 在已分配的状态向量 UB 中按 16×8
矩形分块转置。仅导出 `h` 的调用沿本地 chunk 入口写入，训练保存策略独立决定
其余缓存是否写出。
