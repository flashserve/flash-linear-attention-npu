# 910B3 普通 GLM RecoverSSM Verify 融合递推

## 适用路径

模型通过 `npu_glm_kda_recover_ssm` 进入。输入投影、两个独立的二级投影、四抽头 SiLU 卷积和输出投影沿用原有实现。满足有界 decay、默认请求行、两份 BF16 派生缓存齐备、关闭原始 gate 写回、checkpoint 与记录连续时，调用 `GlmKdaVerifyFused`。显式记录行、其它记录组合及不连续缓冲使用通用实现。按算子筛选的小包可独立选择是否包含融合内核。

## 基线与候选

基线提交 `683fd3d` 用设备算子做 Q/K 归一化及 decay，每个 head 拆为 8 个 V 行块。递推返回 token 顺序的 correction 和 BF16 输出，Python 依次将四份记录按请求行重排，再执行 gated RMSNorm。B=1、S=6、N=64 的 core0 轨迹包含 1,588 条 BAR，整层存在多次中间 GM 读写和 kernel 启动。

本候选让一个 AIV 处理一个请求的一整个 head。每个循环任务将 `state[V,K]` 一次载入 UB，其 FP32 状态占 64 KiB。点积暂存占 32 KiB，并复用为 BF16 初始状态的加载缓冲。余下 16 KiB 承载行归约、norm、gate 和记录暂存。UB 合计 112 KiB。FP32 和 BF16 checkpoint 分别使用 tiling key 0 和 1。多个任务按 AIV 编号循环分配。

## 数据流

1. 按物理页读 checkpoint，每个 head 加载一次 bias、gamma 和 A。按设备前缀的实际长度处理请求。
2. 读取卷积后的 BF16 Q/K/V，两级投影生成的 raw gate 与输出门。对 Q/K 做 FP32 L2 归一化，Q 再乘 `1/sqrt(128)`。零向量保持为零。计算逐通道 decay。
3. 在 UB 内完成状态衰减、与 K 的点积、correction、外积更新及与 Q 的点积。按模型舍入到 BF16 后，在本 head 内做 FP32 gated RMSNorm 并转回 BF16。
4. correction 按 `[request,head,position,:]` 原地写 FP32，原始 K、归一化 K、decay 各按 BF16 写入模型缓存。普通 Verify 仅读 checkpoint。空页与尾部 padding 的输出为零，非活动位置及原始 gate 半区保留。
5. 使用 BF16 输出投影生成 rank-local 结果，写入调用方传入的 `out`。

融合路径直接从合并输入投影的 BF16 输出读取 beta，在内核内计算 sigmoid。同一 head 的输出门与 beta 共享一次向量 sigmoid。每个 head 从 `A_log` 计算一次 FP32 指数并在当前请求内复用。卷积后的图尾 padding 由 Verify 的输出清零逻辑覆盖。

模型性能目标为 B=1 至 50 的每个整数 batch 在同一设备上达到 `Triton 整层 P50 / FLA 整层 P50 ≥ 2.0`。同时报告逐点加速比的等权平均，以及各 batch 等频时的总耗时比。单层包括四个投影、卷积、Verify、记录和输出缓冲写入，Commit 单独验精度。按 [CATLASS C++ 调优工作流](https://gitcode.com/cann/cannbot-skills/pull/1651) 逐个 batch 比较，通过数值验证后再列入性能结果。

在 N=64、4≤B≤50、BF16 checkpoint 和八行卷积历史的热路径上，合并输入投影完成后，辅助 NPU stream 执行 decay 和输出门的两个二级投影，主 stream 同时执行卷积。两条 stream 在递推前汇合。输入、权重和结果都记录实际使用它们的 stream，保证异步存储生命周期。初次调用直接处于图捕获、辅助 stream 尚未创建时，沿用串行调度。

模型在权重加载时已保存 `[4,3P]` 的 BF16 卷积 taps。支持 `conv_taps` 的 FLA 入口直接复用该缓冲，权重重载时由模型原位更新。仅传原有 FP32 卷积权重的调用继续从权重生成 BF16 taps。六步短窗卷积覆盖 B=1 至 50，卷积和递推分别在设备上处理负页号和越界物理页。

## 六步窗口的 Cube 路径

当 checkpoint 为 BF16、记录容量为 6，且 N=64 或 B≥8 时，tiling key 2 使用 CATLASS AIC/AIV 混合核。设第 t 步逐通道衰减为 dₜ，初始状态为 H₀。AIV 按窗口批量读取 Q/K、归一化并计算衰减。对归一化的 kₜ 以及乘过比例系数的 qₜ，先逐通道乘从第一步到 t 的累计衰减，再分别拆成 BF16 高位和 BF16 舍入残差。一个六步窗口生成 24 行探针。Cube 完成一次 `[24,128] @ [128,128] → [24,128]`，FP32 累加得到 H₀ 在这些探针上的投影。行分别对应 token、Q/K 和高低位。

前面 token 对当前步的贡献通过两组短系数计算。对 j<t，先将 kⱼ 逐通道乘从 j+1 到 t 的衰减，再分别与 kₜ、qₜ 点积，得到标量 cᴷ、cᑫ。按 t 顺序从 checkpoint 的 K 投影及先前 correction 重建预测 V，计算当前 correction。当前步输出由 checkpoint 的 Q 投影和截至当前步的 correction 加权和组成。普通 Verify 全程只读 checkpoint，实际 Commit 直接消费按请求行写出的记录。

一个工作区槽为 18,432 字节，保存 BF16 探针和 FP32 投影。每个 AIV 在 UB 中保留回代系数；超过 128 份时每个 GM 槽另外使用 384 字节。默认组宽为每个 Cube 核 8 个任务。N=64 且任务数覆盖三个普通组时启用流水，其它 head 数沿用 B≥48 的启用条件。对于 N=64 且能填满至少 8 个宽组的长流水，每个 Cube 核处理 12 个任务。20 个 Cube 核的 910B3 在 B=8 开始流水、B=30 开始使用宽组。三组循环复用 GM 槽，B=50 时共 720 槽，工作区为 13,271,040 字节。运行时长度超出六步窗口的请求走直接递推。

满六步时 Q 与 K 在 UB 连续排列，将 12 行的平方和、规约和行缩放合在一次向量处理中，Q 的前六行额外乘以 `1/sqrt(128)`。不足六步按各自有效行归一化。

每个 token 的前缀衰减生成连续的 K/Q 探针。整个窗口一次转换 BF16 高位并计算 FP32 残差，再由两条带步长 DMA 交错写入高低位，保留 Cube 的输入行顺序。窗口内的归一化系数、beta 和历史 correction 的标量系数以向量广播传给逐行乘法。零范数行使用除数 1。N=64 时，六步 beta 通过一条带步长 DMA 连续取回。

卷积的 DS 布局使用请求行打包。模型允许物理页 0 参与这一布局的卷积，空请求和负页号须跳过。打包时给无效请求保留独立空槽，只向有效页回写。递推和记录依旧使用各自的页号与请求行规则。

## 910B3 单层普通 Verify 性能

在 CANN 9.2.0、PyTorch 2.7.1、torch_npu 2.7.1.post5 上，使用模型原有 ND BF16 权重。T 是实际 token 总数。满足连续布局等条件时，32<T<128 且 T 不能被 16 整除，输入与输出投影采用单组 grouped GEMM；128≤T<160 且 T 不能被 16 整除时仅切换输出投影。两条分支都读取模型当前的权重，无需另外常驻预打包副本。

两张 910B3 分别测量 TP=1、H=4096、64 个头、Dk=Dv=128、每请求 6 个有效 token 的完整模型单层 Verify。每个 B 和后端预热后各计 25 次图回放，以同轮的 Triton P50 除以 FLA P50。精度另外执行原模型 Commit。性能轮使用可复用 BF16 卷积 taps 的模型提交 `afbebdd`，FLA 计算代码为 `cd1500c`。两张卡各有 43/50 个 B 达到 2×，未达的是 B=1–6、8。同一 B 的各后端 P50 先对两卡取均值，再按 50 个 B 统计，逐点加速比均值为 2.237×，等频总时延比为 2.306×。

![910B3 普通 RecoverSSM Verify 对 Triton 的逐 batch 加速比](glm-verify-910b3-speedup.png)

[每卡逐点 P50 及加速比数据](glm-verify-910b3-speedup.csv)

## 验证范围

对照同一版模型的 Triton Verify 和 Commit，覆盖随机权重、小范数 K、两种 checkpoint dtype、变长、异序页、空页、图尾 padding、显式记录行与 `out` 别名。在 TP=1、H=4096、N=64、D=128、S=6 下逐点比较 B=1 到 50 的单层整图耗时。每次测量前恢复卷积历史，轮换三条路径的顺序。指令分析对齐 B=1 的 910B3 core0，通过 `msprof op simulator` 保存 trace。
