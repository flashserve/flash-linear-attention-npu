# FlashKdaFwd 分块计算与调度

## 分块递推

每个值头 `hv` 使用查询头 `floor(hv / (HV / HK))`。沿时间轴以 32 个 token 为一块，固定 `K = V = 128`。
以下用 K、V 顺序表示状态 `H`。令 Q、K 和 β 为按[接口约定](api.md)处理后的输入，
γ 为块内对数门值的逐通道前缀和，`last` 指向块内最后一个有效 token。

对第 i、j 行，先逐通道用 `exp(γ[i] - γ[j])` 加权，再做内积。
`Aqk` 取 Q、K 加权内积的下三角部分并乘以 scale。
`L` 取 K、K 加权内积的严格下三角部分并逐行乘以 β。块内计算为

```text
Akk    = inverse(I + L)
qg     = Q * exp(γ)
kg     = K * exp(γ[last] - γ)
w      = Akk @ (K * β * exp(γ))
u      = Akk @ (V * β)
v_new  = u - w @ H
attn   = scale * (qg @ H) + Aqk @ v_new
H_next = exp(γ[last]) * H + transpose(kg) @ v_new
```

矩阵乘使用 BF16 输入、FP32 累加。递推状态 `H` 与状态增量 `deltaH` 在所有路径（常规路径与小 B*H 路径）中均保持 FP32 精度更新，写出终态时才按需转换类型。

## 双路径任务调度（共 5 个 TilingKey）

通过 `(SAVE_CACHE, GENERAL_GATE, SMALL_BH)` 三个模板参数共实例化 5 个 TilingKey：

1. **常规路径 Path A (`SMALL_BH = 0`, 4 个 TilingKey)**：
   - Host 优先配对共享 Q/K 的值头，按块数和流数的乘积降序稳定排序并均衡分配至各核（最多 1000 条 32 字节任务记录）。
   - 每条流使用 **5-slot 环形缓冲 + 4-chunk lookahead 零等待流水**：稳态迭代 `c` 中，AIV 连续执行 `S0(c+4) + 融合 ||M||_∞ 门控 S2(c+2) -> 双 Tile 错峰 BG2 S6(c)`（`safe_gate` 全程异地零冲突、`VExp(expMinus, expPlus)` `BG3 <- BG1` 异地执行、`exp(anchor - γ)` 通过单次 `VRec` 省去二次 `RowVecSub + VExp`、`Init` 预构建 `GatherBetaStrideUb`、流基址指针与 slot 地址循环外缓存、提前预取下一块 `gCum`、在 `v_b` 阶段提前排空 `Qg/Kg/Kbg` MTE3 使 `S6` 两个 32 KiB `deltaH` 突发零等待发射、双流拆分 `Delta0/1 + H0/1`），AIC 同步执行 `FwdH(c) -> S1(c+3) -> PreFwdH(c+1)（自适应 L1 闭环 C_Inv + w/u）-> 延迟 gAttn(c)`。
   - **自适应 `||M||_∞ <= 0.50` 门控的 L1 闭环 4-stage Cube 欧拉求逆 + 精确 FP32 兜底**：推理路径（`SaveKey=0`，覆盖 Path A 与 Path B）中，AIV 在 `S2` 通过单指令 `vcadd` + `vcmax` 计算严格下三角矩阵 `M = -β * L` 的精确算子范数 `||M||_∞ = max_i Σ_{j<i} |M_{ij}|`：
     - 当 `||M||_∞ <= 0.50`（>99.9% 常规块，数学上严格保证 4 步欧拉展开截断误差 `||(I-M)^{-1} - P_8||_∞ <= 0.50^16 / 0.50 = 3.05e-5 << BF16 ULP 3.9e-3`）时，将 32×32 求逆完全卸载至 AIC 片上 L1/L0C 闭环 4 阶段合批完成（`M^2 -> (P_2, M^4) -> (P_4, M^8) -> P_8`），彻底释放 AIV Vector 瓶颈并大幅提升 `aiv_vec_ratio`；
     - 当 `||M||_∞ > 0.50`（强相关 key / 慢衰减 / `allow_neg_eigval` 等病态块）或训练缓存路径（`SaveKey=1`）时，自动无缝回落至 AIV UB 内紧缩 496 项下三角 `vgather` + 互质 40-float 步长的精确 FP32 前代求逆（支持同核双流及 Path B 跨核分别走快/慢路径），确保与 V2 同级数值稳定性（零 NaN/Inf）。
     - 推理路径中 AIC 在片上 L1/L0C 直接融合 `v_new = u + w @ H` 并直接写出 `attn`（BF16）和 `deltaH`（FP32），省去中间 S4 及 GM 往返。
   - **跨 Task 流水无缝衔接（Inter-Task Pipeline Linking）**：同核连续 Dual-Stream 任务在末 4 块提前预跑下一任务的 `S0(0..3) / S1(0..2) / S2(0..1) / PreFwdH(0)`，消除多任务间的 prologue/epilogue 气泡。
   - **单流任务 2-AIV 并行切分**：当核上分配到单流长序列任务且无需写回 `chunk_states` 时，同核两个 AIV 按奇偶块分担 `S0/S2` 并按 `K` 维上下 64 行切分常驻 UB 的 FP32 状态，复用全部 10 个槽位且不增加 TilingKey 或工作空间；AIC 在空闲 L0C 区（`[20480, 24576)` / `[28672, 32768)`）隔离执行 `C_Inv / w / S1` 消除 `gDh0` 的 `FIX_M` 等待，AIV 在 `fast32 S0` 中点均衡切入 `Mid-S0 S6_Half(c0)`。

2. **泛化小 B*H 多核路径 Path B (`SMALL_BH = 1`, 1 个 TilingKey)**：
   - 所有核数与分核比例均由硬件平台信息（`activeAic = min(GetCoreNumAic(), GetCoreNumAiv() / 2, kMaxCores)`，支持最高 64 AIC 核）动态计算：当推理场景流数 `S_streams = N * HV` 满足 `1 <= S_streams < activeAic / 2` 且最大块数 `>= 16` 时自动路由。
   - 基于实测吞吐代价模型在二维空间 `(P_time >= 1 任意整数时间分段, vBands ∈ {1, 2, 4, 8})` 自动求解最优分核：`consumerAic = S_streams * P_time * vBands`、`scoreAic = activeAic - consumerAic`、`prodAiv = 2 * activeAic - consumerAic`；当 `minSeqChunks >= 96` 且 `P_time >= 2` 时，各段带自适应 `12..32` 块预热并行推进，段边界做 FP32 精确校验（误差 `<= 1e-5` 零修复直接退出；慢衰减场景误差 `> 1e-5` 自动触发精确单核修复），自动适配任意核数服务器：
     - **Consumer MixBlocks (`S_streams * P_time * vBands` 核)**：AIC 双缓冲执行 Phase A（先搬 `Akk/P1` 并在无冲突 `l0c[20480, 24576)` 内与 `Kbg/Vb/Kg/Qg/Aqk` MTE2 重叠完成 `C_Inv` 与 `w`，消除 `deltaH` `FIX_M` 等待）与 Phase B 分带 `v_new/o_inter/deltaH/attn`；`subIdx=0` 的 AIV 在 UB 常驻分带 FP32 状态 `H_band[128, vCols]` 并做上下半带流水更新；`subIdx=1` 的 AIV 加入生产者池（或 `TwoAivCons=1` 时通过硬件 FFTS+ 协同更新状态）。
     - **Score MixBlocks (`activeAic - consumerAic` 核)**：AIC 执行机会式双流合批 `64×32×128` Score GEMM；两个 AIV 全部作为生产者。
     - **Producer AIV 池**：以 16-slot 共享环和 128 字节对齐的跨核 epoch 标志异步推进 `S0(cur) + ||M||_∞ 门控 S2(prev)`（`||M||_∞ <= 0.50` 卸载求逆至 Consumer AIC，否则原地精确 FP32 兜底），利用空闲 UB `[50, 62) KiB` 常驻多头 `dtBias/exp(A_log)` 参数缓存（最多 24 头）消除跨段切头时的 GM 重复读取与标量重建，并将 `S2(prev)` 与 `S0(cur)` 异步 `v_b` MTE3 重叠后合为单次 `DataSyncBarrier<DDR>()` 发布（同时将 `invMode` bit-pack 进 `SmallSolveEpochPtr` 消除每块 1 次 uncached DDR 读），支持定长/变长、GVA、非对齐尾块及 KV/VK 状态布局。

## 资源

每个 AIV 使用 192 KiB UB（寄存器/Bank-Group 错峰排布避免冲突）。
- Path A 每核工作空间为 10 个 256 KiB 槽位 + 512 B `I_16` 常量（约 2.5 MiB/核；20 核约 50 MiB，24 核约 60 MiB）。
- Path B 工作空间按实际分段数 `numSegs = S_streams * P_time` 与核数动态计算：128B 对齐标志区 `Align512(numSegs * 24 KiB + consumerAic * 512 B)`、每段 `16 × 84 KiB` 共享环及每 Consumer 核 `256 KiB` 私有缓冲（含 FP32 边界状态与修复槽）。
- Host 将系统工作空间计入 200 MiB 上限。
