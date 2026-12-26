# FlashGdnGrad 方案设计

方案设计规则版本：`V2`

完整公开接口、输入输出签名、支持范围与错误码见 [`docs/api.md`](api.md)，本文不再重复。

---

## 1. 目标

### 1.1 融合范围与完整调用链

`FlashGdnGrad` 是面向 Atlas A2/A3（`DAV_2201`，`ascend910b` / `ascend910_93`）的 `chunk_size=32`、Head 维度切分单 kernel 大融合 Gated Delta Rule 反向算子：

```text
Python: fla_npu.ops.ascendc.flash_gdn_grad / npu_flash_gdn_grad
  -> Stable-ABI: stable_flash_gdn_grad.cpp (零参数拦截，直接透传)
  -> L2 ACLNN: aclnnFlashGdnGradGetWorkspaceSize / aclnnFlashGdnGrad (完整参数校验 + errmsg 上报)
  -> L0 Exec: l0op::FlashGdnGrad (可选输出占位与 cu_seqlens_cpu 转换)
  -> Kernel: FlashGdnGrad (arch22 单 AIC+2×AIV MixKernel，内含重计算/缓存消费 + ReWY + Gram-Free 反向)
```

### 1.2 模型 Case、基线与性能目标（Atlas A2 `Ascend 910B3`，CANN 9.3.0）

统一口径基线来自 commit `d5980e379` 实测（详见 `info/perf_result/chunk_gated_delta_rule_bwd_a2_baseline_report.md`）：`q/k/v/do=bf16`、`g/beta=fp32`、`warmup=5, iters=20`（Event）及 `warmup=3, iters=5`（`msprof` `Task Duration(us)` 中位数），目标为 `<= 0.8x` 原生算子耗时且 tiling workspace `<= 200 MB`。

| Case | 场景 | B | HK / HV | T | K / V | 布局 | 原生基线 Event (ms) | 原生 Kernel Sum (ms) | 0.8× 目标 (ms) | 原生 Workspace (MB) | 本方案理论 Workspace (MB) |
| --- | --- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 定长 | 1 | 16 / 32 | 8192 | 128 / 128 | BSND | 5.472 | 5.275 | **4.377** | 823 | **~71** |
| 2 | 定长 | 2 | 8 / 16 | 16384 | 128 / 128 | BSND | 10.289 | 10.113 | **8.232** | 1,526 | **~75** |
| 3 | 定长 | 4 | 4 / 8 | 32768 | 128 / 128 | BSND | 20.409 | 20.315 | **16.328** | 2,930 | **~83** |
| 4 | 变长 | 1 | 16 / 32 | 16384 | 128 / 128 | TND | 9.972 | 9.815 | **7.978** | 1,556 | **~54** |
| 5 | 变长 | 1 | 16 / 48 | 16384 | 128 / 128 | TND | 14.068 | 14.220 | **11.254** | 2,226 | **~54** |
| 6 | 变长 | 1 | 16 / 128 | 16384 | 128 / 128 | TND | 34.945 | 34.679 | **27.956** | 5,401 | **~54** |

### 1.3 可达性分析

- **计算量**：以 `C=32, K=V=128` 计，ReWY 将 7 次 WY 矩阵乘减至 3 次，Gram 消除省去 $KK^\top$ 门控矩阵乘，再合并共享操作数的 GEMM（`[P;dO]@S^T`、`[P;dO]@R^T`、`[Gamma_q;Gamma_k]@k_hat`、`[Q_g;-E_c]^T@[dO;P]`、`[ACq,A^T]@[dO;rK_dH]`），每 32-token chunk 反向约 8.64M FLOPs + 前向重算约 2.62M FLOPs = 11.26M FLOPs。Case 6（65,536 chunks）总计 ~738 GFLOPs，在 Ascend 910B3（280 TFLOPS BF16 峰值，按 25% 有效算力估）下计算下界 ~10.5 ms（远低于 27.96 ms 目标）。
- **访存与 Workspace**：消除原生 5 次全局 `Transpose`（最高 2.05 ms）及 5.4 GB 全局中间张量读写；每核活跃工作集仅 `1.9 ~ 4.2 MiB`（20 核总计 `38 ~ 67 MiB`，含 16 MiB 系统 workspace 恒 `<= 100 MiB << 200 MiB`），可完整驻留 A2 L2 Cache，主 HBM 流量降至仅输入+输出（Case 6 约 2.1 GB，理论带宽下界 ~2.1 ms）。

---

## 2. Stage 0–N 完整详设

### 2.1 全局符号、硬件上限与任务域

- **硬件上限（Atlas A2 `DAV_2201`）**：`L1 = 1024 KiB`，`L0A = 64 KiB`，`L0B = 64 KiB`，`L0C = 128 KiB`，每 AIV `UB = 192 KiB`（每 AIC 绑定 2 个 AIV，`subBlockIdx ∈ {0, 1}`），`FFTS_MAX_FLAG = 15`。
- **块与维度常量**：`C = 32`（chunk token 数），`K, V ∈ {16, 32, ..., 128}`（均满足 32B DMA 块与 16×16 Cube 分形对齐），`G = HV / HK`。
- **任务域与分核（R20）**：
  - 按 `(seq, hk)` 组织工作项（`Nwork = Nseq * HK`），每个工作项内由同一 AIC + 2×AIV 顺序遍历 `g = 0 .. G-1` 对应的 `hv = hk * G + g`：
    - **确定性保证**：每个 `(seq, hk)` 仅由一个核写入 `dq[seq, :, hk, :]` / `dk[seq, :, hk, :]`（`g=0` 直写，`g>0` 读回累加后写回），完全消除原子加。
    - **负载均衡代入（Case 6：`Nseq=16, HK=16, HV=128, G=8`）**：`Nwork = 256`，`blockDim = min(20, 256) = 20`，每核 12~13 个 `(seq, hk)`（96~104 个 head-seq），13 个 wave，无明显尾核失衡。
    - **负载均衡代入（Case 1~3：`Nseq*HK = 16, G = 2`）**：`Nwork = 16`，`blockDim = 16`，每核 1 个 `(seq, hk)` = 2 个 head-seq，与按 `HV` 拆核（`ceil(32/20) = 2` wave）关键路径完全一致，且省去 GVA 归约和一半 `q/k` 访存。
  - 若 `use_gate_in_kernel=True` 且 `Nseq > 1`，每核在私有 `ws_da_db[core, hv]` 累加 `dA_log/dBias`，全部任务结束后 `SyncAll()`，由 Core 0 按 `core = 0..blockDim-1` 确定性归约写出。
- **2 级分段 Checkpoint（保证 Workspace `<= 200 MB`）**：
  - 记单序列最大 chunk 数为 `maxSeqChunks = ceil(maxSeqLen / 32)`。
  - 取窗口大小 `segChunks = min(maxSeqChunks, 64)`，最大检查点数 `maxCkpt = ceil(maxSeqChunks / segChunks)`（当 `maxSeqChunks > 4096` 时自动缩放 `segChunks` 使 `blockDim * perCoreBytes <= 176 MiB`）。
  - 对 `maxSeqChunks <= 64`（如 Case 4/5/6，`L=1024, nc=32`），仅 1 段，零分段重算；对 `maxSeqChunks > 64`（如 Case 1/2/3），Pass 1 沿序列前扫仅在每段首 chunk 存 FP32 状态 `S` 到 `ws_ckpt_S`（末段同步写入 `ws_win_*` 避免末段重算），Pass 2 逆序逐段重放该段 `<= 64` chunks 填充 `ws_win_*` 后执行逆向 ReWY 扫描。
- **非连续 `q/k/v` 支持（含尾轴非连续）**：
  - Host 将 `q/k/v` 的 4D 逻辑步长 `(batchStride, tokenStride, headStride, dimStride)` 写入 TilingData。
  - 当 `dimStride == 1` 时，AIV 用 `DataCopyPad` 按行批量搬入 UB；当 `dimStride != 1` 时，AIV 在 UB 内按元素 stride 采集为连续 `[16, K/V]` 后再写出至 `ws_scratch`，Cube 永远只读连续块，零额外 GM workspace。

### 2.2 Stage 概览表

| Stage | 执行单元 | 功能 | 主要空间 |
| --- | --- | --- | --- |
| Stage F0 (Vector) | AIV0/AIV1 | 加载 `k, v, g, beta`（支持任意步长），执行 L2Norm、gate 激活、32-token cumsum、beta 激活，将 `S_fp32` 转为 `S_bf16` | UB `[0, 128) KiB`，写 `ws_scratch` / `ws_win_S` |
| Stage F1 (Cube) | AIC | 若 `Akk==None` 计算 `KK = k_hat @ k_hat^T`；计算 `KS = k_hat @ S_bf16` | L1 `[0, 64) KiB`，L0A/B/C 单 tile |
| Stage F2 (Vector) | AIV0/AIV1 | 核内 32×32 单位下三角求逆 `A=(I+L)^-1`（或读外部 `Akk`）；算 `R_rhs = beta*(v - gamma*KS)` 与 `F = r*k_hat` | UB `[0, 128) KiB`，写 `ws_win_A` / `ws_scratch` |
| Stage F3 (Cube) | AIC | 计算 `R = A @ R_rhs` 与 `dS = F^T @ R` | L1 `[0, 64) KiB`，写 `ws_win_R` / `dH_delta` |
| Stage F4 (Vector) | AIV0/AIV1 | 更新 `S_fp32 = lambda * S_fp32 + dS`（并与下一 chunk F0 合并减少同步） | UB `[0, 112) KiB` |
| Stage B0 (Vector) | AIV0/AIV1 | 加载 `q, k, v, dO` 及本 chunk `gc_meta`（或 `disable_recompute` 缓存），转 `dH_fp32 -> dH_bf16` | UB `[0, 128) KiB`，写 `ws_scratch` |
| Stage B1 (Cube) | AIC | 若 `Aqk==None` 算 `QK = q_hat @ k_hat^T`；算 `K_dH = k_hat @ dH_bf16` 与 `R_dH_T = R @ dH_bf16^T` | L1 `[0, 96) KiB` |
| Stage B2 (Vector) | AIV0/AIV1 | 构造下三角 `Cq`（或读外部 `Aqk`），算 `r_K_dH = r * K_dH`，拼接 `[dO; r_K_dH]` | UB `[0, 128) KiB` |
| Stage B3 (Cube) | AIC | ReWY #1 合并发射：`ACq = A^T @ Cq^T`，`P = [ACq, A^T] @ [dO; r_K_dH]` | L1 `[0, 64) KiB`，写 `P_fp32` |
| Stage B4 (Vector) | AIV0/AIV1 | 写输出 `dv = beta * P`，算 `db_write = <v, P>`，拼接 `[P; dO]` 与 `[Q_g; -E_c]` | UB `[0, 128) KiB` |
| Stage B5 (Cube) | AIC | ReWY #2/#3 + 状态梯度合并发射：`[PS_T; dO_S_T] = [P; dO] @ S^T`，`[PR_T; dO_R_T] = [P; dO] @ R^T`，`dH_delta = [Q_g; -E_c]^T @ [dO; P]` | L1 `[0, 128) KiB` |
| Stage B6 (Vector) | AIV0/AIV1 | 构造 `[Gamma_q; Gamma_k]` 与 `betaK = beta * k_hat`，算 `state_dot = lambda * <S, dH>_F`，更新 `dH_fp32 = lambda*dH_fp32 + dH_delta` | UB `[0, 144) KiB` |
| Stage B7 (Cube) | AIC | 块内收缩：`[A_Q; A_K] = [Gamma_q; Gamma_k] @ k_hat`，`B_Q = Gamma_q^T @ q_hat`，`B_K = Gamma_k^T @ betaK` | L1 `[0, 96) KiB` |
| Stage B8 (Vector) | AIV0/AIV1 | Gram-Free 合成 `dq, dk, dg, dbeta` 及 `dA_log/dBias` 局部累加，按 L2Norm/gate/beta 链式法则还原并确定性写回 GM | UB `[0, 160) KiB` |

### 2.3 L1 / UB 绝对地址与 Workspace 分区

#### A. Per-Core GM Workspace 分区（32B 对齐，按 `core = 0..blockDim-1` 独立切分）

```text
coreBase = core * coreStrideBytes
[0,                 ckptBytes)       ws_ckpt_S     : [maxCkpt, K, V] FP32 (segment boundary checkpoints)
[+ckptBytes,        +winSBytes)      ws_win_S      : [segChunks, K, V] BF16 (incoming S_c per chunk in active window)
[+winSBytes,        +winRBytes)      ws_win_R      : [segChunks, 32, V] BF16 (correction R_c per chunk in active window)
[+winRBytes,        +winABytes)      ws_win_A      : [segChunks, 32, 32] BF16 (A_c = (I+L)^-1 per chunk in active window)
[+winABytes,        +winMetaBytes)   ws_win_meta   : [segChunks, 8, 32] FP32 (G, gamma, r, beta_eff, g_step, dg_gate, db_act, rstd)
[+winMetaBytes,     +scratchBytes)   ws_scratch    : ~544 KiB 固定大小 per-chunk AIC<->AIV 交换区（含 S_fp32, dH_fp32, dH_bf16, dH_delta, q_hat, k_hat, v, dO, A_bf16, Cq_bf16, KK/QK, KS, P_fp32, P_dO, PS_dOS, PR_dOR, R_dH, Gamma_qk, betaK, AQ_AK, BQ, BK, Qg_negE, db_write, state_dot）
globalReduceBase = blockDim * coreStrideBytes
[globalReduceBase,  +2*blockDim*HV*4) ws_da_db     : FP32 确定性归约区 (dA_log / dBias)
```

#### B. AIC L1 绝对半开区间（容量 1024 KiB，最大占用仅 128 KiB）

```text
L1[0,   32) KiB : OpA 矩阵区（最大 [64, 128] BF16 = 16 KiB，或 [128, 64] BF16 = 16 KiB）
L1[32,  96) KiB : OpB 矩阵区（最大 [128, 128] BF16 = 32 KiB，常驻 S_c / dH_bf16 供连续 GEMM 复用）
L1[96, 128) KiB : 辅助 OpA2 / 预取区（32 KiB）
L1[128,1024) KiB: 空闲
```

#### C. AIV UB 绝对半开区间（容量 192 KiB，最大占用 <= 160 KiB）

每 AIV 持有一块连续 `TBuf<VECCALC>`（184 KiB），按 Stage 生命周期复用：
- 标量/行辅助常驻区 `UB[0, 8) KiB`：当前 chunk 32-token `G, gamma, r, beta_eff, g_step, dg_gate, db_act, q_rstd, k_rstd` 及临时 32-elem 归约缓冲（共 ~2 KiB，余 6 KiB 供 32×32 矩阵操作）。
- 32×32 矩阵工作区 `UB[8, 32) KiB`：4 块 `[32, 32]` FP32（各 4 KiB）+ 2 块 `[32, 32]` BF16（各 2 KiB），用于三角求逆 `A=(I+L)^-1`、`Cq`、`Gamma_q`、`Gamma_k`。
- 主特征块工作区 `UB[32, 160) KiB`：
  - Token-axis Stage（每 AIV 负责 16 行 × `K/V<=128`）：最多同时 12 份 `[16, 128]` FP32（96 KiB）+ 6 份 `[16, 128]` BF16（24 KiB）= 120 KiB。
  - State-axis Stage（每 AIV 负责 `K/2<=64` 行 × `V<=128`）：3 份 `[64, 128]` FP32（96 KiB）+ 1 份 `[64, 128]` BF16（16 KiB）= 112 KiB。
- `UB[160, 184) KiB`：空闲/预留。

### 2.4 同步资源表与跨核同步协议（`--cce-auto-sync=off`）

| 同步对象 | 作用核与方向 | 模式 / 数量 | 初始状态 | 复用条件 | 硬件上限 |
| --- | --- | --- | --- | --- | --- |
| `CrossCoreFlag(0)` (`FLAG_AIV_TO_AIC`) | 2×AIV (`PIPE_MTE3`) → AIC | mode `0x2`（AIC 等待双 AIV 就绪），1 个 | 未触发 | AIC `Wait(0)` 消费完毕后，下次由 AIV `Notify<PIPE_MTE3>(0)` 再次触发 | 16 |
| `CrossCoreFlag(1)` (`FLAG_AIC_TO_AIV`) | AIC (`PIPE_FIX`) → 2×AIV | mode `0x2`（AIC 通知双 AIV），1 个 | 未触发 | 双 AIV `Wait(1)` 消费完毕后，下次由 AIC `Notify<PIPE_FIX>(1)` 再次触发 | 16 |
| `AscendC::SyncAll()` | 全核栅栏（仅当 `use_gate_in_kernel && Nseq > 1`） | 1 次（全任务结束后） | — | Core 0 归约 `ws_da_db` 前执行 1 次 | — |

核心原则：**所有 AIC 与 AIV 严格走相同的控制流（相同的 `(seq, hk, g, seg, chunk)` 循环，包括空序列跳过与尾块）**，因此每一次 `Notify` 都有唯一配对的 `Wait`，不存在缺少对应方的死锁。

### 2.5 R21 数值稳定性门禁

| 运算 | 计算 dtype | 风险与保护措施 |
| --- | --- | --- |
| `softplus(x)` | FP32 | `max(x, 0) + log1p(exp(-|x|))`，对任意大/小 `x` 无 `Inf/NaN` |
| `sigmoid(x)` | FP32 | `x >= 0 ? 1/(1+exp(-x)) : exp(x)/(1+exp(x))` |
| `exp(G_i - G_j)`（因果矩阵） | FP32 | 严格在 `Exp` 前将无效位置（上三角及 `>= validTokens`）清零为 `0.0f`（避免无效区极大差值溢出为 `Inf` 后 `Inf * 0 = NaN`），再做 `Exp` 后置零无效位置 |
| `L2Norm` `rsqrt` | FP32 | 加 $\varepsilon = 10^{-6}$，零向量不产生 `Inf/NaN` |
| `beta = 0` 处导数 | FP32 | 采用 ReWY 未除 $\beta$ 恒等式 `b_erase = -gamma*<k, PS^T> + <k, A_K>`，在 $\beta=0$ 处严格有限无除零 |
| `S_c`, `dH` 跨 chunk 累加 | FP32 | 状态递推与状态梯度递推全程保持 FP32 累加，仅送入 Cube 时量化为 BF16 |
