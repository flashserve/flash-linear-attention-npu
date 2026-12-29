# GDN2 Recurrent A5 详细设计

本文档描述 `recurrent_gdn2`（Ascend 950 / `--npu-arch 3510`，纯 AIV）的实现要点、分核、UB 分区与数学语义。
实现为 Ascend C（`op_kernel/arch35/recurrent_gdn2.h`），单 kernel、AIV-only、单 Stage，零 GM 中间落盘，workspace 0 B。

## 1 分核策略与流水设计（沿用原设计结论）

### 1.1 分核与缓冲结论

全算子在单一融合 Vector Stage（**`Stage 0`**，纯 AIV 无 Cube，零 GM 中间落盘）内完成；所有张量元信息（shape、rank、dtype、stride、属性合法性及 SoC 架构）均在 Host Tiling 侧校验（不回读 Device 侧索引张量值，以兼容图模式并避免 D2H 同步开销；Kernel 内对 `cu_seqlens` / `ssm_state_indices` / `num_accepted_tokens` 做轻量边界保护防越界访存），`bf16 ↔ fp32` 转换在寄存器内完成。

### 1.1.1 分核策略

- **按 `(序列, 值头)` 分核（不沿 `V` 切核）**：每个任务完整负责一条序列的一个值头 `(n, hv)`，不沿 `V` 维切分，总任务数 `TotalTasks = N × HV`（核间零通信）。Host 动态获取当前设备真实 AIV 核数 `cores`，按均衡负载计算启动核数：
  $$\text{tasks\_per\_core} = \left\lceil \frac{\text{TotalTasks}}{\text{cores}} \right\rceil,\qquad \text{grid} = \left\lceil \frac{\text{TotalTasks}}{\text{tasks\_per\_core}} \right\rceil \le \min(\text{cores},\ \text{TotalTasks})$$
- **连续区间领取与坐标反解**：各 AIV 核按连续区间 `[tStart, tEnd)` 领取任务（相邻核任务数最多相差 1，并使同 `(n, h_k)` 的连续 `h_v` 落在同一核内以复用 `q/k` 及 L2Norm 结果），并反解坐标：
  $$h_v = \text{task} \bmod HV,\qquad n = \text{task} // HV,\qquad h_k = h_v // (HV // HK)$$
  - 其中：$h_v \in [0, HV)$ 为当前任务负责的值/门控头索引（对应 `v/g/b/w/out/initial_state/final_state/A_log/dt_bias` 的头维）；$n \in [0, N)$ 为序列索引（定长 4D 对应 batch 维，变长 3D 对应 `cu_seqlens` 的第 $n$ 条序列）；$h_k \in [0, HK)$ 为对应的 `q/k` 头索引（GQA 分组映射，每 $HV / HK$ 个值头共享 1 个 `q/k` 头）。

---

### 1.1.2 单 Stage 流水机制、核内公式与 MTE 调用

Stage 0 采用 **三级硬件管线（`MTE2` / `VEC` / `MTE3`）** 重叠调度，结合 **内层 Token 块双缓冲（`in_*_raw[0/1]`、`o_bf16[0/1]`）** 与 **状态 3-Bank 环形缓冲（`H_ub[b0..b2]`，各 64 KB）**，全程**零转置开销**（`state_v_first=True` 走单遍 `V-first FMA`，`state_v_first=False` 在短序列 `T ≤ 8` 直接走零转置 `K-first Axpy FMA`）：

#### 1. 图 A：常规 / 1D 序列双缓冲流水（T0~T3，序列内原地更新 `H_ub[b0]`）

对 $s \in [0, T_n)$ 按块长 `BT = 4` 切块，末尾写回 1 次终态并跨任务切换 Bank：

| 逻辑拍 | `H_ub[b0..b2]` 角色 | `MTE2`（GM → UB） | `VEC`（预处理 + FMA 递推 + Cast） | `MTE3`（UB → GM） |
|---|---|---|---|---|
| **T0** | `b0`: 搬初态 / `b1,b2`: 空 | ① 搬入任务 0 `initial_state, dt_bias, A_log`（及索引元数据 `cu_seqlens/ssm_state_indices` → `ctrl_ub`）与 `blk0` 的 `q/k/v/g/b/w` → `H_ub[b0], in_*_raw[0]` | — | — |
| **T1** | `b0`: VEC 原地算 / `b1,b2`: 空 | ① 预取任务 0 `blk1`（`6×2D`：`q/k/v/g/b/w → in_*_raw[1]`） | ② 任务 0 `blk0`：读 `in_*_raw[0]` 预处理至 `work_k/v`（完事即释 `in[0]`），原地更新 `H_ub[b0]` 并整块 Cast → `o_bf16[0]` | — |
| **T2** | `b0`: VEC 原地算 / `b1`: 搬任务 1 | ① 提前搬入任务 1 `initial_state, dt_bias, A_log` 与 `blk0` → `H_ub[b1], in_*_raw[0]` | ② 任务 0 `blk1`：读 `in_*_raw[1]` 预处理 + 递推更新 `H_ub[b0]` + Cast → `o_bf16[1]` | ③ 任务 0 `blk0` 输出：`o_bf16[0] → out` |
| **T3** | `b0`: MTE3 写出 / `b1`: VEC 算任务 1 | ① 预取任务 1 `blk1`（`q/k/v/g/b/w → in_*_raw[1]`） | ② 无缝切入任务 1 `blk0`：`in_*_raw[0], H_ub[b1] → o_bf16[0]` | ③ 任务 0 `blk1` 与终态写出：`o_bf16[1] → out`，`H_ub[b0] → final_state`（inplace 写回 `initial_state`） |

> **关键重叠**：T2 / T3 连续实现 **读（`MTE2`）∥ 算（`VEC`）∥ 写（`MTE3`）** 三路满载并行；当单任务仅 1 块（如 `TOKEN_PER_BATCH = 1/2/4`）时，跨任务在 T2 即可同时占满 `b0`（写出）∥ `b1`（计算）∥ `b2`（预取下任务）全部 3 个 Bank。

#### 2. 图 B：2D MTP 3-Bank 满载流水（`ssm = 3`，T0~T4，`b0 → b1 → b2 → b0` 环形轮换）

2D `ssm_state_indices`（MTP）模式下每帧 $s$ 均需异步写出终态至 `final_state[slot_out(s)]`；每步按 `nxt_bank = (cur_bank + 1) % 3` 顺时针轮转，T0 一次性搬完索引 `ssm_state_indices[n, 0..2]` → `ctrl_ub`，以 `ssm = 3`（$s = 0, 1, 2$）为例：

| 逻辑拍 | `H_ub[b0..b2]` 角色 | `MTE2`（GM → UB） | `VEC`（读 `cur` → 写 `nxt`） | `MTE3`（UB → GM） |
|---|---|---|---|---|
| **T0** | `b0`: 搬任务 0 / `b1,b2`: 空 | ① 一次性搬入任务 0 `initial_state[slot_in] → H_ub[b0]`、`ssm_state_indices(0..2) → ctrl_ub` 与 3 帧 `q/k/v/g/b/w → in_*_raw[0]` | — | — |
| **T1** | `b0`: 读 / `b1`: 写(`s0`) / `b2`: 空 | — | ② 任务 0 帧 `s=0`：读 `H_ub[b0]` → 写 `H_ub[b1]`，输出 → `o_bf16[0]` | — |
| **T2** | `b0`: 空 / `b1`: **读 ∥ 写出** / `b2`: 写(`s1`) | — | ② 任务 0 帧 `s=1`：读 `H_ub[b1]` → 写 `H_ub[b2]`，输出 → `o_bf16[1]` | ③ 任务 0 `s=0` 写出：`H_ub[b1] → final_state[slot0]`，`o_bf16[0] → out` |
| **T3** | `b0`: 写(`s2`) / `b1`: **搬任务 1** / `b2`: **读 ∥ 写出** | ① 提前搬入任务 1 `initial_state → H_ub[b1]`、`ssm_state_indices(0..2) → ctrl_ub` 与 3 帧 `q..w → in_*_raw[1]` | ② 任务 0 帧 `s=2`：读 `H_ub[b2]` → 写 `H_ub[b0]`，输出 → `o_bf16[0]` | ③ 任务 0 `s=1` 写出：`H_ub[b2] → final_state[slot1]`，`o_bf16[1] → out` |
| **T4** | `b0`: **写出(`s2`)** / `b1`: **读(任务 1)** / `b2`: **写(任务 1 `s0`)** | — | ② 无缝切入任务 1 帧 `s=0`：读 `H_ub[b1]` → 写 `H_ub[b2]`，输出 → `o_bf16[1]` | ③ 任务 0 `s=2` 写出：`H_ub[b0] → final_state[slot2]`，`o_bf16[0] → out` |

> **3-Bank 零冲突本质**：T2 时 `VEC` 与 `MTE3` **同读 `H_ub[b1]` 无冲突**、`VEC` 独占写 `H_ub[b2]`；T3 / T4 连续两拍 **3 个 Bank 同时满载运行**（`VEC` 自 T1 起零气泡无缝切入任务 1），彻底规避 2-Bank 写回撞车问题。

#### 3. 流水线涉及的核内数学公式

1. **预处理（`Gdn2PrepVf`：`qLocal_/kLocal_/vLocal_/gLocal_/bLocal_/wLocal_[slot]` → `wq_/wk_/wa_/we_/wz_`）**：
   - **Q/K 归一化与缩放**（$\epsilon = 10^{-6}$）：
     $$\hat{k}_t = \begin{cases} \dfrac{\text{k}[t, h_k, :]}{\sqrt{\|\text{k}[t, h_k, :]\|_2^2 + \epsilon}}, & \text{use\_qk\_l2norm\_in\_kernel}=\text{true} \\ \text{k}[t, h_k, :], & \text{use\_qk\_l2norm\_in\_kernel}=\text{false} \end{cases},\qquad \tilde{q}_t = \text{scale}\cdot\begin{cases} \dfrac{\text{q}[t, h_k, :]}{\sqrt{\|\text{q}[t, h_k, :]\|_2^2 + \epsilon}}, & \text{use\_qk\_l2norm\_in\_kernel}=\text{true} \\ \text{q}[t, h_k, :], & \text{use\_qk\_l2norm\_in\_kernel}=\text{false} \end{cases}$$
   - **对数衰减门控 $\hat{g}_t$ 与衰减系数 $\alpha_t$**（`dt_bias == nullptr` 时偏置项为 $0$；`lower_bound == 0.0` 时 `A_log` 必传，`lower_bound ∈ [-5.0, 0.0)` 且 `A_log == nullptr` 时 $\exp(\text{A\_log}[h_v])$ 取 $1.0$）：
     $$\hat{g}_t = \begin{cases} \text{g}[t, h_v, :], & \text{use\_gate\_in\_kernel}=\text{false} \\ -\exp(\text{A\_log}[h_v]) \cdot \text{softplus}\big(\text{g}[t, h_v, :] + \text{dt\_bias}[h_v, :]\big), & \text{use\_gate\_in\_kernel}=\text{true} \land \text{lower\_bound}=0.0 \\ \text{lower\_bound}\cdot\sigma\!\Big(\exp(\text{A\_log}[h_v])\cdot\big(\text{g}[t, h_v, :] + \text{dt\_bias}[h_v, :]\big)\Big), & \text{use\_gate\_in\_kernel}=\text{true} \land \text{lower\_bound}\in[-5.0,0.0) \end{cases}$$
     $$\alpha_t = \exp(\hat{g}_t) \in (0, 1]^K$$
   - **擦除/写入门控与预乘向量**（写入 `we_` 与 `wz_`）：
     $$\tilde{b}_t = \begin{cases} 2\,\sigma(\text{b}[t, h_v, :]), & \text{use\_bw\_sigmoid\_in\_kernel}=\text{true} \land \text{allow\_neg\_eigval}=\text{true} \\ \sigma(\text{b}[t, h_v, :]), & \text{use\_bw\_sigmoid\_in\_kernel}=\text{true} \land \text{allow\_neg\_eigval}=\text{false} \\ \text{b}[t, h_v, :], & \text{use\_bw\_sigmoid\_in\_kernel}=\text{false} \end{cases},\qquad \tilde{w}_t = \begin{cases} \sigma(\text{w}[t, h_v, :]), & \text{use\_bw\_sigmoid\_in\_kernel}=\text{true} \\ \text{w}[t, h_v, :], & \text{use\_bw\_sigmoid\_in\_kernel}=\text{false} \end{cases}$$
     $$e_t = \tilde{b}_t \odot \hat{k}_t \in \mathbb{R}^K,\qquad z_t = \tilde{w}_t \odot \text{v}[t, h_v, :] \in \mathbb{R}^V$$
2. **状态递推（`@tla.extern` RegBase FMA，无 `ev_v_s` 空档）**：
   - 标准矩阵形式（`state_v_first=true` 时 $H_t \in \mathbb{R}^{V \times K}$ 为 V-first 视角）：
     $$H_t = H_{t-1}\operatorname{Diag}(\alpha_t) + \big(z_t - H_{t-1}\operatorname{Diag}(\alpha_t)e_t\big)\hat{k}_t^\top,\qquad o_t = H_t \tilde{q}_t$$
   - （常规 / 1D 序列中 $H_t$ 原地写回 `H_ub[cur_bank]`；2D `ssm_state_indices` 中 $H_{t-1}$ 读自 `H_ub[cur_bank]`、$H_t$ 写至 `H_ub[(cur_bank + 1) % 3]`。）
3. **整块舍入与异步写出（`MTE3`）**：
   $$\text{output\_final\_state}=\text{true}:\quad \begin{cases} \text{initial\_state}[\text{slot\_out}, h_v, :, :] \leftarrow H_t, & \text{inplace\_final\_state}=\text{true} \\ \text{final\_state}[\text{slot\_out}, h_v, :, :] \leftarrow H_t, & \text{inplace\_final\_state}=\text{false} \end{cases}$$
---

### 1.1.3 UB 静态物理地址分区（256 KB）与同步事件

Ascend 950 单核 UB 上限 **256.0 KB**，所有缓冲区在 `Gdn2Kernel::InitBuffers()` 中按 **512 B（0.5 KB）对齐**静态排布（固定 `K = V = 128, BT = 4`，按 `state/g/b/w` 全 `fp32` 最坏情况核算，与 `ComputeUb()` 精确一致）：

| Kernel 成员缓冲区 | 单槽布局与类型 | 份数 | 总占用 | 地址区间（KB） | 承载内容与同步说明 |
|---|---|---|---|---|---|
| `stateBanks_[0..2]` | `[128,128]` fp32 | 3 (Ring) | 192.0 KB | `[0.0, 192.0)` | FP32 状态 3-Bank 环（`EVENT_ID0..2`）；BF16 状态路径改为 `stateIo_` (32 KB) + `stateFp32_` (64 KB) |
| `qLocal_/kLocal_/vLocal_[0..1]` | `3×[4,128]` bf16 | 2 (DB) | 6.0 KB | `[192.0, 198.0)` | `q, k, v` 双缓冲（`EVENT_ID3..4`，`MTE2_V` / `V_MTE2`） |
| `gLocal_/bLocal_/wLocal_[0..1]` | `3×[4,128]` fp32 | 2 (DB) | 12.0 KB | `[198.0, 210.0)` | `g, b, w` 双缓冲（bf16 时单份 1.0 KB；`EVENT_ID3..4`） |
| `oBf16_[0..1]` | `[4,128]` bf16 | 2 (DB) | 2.0 KB | `[210.0, 212.0)` | `attn_out` 写回双缓冲（`EVENT_ID3..4`，`V_MTE3` / `MTE3_V`） |
| `biasLocal_[0..1]` + `biasRaw_[0..1]` | `[128]` fp32 + `[128]` bf16（各 512 B 对齐） | 2 (DB) | 2.0 KB | `[212.0, 214.0)` | `dt_bias[hv, :]` 跨任务双缓冲（`EVENT_ID5..6`，`V_MTE2` / `MTE2_V`） |
| `wq_/wk_` | `2×[8,128]` fp32 | 1 | 8.0 KB | `[214.0, 222.0)` | 跨任务 GQA Q/K 缓存（$\tilde{q}_t, \hat{k}_t$，支持 `T ≤ 8` 两块 `numBlks ≤ 2` 复用） |
| `wa_/we_/wz_/oF32_` | `4×[4,128]` fp32 | 1 | 8.0 KB | `[222.0, 230.0)` | 预处理输出（$\alpha_t, e_t, z_t$）与递推 FP32 输出 $o_t$ |
| `aLogUb_` | `[512]` fp32 | 1 | 2.0 KB | `[230.0, 232.0)` | `A_log[0..HV-1]` 核入口一次性批量预取（`HV ≤ 512` 走 `EVENT_ID7` `MTE2_S`，`HV > 512` 回退 GM 标量读） |

- **总占用与余量**：最坏情况（FP32 状态 + FP32 `g/b/w` + `wq_/wk_` 8-token 缓存 + `aLogUb_`）共占 **232.0 KB**（`237,568 B`；空闲余量 **24.0 KB**，满足 `≤ UB − 4 KB` 门禁）。`InitBuffers()` 采用全编译期 `constexpr` 扁平偏移排布，零运行时循环与对齐开销。索引张量（`cu_seqlens` / `ssm_state_indices` / `num_accepted_tokens`）由 Scalar 直接通过 `GlobalTensor::GetValue` 读取，不占 UB。

## 2 实现补充（与当前 kernel 对齐）

- **实现形态**：`op_kernel/recurrent_gdn2.cpp`（薄入口，`KERNEL_TYPE_AIV_ONLY`）+ `op_kernel/arch35/recurrent_gdn2.h`（kernel 主体），全程**零转置**。
- **全核 GQA 组内对齐分核与 `T ≤ 8` Q/K 复用**：`vectorCoreNum = min(taskCount, aivNum)` 启满可用 AIV 核；当 `cores ≥ N×HK` 时按 GQA 组均匀分配核数（如 `c04` 16 组 × `G=8` 在 56 核上切为 8 组 `2+2+2+2` + 8 组 `3+3+2`，零跨组切分）；匹配键绑定 `(batch, qkHead, seqStart, seqEnd)`，在 `numBlks ≤ 2`（`T ≤ 8`）下复用 `wq_/wk_` 两块缓存并跳过 `q/k` MTE2 搬运与 L2Norm 计算。
- **CP-SAT 跨任务提前预取 + 3-Bank 异步状态环 + `BT = 4` 双缓冲流水**：
  - FP32 状态在 UB 内分配 3 个 64 KB Bank（`stateBanks_[0..2]`，共 192 KB），常规非 varlen 序列在 `Task k` 末块 FMA 送入 `PIPE_V` 后立即按 `LoadState → LoadBlk0 → LoadBias` 预取 `Task k+1` 至下一 Bank/Slot，实现跨任务零气泡交接；2D MTP 采用逐帧 `curBank → nxtBank` 3-Bank 异步快照写回。
  - BF16 状态分配 32 KB IO + 64 KB FP32 计算缓冲，`Cast(CAST_NONE)` 升档计算、`Cast(CAST_RINT)` 写回。
- **零 `SLDI` / 零转置 RegBase FMA 内核**：
  - `K-first`（`state_v_first = false`）：`Gdn2FmaKFirstVselrFusedVf` / `Gdn2FmaKFirstVselrStepVf` 以 `LoadAlign` 整块加载 `w_a/w_k/w_q/w_e` 至向量寄存器，用 `Gather`（`VSELR.b32`）纯向量广播替代 `SLDI.b32` 标量 UB 读，全部算术走纯向量 `Mul / MulAddDst`；多帧原地递推进一步融合 `Pass2(t) + Pass1(t+1)`，省去 `(cur_bt - 1)` 遍 `H` 读取。
  - `V-first`（`state_v_first = true`）：`Gdn2FmaVFirstVselrVf` 采用 2 行交错展开 + `LoadAlign(vz)` + `Gather(VSELR.b32)` + 纯向量 `Add`，彻底消除 `w_z[j]` 的 `SLDI.b32` 停顿。
- **门/写通道与状态池**：`g`（K 维）支持 softplus（`lower_bound == 0`）或 `lower_bound` sigmoid（`lower_bound ∈ [-5, 0)`）；`b / w` 支持可选 sigmoid（`allow_neg_eigval` 仅对 `b` 乘 2）；1D/无索引任务末写回 1 次终态，2D MTP 逐帧异步写回 `ssm_state_indices[n, s]`。
- **TilingKey**：`KERNEL_MODE = (stateFp32 << 2) | (gFp32 << 1) | (bwFp32 << 0)`，共 8 档；`op_kernel/recurrent_gdn2_tiling_key.h` 以 `ASCENDC_TPL_ARGS_DECL/SEL` 声明。
- **2D `DataCopyPad` 合并与单 VF 融合预处理**：
  - 输入侧 `LoadTensorBlock2D` 与输出侧 `StoreOutBlock` 在满足步长硬件上限（`dav-3510` GM 字节间隙 `< 2^40`）时将单块 `curBt × 6` 输入 DMA 合并为 6 条 2D DMA、将 `attn_out` 写出合并为 1 条 2D DMA，超限或重叠步长自动回退逐 token 1D 路径。
  - 热路径（`QkL2Norm + softplus + dt_bias + A_log + sigmoid`）走单 VF 融合 `Gdn2PrepFusedFastVf`（消除 2 次 VF 启动、2 次内部 `PipeBarrier` 与每 token 4 次 `wk/wa` UB 重载，走紧凑硬件 `RVECLP` 以匹配 16 KB AIV ICache 软上限）；其余非标准开关组合走 `Gdn2PrepQkVf` / `Gdn2PrepGateVf` / `Gdn2PrepBwEzVf` 全 `if constexpr` 无分支路径。
- **UB 预算**：FP32 状态 3-Bank 192 KiB + `BT = 4` 双缓冲输入/输出、工作区与 `aLogUb_`（2 KiB）合计 ≤ 228 KiB；BF16 状态 96 KiB + 工作区合计 ≤ 132 KiB；host tiling `ComputeUb()` 按实际 dtype 512 B 对齐精确核算并校验 `≤ UB − 4 KiB`。
