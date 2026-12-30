# ChunkKdaBwdRecompute 设计

方案设计规则版本：`V2`。公开接口与支持范围以 [api.md](api.md) 为准。

## 阶段边界

本算子只恢复反向所需的 chunk-local 检查点，不计算 chunk 间状态、不产生
`h/v_new/final_state`，也不做 Q/K L2 归一化或 beta sigmoid。调用链中的位置：

```text
ChunkKdaBwdRecompute → ChunkFwdH → ChunkKdaBwdPrepare → Dhu → Finalize
```

输入侧消费前向留下的 `A`（三角系统解）以及 raw `q/k/v/g/beta`（及可选
`A_log`/`dt_bias`）。输出 `gk/w/u/qg/kg` 供后续 FwdH / Prepare / Finalize
消费。整体编排约束见
[`../chunk_kda_bwd/docs/A2A3_design.md`](../chunk_kda_bwd/docs/A2A3_design.md)。

## 数学与精度

对每个 value head、每个长度 `M ≤ 64` 的 chunk：

```text
x      = g + dt_bias
gate   = lower_bound * sigmoid(exp(A_log) * x)     # use_gate_in_kernel
gk     = cumsum(gate) * RCP_LN2                      # use_exp2；RCP_LN2 = 1/ln(2)
e2     = exp2(gk)
qg     = q_hv * e2
kbg    = k_hv * beta[..., None] * e2
vb     = v * beta[..., None]
kg     = k_hv * exp2(gk[M-1] - gk)
w      = bf16(A[:M,:M] @ kbg[:M])
u      = bf16(A[:M,:M] @ vb[:M])
```

`q/k` 按 `hvPerHk = HV/HK` 做 GQA 展开到 `HV`。A5 快路径在 RegBase VF 内
把 safe-gate、cumsum、`qg/kg/kbg/vb` 融合；`w/u` 由 Cube 以 BF16 输入、
FP32 累加后 Fixpipe 为 BF16。尾 chunk 只读有效 `M` 行/列；`M=1` 时 Cube
侧将物理 MMAD 的 M 补到 16，Fixpipe 仍只写有效行。

CPU / ATK 标杆与上述公式一致，并对 `A/kbg/vb` 按 Cube 路径先量化到 BF16
再乘，避免把 BF16 GEMM 误差算成实现错误。

## 分核与任务映射

任务单元是 `(chunk, value_head)`，总数 `chunkNum * HV`。Host 按平台
AIC 数与任务数取 `usedAic`，`scheduleMode = 1`；A5 为 Mix **1 AIC : 2 AIV**，
A6 为 Mix **1 AIC : 1 AIV**。

- A5 的 `CoreTaskRange` 把任务切成连续 chunk-major 区间。AIV 按
  `kHeadRotate = 4` 成组，每条 AIV 只处理归属自己的 `h & 1`。
  AIC 顺序消费本核区间内的 head，允许首尾 chunk 只分到部分 head。
- A2/A3：每组为同一 chunk 的最多 4 个连续 value head。逻辑核数取任务组数和平台可用 AIC 数 中的较小值，组号按核数跨步分配。两个 AIV 分别处理组内偶数和奇数 slot。
- A6：AIC/AIV 按 1:1 配对；平台查询为零时，Host 从 TilingParse CompileInfo
  读取 A6 默认 64/64，再取两者较小值。空调用仍启动一个 inert block 用于关闭
  已初始化事件，但 `usedAic=0`。

平台查询若只回报 1～2 个 AIC，Host 回退到 `aivNum/2`、`GetCoreNum()`，
再不行落到 A5 的 28。

TilingKey 由 `GET_TPL_TILING_KEY(D_T_G, D_T_BETA, K_DIM)` 生成，覆盖
`g/beta` 的 BF16/FP32 组合与固定 `K=128`。Kernel 入口按模板参数实例化，
不做数值 key 二次分派。

## Stage 划分

### A6 输入搬运与任务映射

沿用 arch92 的 1:1 配对和 CG=1。每核从 block id 开始按 usedAic 跨步取任务，
单个 AIV 处理一个 head 的全部通道，slot 为本核轮次模 2。V0 从 GM 直读至原有
UB 输入区，满块用一次 VF，尾块沿用 gate 和结果两次 VF。C1/C2 从 L1 读取
vb/kbg，写回 head-major u/w。只改变 V0 的 GM 源地址和行距，分核、同步和
TilingKey 不变。

| reserved | 场景 | q/k | v | g |
| --- | --- | --- | --- | --- |
| 0 | 独立入口 | head-major | head-major | head-major |
| 1 | BNSD/NTD | head-major | head-major | token-major |
| 5 | BSND/TND，有 rstd | head-major | token-major | token-major |
| 7 | BSND/TND，无 rstd | token-major | token-major | token-major |

定长取批内起始行 t，变长取 packed 全局起始行 t 且 b=0。混合布局由 host 校验
等 head 数，token-major 的首元素为 `((b*T+t)*H+h)*128`，每次搬 M 个
128 通道的块，源块间隔为 `(H-1)*128*sizeof(dtype)` 字节，UB 连续。
head-major 仍从 `((b*H+h)*T+t)*128` 连续搬 M 行，独立 GQA 的 q/k
使用 HK 和 `h/hvPerHk`。M 受当前序列末尾和 64 行上限约束。beta、A 和
所有输出始终使用 head-major 地址。布局由属性指定，T=H 时也不从 shape 猜测。

每个任务读取 q/k/v 各 256M 字节，g 读取 256M 或 512M 字节。双缓冲
IN/OUT/META 分别为 2×80、2×96、2×2 KiB，合计 356 KiB，剩余连续 20 KiB。
IN/META 由 V 消费完后释放，OUT 由 MTE3 写出后释放。L1 保持 144 KiB，
其中 A 双槽共 16 KiB，RHS 双槽共 128 KiB。无新增 GM 临时区或中间 cast。

### A5 快路径

启用条件是 `useGateInKernel && useExp2 && (!hasALog || HV <= 256)`。

`ProcessFastPingPong` 通过双缓冲搬入 `g/q/k/v/beta`。满块和尾块都分两段
执行。第一段 VF 计算 safe-gate，将 FP32 前缀和写入当前输入槽。向量屏障
保证第二段 VF 读到最后一行。对上一任务 RHS 的 `MTE3_V` 等待放在两段
之间，第一段可以和上一任务向 L1 发布 RHS 重叠。

在 A5（`arch35`）上，`A` 保留 `L2 NORMAL`（避免 AIC MTE2 瓶颈）；`v/g/beta/qg/kg/gk` 保持流式 `BypassL2`。
`w/u` 在 `w+u` 工作集适合 L2 驻留时保持 `CACHE_MODE_NORMAL`，GQA（`hvPerHk > 1`）时 `q/k` 使用 `CACHE_MODE_NORMAL`
（短窗口 L2 复用；与片上 `u/w` 融合配合的完整说明见文末专节）。

Q 和 K 按前后各 64 列载入，与两份连续的门控向量逐列相乘。V 每行只乘
一个广播的 `beta`，因此可以一次载入 128 个 BF16 值，按偶数列和奇数列
分别扩展到 FP32。乘完后先把奇数列写入目标寄存器，再合并偶数列，
两次转换都用 `CAST_RINT`。转换时已经恢复列顺序，每行少一次 V 载入和
一次 `DeInterleave`。K 的门控乘法和 `kbg` 的打包顺序保持不变。

对 `[vb | kbg]` 第 r 行第 c 列，两部分都按同一条带布局写到
UB 的元素偏移 `((c / 16) * 65 + r) * 16 + c % 16`，其中除法取整。
每个 16 列条带后留一个 32 B 空块，使相邻条带的起始地址错开。
MTE3 用一条 16 段搬运指令跳过空块，向 L1 发布完整右矩阵，再写回
`gk/qg/kg`。满块每个 head 的 UB→L1 指令从 16 条减到 1 条，数据仍为 32 KiB。

尾块同样使用条带布局，MTE3 每段只搬 M 个块，源跳过 65−M 个块，目的跳过 64−M
个块。满块和尾块由同一条指令发布。`ProcessFallback` 保留原有 ND→zN
搬运。三条分支都使用固定 64 行的 L1 条带间距。

Cube 等待生产者的 ready，一次载入 RHS，按 `[u | w] = A @ [vb | kbg]`
执行一次 N=256 的 MMAD，K 只取有效行数 M。两次 Fixpipe 分别写入原有
的 `u` 和 `w` 地址，第二次从 L0C 第 128 列起读，列偏移由当前 M 的
分形布局计算。每个 head 有自己的 A。A 搬入 L0A 后立即释放 L1 的 A 区，
在等待当前 Fixpipe 前预取下一任务的 A。`skipLoadA` 表示预取已经发出。

### A2/A3 四 head、每核八 slot 的 GM workspace 设计

一个逻辑核（1 AIC + 2 AIV）独占 A、B 两页 GM，每页对应同一 chunk 的最多四个连续 value head。
每个 head slot 连续存放 BF16 的 `vb[chunkSize,V]` 和 `kbg[chunkSize,K]`。当前每个 slot 为 32 KiB，
每页 128 KiB，每核 256 KiB。用户 workspace 按实际启用的逻辑核数分配。

每核从自己的核号开始，按 `usedAic` 跨步取组。页号为本核轮次模 2。AIV0 填 lane 0/2，
AIV1 填 lane 1/3；无有效 lane 的 AIV 仍参加本页的 mode 2 集合握手。前两轮各取得一张空页，
第三轮开始必须先等目标页 FREE。两侧完成本页写出后发 READY。AIC 等本页 READY，读 vb 计算 u，
读 kbg 计算 w。有同页的后续轮次时，待本页全部读取完成后发 FREE。两页独立交接，允许 AIV 在
AIC 消费当前页时填写下一页。尾 chunk 按有效行数读写，公开输出使用原始张量地址。

## 存储布局

### A5 L1（每 AIC）

| 区域 | 偏移 | 容量 | 内容 |
| --- | --- | --- | --- |
| RHS slot 0 | 0 KiB | 32 KiB | `vb` 和 `kbg` 从 0 和 16 KiB 开始 |
| `A` | 32 KiB | 8 KiB | BF16 `[64,64]` |
| RHS slot 1 | 40 KiB | 32 KiB | `vb` 和 `kbg` 从 40 和 56 KiB 开始 |

L1 共 72 KiB。L0A/L0B 最多占 8/32 KiB。两块 L0C 各 64 KiB，按 slot
选择。快路径按固定字节偏移创建 LocalTensor，每条 AIV 的 UB 从低到高
依次为带空块的 RHS 32.5 KiB、双缓冲 2 × 97 KiB 和 `A_log` 1 KiB，
共计 227.5 KiB。每个输入槽内，`qg` 覆盖 `q`，`kg` 复用 BF16 的 `g`
空间，FP32 的 `g` 被前缀和覆盖。槽位 0 和 1 用各自的 `MTE3_MTE2` 保护，
写回 GM 后才允许下一次读入。共享 RHS 用独立的 `MTE3_V` 保护，释放点
位于向 L1 发出搬运之后、GM 写回之前。fallback 继续由 TPipe 分配资源。

### Workspace

| 平台 | user workspace | 说明 |
| --- | --- | --- |
| A5 | 0（另加 SDK 系统 workspace） | `kbg/vb` 留在 L1，不经 GM 中转 |
| A6 | 0（另加 SDK 系统 workspace） | arch92 同样在片上完成 `kbg/vb` 中转 |
| A2/A3 | `usedAic * 2 * 4 * chunk_size * (K + V) * sizeof(BF16)` | 每核双页，每页 4 个 head slot |

`vecRow` 由 Host 按 UB 预算（默认上限约 192 KiB）从 `chunk_size` 向下折半
选择，保证 Vector 侧多份 TQue/TBuf 同时存活。

### 同步（A5/A6）

跨核 mode `0x4`：AIV1 的 flag id 为 base+16。Cube **只 wait 生产该 slot
的那一个 AIV**，不能对同一 head wait 两侧 flag（会死锁）；也不能在无
对应 Wait 的情况下预置超过硬件信用的 free（会卡死芯片）。

| flag | id | 方向 | 含义 |
| --- | --- | --- | --- |
| ready | 6 (+16×slot) | AIV → AIC | 当前 slot 的 `kbg/vb` 已在 L1 |
| free | 7 (+16×slot) | AIC → AIV | Cube 已消费，AIV 可覆盖该 slot |

核内 HardEvent 覆盖 MTE2↔V、MTE2↔S、MTE3↔MTE2、MTE1↔MTE2、M↔MTE1、FIX↔M。
A5 在提供 `A_log` 时按实际字节数搬入最多 256 个元素。快路径用首个
输入槽的 `MTE2_V` 一起发布。若 `HV > 256` 且提供了 `A_log`，改走
fallback。fallback 在 Scalar 读取前额外等 `MTE2_S`，缓存范围外的
元素按 head 从 GM 读取。未提供 `A_log` 时跳过该搬运及其专属同步。
没有任务的 AIV 不发跨核 ready，也不等待跨核 free。

A6 使用单 AIV，slot s 的 ready/free 分别为 `6+2*s`、`7+2*s`。
MTE3 发布两份 RHS 后发 ready，AIC 完成两份 L1 读取后发 free。
AIV 在重用 slot 前等待 free，退出时回收最后一次发布对应的 free。

## Host / 属性透传

OpDef 输出登记顺序为 `w/u/qg/kg/gk(optional)`。属性：

| 属性 | 类型 | 说明 |
| --- | --- | --- |
| `chunk_size` | int | 必须为 64 |
| `use_gate_in_kernel` | bool | L0 显式传入；独立 L2 由 `gkOut` 是否非空推导 |
| `use_exp2` | bool | 与快路径选择相关 |
| `lower_bound` | float | 以 bit 模式写入 tiling，避免 host/device 浮点填充差 |
| `input_layout` | string | 仅 `BNSD`/`NTD` |
| `model_layout` | string | 内部模型布局，空串表示独立调用 |
| `qk_head_major` | bool | 内部 q/k 布局覆盖，有 rstd 时为 true |

变长：`isVariable` 由是否提供 `cu_seqlens` 决定；有变长时必须同时提供
`chunk_indices`，`B` 置 1，`chunkNum = len(chunk_indices)/2`。定长时
`chunkNum = B * ceil(T/64)`。

## 实现位置

| 路径 | 职责 |
| --- | --- |
| `op_host/` | OpDef、tiling、手写 aclnn / L0 |
| `op_kernel/arch35/` | A5 Vector RegBase、Cube Catlass MMAD、跨核 flag |
| `op_kernel/*.h`（非 arch35） | A2/A3 Vector/Cube 与 GM workspace 路径 |
| `op_kernel/chunk_kda_bwd_recompute.cpp` | Mix 入口按 `__NPU_ARCH__` 选择实现 |

验收与性能数字维护在
[`tests/atk/chunk_kda_bwd_recompute/README.md`](../../../../../../tests/atk/chunk_kda_bwd_recompute/README.md)。

## A5（arch35）`chunk_size=64` 片上融合与 L2 缓存策略优化

### 片上 `u/w` 融合设计（合并自 PR #1807 的 `5758c39d` 与 `9ccfbcce`）

- **`[u | w] = A @ [vb | kbg]` 合并 MMAD**：`u = A @ vb` 与 `w = A @ kbg` 共用左矩阵 `A`。AIV 在 UB 中把 BF16 的 `vb` 与 `kbg` 按条带交错排布成共享的 `[vb | kbg]`（UB 条带间距 `kUbPitch = 65` 行即 65 个 32B 块，以错开相邻列块、减少 bank 冲突），AIC 侧 L1 布局 `layoutL1B` 宽度为 `kPairN = 256`，一次执行 `N=256` 的 MMAD（原先两次 `N=128` MMAD 合并为一次），再分两次 Fixpipe 把 L0C 的前 128 列（`u`）与偏移 `kV=128` 的切片（`w`）写回原 GM 地址。`u/w` 各写回 `curChunkSize` 行（`M=1` 时物理 MMAD `mActual=16` 但 Fixpipe 只写有效 1 行）。
- **L1 发布合并**：`FastPublishL1` 用一条 `DataCopy`（`BLOCK_MODE_VECTOR`，`strips = 16` 列块）把带 skew 的 UB `[vb | kbg]` 拷入 L1（源步长 `kUbPitch - curChunkSize`、目标步长 `kBt - curChunkSize`，保持 L1 行 pitch 恒为 64），把原先两次 `CopyUbNdToL1Zn`（共 16 条列块 DMA）降为 1 条多段搬运。
- **两段 VF 与共享 RHS 重叠**：第一段 `SafeGateCumsumChunk128Vf` 只依赖当前输入槽的 UB，放在等待共享 RHS 缓冲释放的 `MTE3_V` 事件之前执行，使前缀和计算与上一任务 RHS 的 UB→L1 搬运重叠；随后再执行 `ExpQgKbgKgFromStoredGkVf` 一次性写出 `qg/kg` 及 `[vb|kbg]`。
- **门控下界符号特化**：当 `lowerBound <= 0` 时门控增量非正，`gk` 前缀和单调不增，故 `gk <= 0` 且 `gk_last - gk <= 0`，指数参数上界不会溢出 FP16，因此跳过指数上界 `Mins` 裁剪（`nonPositive=true` 模板参数）；`lowerBound > 0` 时保留双侧裁剪。实测 `lowerBound=1.0/0.5` 输出与基线逐比特一致。
- **`A_log` 长度保护修复**：原基线把 `A_log` 固定搬入 256 个 FP32 的 UB 缓存，`HV > 256` 时第 256 号及以后的 head 会越界读取 UB（实测 main 基线 `HV=288, HK=96, T=128` 的 `gk` 对 FP64 golden 误差达 **154.1**）。融合版将快路径条件明确为 `useGate && useExp2 && (!hasALog || HV <= 256)`（`UseFastPath()`），`HV > 256` 或 `hasALog` 缓存外时落入 fallback 并从 GM 按实际头号读取 `A_log`（实测合并版 `HV=288` 的 `gk` 误差降到 **0.000122**、`w` 误差 0.000488）。

### L2 缓存策略（结合融合的适配）

- `w/u` 写出在 `w+u` 总字节数 `<= kL2WuKeepMaxBytes`（**96 MiB**，物理 L2 容量 `kL2SizeBytes=128 MiB` 的 75%）时保持 `CACHE_MODE_NORMAL`；超过 96 MiB 保持 `BypassL2`。设置 75% 门限而非 100% 是为了给流式 `A` 读取与 L2 替换留出余量：实测 `w+u=128 MiB` 临界形状（`B1,HV16,T16384`）在 `w/u <= 128 MiB` 规则下因 `w/u` 占满 L2 出现冷 L2 回退（基线 470.9 µs → 481.9 µs），改为 `96 MiB` 门限后回到基线持平（470.8 µs），而 `w+u=96 MiB` 的 `H96,T2048` 仍保留 L2 驻留收益。
- GQA（`hvPerHk > 1`）时 `q/k` 用 `CACHE_MODE_NORMAL`（短窗口跨 value head 复用，优于 `PERSISTENT`），MHA 保持 `BypassL2`。所有 L2 hint 改动均有 `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` 保护。

### 实测结论与三方对比（`msprof` `Task Duration(us)` 中位数，同机同卡同轮背靠背 A/B）

开发中对 PR #1807 单独融合版也在同一真机测过：它单独相对 main 基线加速约 `0%`（暖/冷普遍在 ±1% 内），因为它的仿真收益主要来自减少 Cube MMAD/搬运指令，而真机基线 `aic_mac` 只有 ~0.085、计算远未饱和；但当 `w/u` 写入瓶颈被 L2 驻留缓解后，**融合与 L2 策略叠加产生了额外增益**（下表 `v1` 为纯 L2 版、即合并前的 #1806 版本，`v2` 为融合 + L2 合并版，`v2` 相对 main 与相对 `v1` 均给出加速百分比 `(基线/优化 - 1)×100%`）：

| `chunk_size=64` shape | main 基线 暖/冷 (µs) | `v1`（纯 L2）暖/冷 (µs) | `v2`（融合+L2）暖/冷 (µs) | `v2` vs main 暖/冷加速 |
| --- | --- | --- | --- | --- |
| MHA `B1,HK16,HV16,T4096` | 115.63 / 115.34 | 94.16 / 95.09 | 92.38 / 93.57 | +25.17% / +23.27% |
| MHA `B1,HK32,HV32,T4096` | 228.99 / 237.82 | 212.46 / 214.49 | 208.55 / 210.68 | +9.80% / +12.88% |
| MHA `B1,HK96,HV96,T2048` | 350.34 / 357.94 | 313.72 / 334.98 | 305.96 / 316.28 | +14.51% / +13.17% |
| GQA `B1,HK16,HV96,T8192` | 1406.92 / 1391.42 | 1194.53 / 1205.60 | 1191.33 / 1201.09 | +18.10% / +15.85% |
| MHA `B1,HK96,HV96,T8192`（`w+u`=384MiB 超限对照） | 1354.23 / 1389.08 | 1356.60 / 1388.57 | 1351.22 / 1385.85 | +0.22% / +0.23% |
| GQA `B1,HK8,HV32,T4096` | 226.76 / 230.80 | 167.42 / 206.50 | 164.39 / 205.52 | +37.94% / +12.30% |
| GQA `B1,HK8,HV64,T4096`（`w+u`=128MiB 临界，走 `w/u` BypassL2） | 450.06 / 474.20 | 412.12 / 399.73 | 387.07 / 404.63 | +16.27% / +17.19% |
| MHA `B1,HK8,HV8,T4096` | 58.00 / 58.98 | 48.69 / 49.37 | 47.04 / 47.75 | +23.30% / +23.52% |
| GQA `B1,HK8,HV16,T4096`（hvPerHk=2） | 114.74 / 115.28 | 73.54 / 92.11 | 70.94 / 88.22 | +61.73% / +30.68% |
| MHA `B1,HK16,HV16,T2048` | 58.40 / 58.27 | 48.27 / 48.36 | 46.91 / 47.41 | +24.49% / +22.92% |
| GQA `B2,HK8,HV16,T1024` | 57.91 / 58.47 | 38.43 / 45.67 | 36.75 / 44.88 | +57.58% / +30.26% |
| GQA `B1,HK8,HV48,T2048` | 174.54 / 176.11 | 125.87 / 142.24 | 118.72 / 137.54 | +47.02% / +28.04% |
| MHA `B1,HK16,HV16,T8192` | 225.67 / 237.40 | 207.94 / 213.73 | 204.39 / 210.12 | +10.41% / +12.98% |
| MHA `B1,HK16,HV16,T16384`（`w+u`=128MiB 临界回归修正） | 450.19 / 471.23 | 472.92 / 483.22 | 448.60 / 469.95 | +0.35% / +0.27% |
| GQA `B1,HK8,HV80,T4096`（`w+u`=160MiB） | 560.48 / 590.95 | 479.12 / 505.02 | 475.76 / 501.60 | +17.81% / +17.81% |
| GQA `B1,HK8,HV40,T4096`（`w+u`=80MiB） | 282.91 / 294.63 | 205.64 / 222.29 | 197.90 / 219.42 | +42.95% / +34.28% |

全部 16 个 shape（含临界 `w+u=128 MiB`、`hvPerHk=2`、`B=2` 和 `T=8192/16384`）在 `v2` 下冷 L2 相对 main 均无回退。精度与正式 ATK 验收记录见 `tests/atk/chunk_kda_bwd_recompute/README.md`。
