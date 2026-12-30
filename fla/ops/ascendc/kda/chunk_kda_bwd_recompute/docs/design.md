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

## A5（arch35）`chunk_size=64` L2 缓存策略优化

### 设计依据（`msprof` 瓶颈证据与调度分析）

在 Ascend950PR（NpuArch=3510，L2 128 MiB）上用 `msprof`（`--aic-metrics=PipeUtilization`）分析原 `chunk_size=64`
基线：Cube MAC 占比仅约 `0.083–0.089`、AIV Vector 占比约 `0.32`（计算远未饱和），而 AIC `Fixpipe` 占比高达
`0.68–0.95`（`w/u` 用 `BypassL2` 直写 HBM 使 AIC Fixpipe 承担全部写延迟/写带宽压力），GQA 冷 L2 下 `aic_mte2` 达
`0.92–0.97`（`q/k` `BypassL2` 导致同一 KV head 的 `q/k` 被 `HV/HK` 个 value head 重复从 HBM 读入）。

开发过程中同时使用调度求解器（CP-SAT modulo 调度）建立了 chunk64 CV 流水原型做排程与缓冲复用对比验证：
原型验证了 chunk 间无循环携带状态（`gk` 为 chunk 内累计）可按行切分由两条 AIV 协作流水，且在向量融合后原型在
部分形状上可达到或超过基线，但在中型/大形状上跨节点握手开销限制了收益。结合独立的缓存策略生产实测筛查，
最终将收益最明确、零数值改动的两条 L2 cache hint 策略落地到生产 `arch35` 算子：

1. **`w/u` L2 驻留**：当 `w+u` 总字节数 `2 * B * HV * T * K * sizeof(BF16)` 不超过 L2 容量 `128 MiB`
   （`KdaBwdRecomputeArch35::kL2SizeBytes`）时不关闭 L2（保持 `CACHE_MODE_NORMAL`），让 Fixpipe 写先吸收到 L2、
   异步回写 HBM，显著降低 Fixpipe 关键路径压力；当 `w+u > 128 MiB` 时仍走 `BypassL2`，避免大输出挤占 L2 导致回退。
2. **GQA `q/k` L2 复用**：当 `hvPerHk > 1`（`HV/HK > 1`，GQA）时 `q/k` 使用 `CACHE_MODE_NORMAL`（利用 L2 正常 LRU
   在短窗口内跨 value head 复用 `q/k`）；`hvPerHk == 1`（MHA）仍用 `BypassL2`（无跨 head 复用，避免污染 L2）。
   实测 GQA 场景 `CACHE_MODE_NORMAL` 明显优于 `CACHE_MODE_PERSISTENT`（短窗口复用下常驻标记反而降低 L2 替换效率）。

两处 kernel 改动均包裹在显式编译期保护 `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` 内，非 3510 目标回退原
`BypassL2`。Host、tiling、`TilingKey` 集合、`chunk_size` 限制、公开接口与 ABI 完全不变；仅修改缓存提示位，
不改动任何计算指令或地址偏移，因此输出与优化前基线**逐比特一致**。

### 性能实测（`msprof` `op_summary` `Task Duration(us)` 中位数，同一 Ascend950PR 卡背靠背 A/B）

口径：暖 L2 为 5 次预热 + 30 次计时；冷 L2 为 4 次跨组预热 + 24 次轮转独立输入输出缓冲组（总工作集远大于 128 MiB L2），
每次对比前显式切换 OPP 包（基线包与优化包在相同时段背靠背采集）：

| `chunk_size=64` shape | 暖 L2 基线 → 优化（加速幅度） | 冷 L2 基线 → 优化（加速幅度） |
| --- | --- | --- |
| MHA `B1,HK16,HV16,T4096` | 115.68 → 94.08（+22.96% 加速） | 116.19 → 95.61（+21.52% 加速） |
| MHA `B1,HK32,HV32,T4096` | 229.66 → 212.46（+8.09% 加速） | 238.01 → 214.24（+11.09% 加速） |
| MHA `B1,HK96,HV96,T2048` | 350.88 → 312.12（+12.42% 加速） | 358.26 → 331.16（+8.18% 加速） |
| GQA `B1,HK16,HV96,T8192` | 1407.01 → 1195.24（+17.72% 加速） | 1389.90 → 1204.90（+15.35% 加速） |
| MHA `B1,HK96,HV96,T8192`（`w+u`>L2 未改策略对照） | 1354.73 → 1355.13（-0.03% 加速） | 1387.40 → 1387.93（-0.04% 加速） |
| GQA `B1,HK8,HV32,T4096` | 227.48 → 168.13（+35.30% 加速） | 231.46 → 206.18（+12.26% 加速） |
| GQA `B1,HK8,HV64,T4096` | 450.65 → 412.85（+9.16% 加速） | 474.31 → 398.64（+18.98% 加速） |
| MHA `B1,HK8,HV8,T4096` | 57.96 → 48.38（+19.82% 加速） | 58.97 → 48.83（+20.78% 加速） |
| GQA `B1,HK8,HV16,T4096`（hvPerHk=2） | 114.92 → 73.39（+56.59% 加速） | 115.09 → 92.92（+23.86% 加速） |
| MHA `B1,HK16,HV16,T2048` | 58.33 → 48.28（+20.83% 加速） | 58.07 → 48.67（+19.31% 加速） |
| GQA `B2,HK8,HV16,T1024` | 58.24 → 38.50（+51.29% 加速） | 58.93 → 45.61（+29.20% 加速） |
| GQA `B1,HK8,HV48,T2048` | 174.42 → 125.46（+39.02% 加速） | 175.68 → 141.37（+24.27% 加速） |

注：加速百分比按 `(基线时间 / 优化时间 - 1) × 100%` 计算。未改策略的 `w+u > 128 MiB` 纯 MHA 大形状（第 5 行）与基线持平
（差异 <0.05%，属正常抖动），所有 12 个测试形状冷 L2 均无回退。精度与正式 ATK 验收记录见
`tests/atk/chunk_kda_bwd_recompute/README.md` 新增验收章节。
