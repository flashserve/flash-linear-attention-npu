# ChunkFwdH CP 切分设计

[设计文档](design.md) | [API 文档](api.md)

本文档描述 `ChunkFwdH` 的 arch22（DAV_2201）时间轴切分路径（下称 CP，cross-core
prefix scan）：动机、算法、准入、调度、同步、资源与精度边界，并给出可行性论证所依赖的
实测证据。CP 无新增公开 API，入口为原 kernel 内的运行时分支。

## 1. 问题：并行度结构性不足

`ChunkFwdH` 每个 `(batch, value head)` 维护一条独立的 FP32 rolling state 递推链，
chunk 之间严格串行（`R_{c+1}` 依赖 `R_c`）。唯一的并行维度是 `B×HV` 条链。

910B3 有 20 个 AIC。原 gated 模板把链摊到核上、每核一条链；链数不足时剩余 AIC
闲置，而每条链仍要串行扫完全部 N 个 chunk。典型 decode/短 batch 场景
（B=1、HV≤8）下基线核利用率不足一半，序列越长浪费越大——瓶颈不是算力不够，
而是**串行链太长、链数太少喂不饱核**。

CP 的切入点：把时间轴切段，用「摘要—合并—重算」把闲置核转换成对时间维的并行。

## 2. 算法

### 2.1 原始递推公式

CP 的推导起点是算子本身的逐 chunk 递推（完整语义见 [design.md](design.md)
第 2 节，含 gk-only 分支；CP 只覆盖 scalar-g）。对每个 value head 的第 `c` 个
chunk，记 `E` 为 exp（`use_exp2=true` 时为 exp2），`d_c[t] = E(g_c[last] - g_c[t])`
为 chunk 内 token `t` 到 chunk 末的衰减、`alpha_c = E(g_c[last])` 为整 chunk 衰减，
`W_c/K_c/U_c` 均为 `[64,128]`、状态 `R_c` 为 `[128,128]`：

```text
H_c     = cast_BF16(R_c)                        # 当前状态量化进 GEMM
P_c     = W_c @ H_c                             # BF16 输入、FP32 累加
Z_c     = fp32(U_c) - P_c                       # 新值减去旧状态对新键的响应
V_c_new = cast_BF16(Z_c)                        # 公开输出 v_new

right_c = cast_BF16(diag(d_c) @ Z_c)            # 增量按 token 年龄衰减（BF16）
D_c     = K_c^T @ right_c                       # 第二次 GEMM，FP32 累加
R_{c+1} = alpha_c · R_c + D_c                   # 状态更新：衰减旧状态 + 注入增量
```

直觉读法：状态是「记忆」；每个 chunk 先用记忆预测当前值应贡献多少（`W@H`），
把误差（`U - W@H`，即 delta）按门控衰减后写回记忆（`K^T @ right`），同时旧记忆
整体衰减（`alpha·R`）。`diag(d_c)` 把长度 64 的向量变成对角阵，实现逐 token
缩放（chunk 末 token 衰减为 1、开头 token 衰减最多）；实现上并不构造 64×64
对角阵，而是把 `d_c` 广播成同形缩放矩阵逐元素乘，等价且更省。

CP 切分不改动上述任何一步——阶段 1/3 的段内扫描执行的正是这套公式，
只在初态与 U 上做替换（见 2.3/2.4 节）。

### 2.2 仿射改写

把上式括号展开、含 `R_c` 的项收集后，每个 chunk 是状态的仿射映射。忽略各处
BF16 舍入（有限精度下的界限见第 6 节）：

```text
a_c = alpha_c·I - K_c^T @ diag(d_c) @ W_c     （旧状态经过本 chunk 的变化规则）
b_c =         K_c^T @ diag(d_c) @ U_c         （零初态下本 chunk 自身积累）
R_{c+1} = a_c @ R_c + b_c
```

矩阵乘满足结合律（保持乘法顺序不可交换），整段 `[l_p, r_p)` 的作用可合成两个
128×128 矩阵：

```text
A_p = a_{r-1} @ ... @ a_l                     （段的线性变换摘要）
B_p = 从零初态扫描本段得到的末态                （段的零输入响应）
S_{p+1} = A_p @ S_p + B_p                     （段边界状态，K-first；V-first 为 S@A+B）
```

**A/B 只依赖本段输入，不依赖真实前缀状态**——这是切分可行性的数学核心：各段
摘要可由不同核组并行计算。GPU 侧 fla-org 同结构的 intra-card CP（intracard_pre_scan
→ merge → 重算）是本方案的参考来源；分段阈值、核数与数值行为不照搬。

### 2.3 不构造 a_c：复用扫描核提取摘要

实现不显式构造 `a_c`/`A_p` 的矩阵乘积链，而是**复用生产扫描核，只改扫描初态与输入**：

| 扫描 | 初态 | 输入 | 末态等于 |
| --- | --- | --- | --- |
| 求 `B_p` | 零矩阵 0 | 真实 K/W/U/g | `A_p@0 + B_p = B_p` |
| 求 `A_p` | 单位阵 I | 真实 K/W/g，U 置零 | `A_p@I + 0 = A_p` |

`cpZeroU` 标志让 Stage1 直接跳过 U 的 GM 装载（UB 常驻零块），其余计算与正常扫描
逐指令相同。这一设计是工程可行性的关键：CP 的阶段 1/3 完整继承生产路径的全部优化
（bulk S1/S3、FP32 state 常驻 UB、紧凑 gate 广播），不新增第二套扫描引擎。

段 0 无需摘要：直接从用户初态扫描，末态即 `S_1`，且该遍的 H/v_new 就是正式输出。
尾段无需摘要：没有后继段要启动。`A_0` 与尾段 A/B 均不计算。

### 2.4 三阶段流程

```text
初始化:  前 M 条链的 AIV 写 identity（128×128 单位阵）与 zeroU
   ↓ SyncAll
阶段1 摘要:  段0：真实初态 → S_1 + 正式 H/v_new
             中间段 p=1..S-2：B_p 扫描 + A_p 扫描（组内先后，不同组并行）
   ↓ SyncAll（首 Prepare 后再一次）
阶段2 merge: p=1..S-2 逐轮：BF16 输入 GEMM(A_p, S_p) → FP32 + B_p → seed[p+1]
   ↓ 每轮 Cube 后、Vector 后各一次 SyncAll（共 2S-1 次全局栅栏）
阶段3 重算:  段1..S-1 各自从 seed[p] 用真实输入扫描 → 正式 H/v_new；
             尾段按需写公开 final_state，其余段末态写私有 B 槽
```

段间可并行、段内仍按 chunk 顺序递推。merge 的顺序依赖在单链内，不同
`(batch, head)` 链的 merge GEMM 并行（前 M 个 AIC 每核一链）。内部
`CpPolicy::STORE_FINAL` 恒 true：nofinal 场景各段也写私有末态以维持 bulk 路径，
不解引用用户空指针——代价是 nofinal 相较原模板多一次末 chunk 更新。

### 2.5 关键路径分析

以原始用例（N=176、S=5，边界 58/27/27/27/37）为例：

- **阶段 1**：首段 58 chunk 是关键路径；中间段每段扫 2×27 chunk（B 遍+A 遍），
  与首段并行，不超过首段。
- **阶段 3**：首段 58 chunk 与各段 27/37 chunk 并行，关键路径仍是首段 58。
- **总关键路径** ≈ 58+27 = 85 chunk < 原路径 176 chunk，另加 merge（S-2 次
  128×128 小 GEMM）与 2S-1 次全局栅栏。
- **总扫描量** 每链 = n0 + 3×(S-2)×m + n_tail = 338 chunk（原 176），
  约为 1.9 倍。

即 CP 用约 1.9 倍总功换取约一半的串行深度。在核大量闲置的欠载区间，总功
不是瓶颈、串行深度才是——这是收益可行性的定性论证，定量门槛见第 3 节。

## 3. 准入

CP 有固定成本：workspace +9 MiB、2S-1 次全核参与的全局栅栏、merge GEMM 链、
总扫描量 ×1.9。链多序列短时是净亏损。host 在 `Tiling4ChunkFwdH` 与
`ChunkFwdHTilingProcessor::Process` 用与门裁决，任一不满足则 `cpSegments=0`
完整回退原路径：

**功能硬条件**：arch22（DAV_2201）、scalar-g（非 gk）、StateT=FP32（初态/末态
dtype 解析优先级同 [design.md](design.md) 第 9 节）、B=1、dense 无 cu_seqlens、
BNSD、K=V=128、chunk_size=64、T%64=0。

**性能门槛**（C=平台查询 AIC 数，910B3 为 20；M=B×HV 链数；N=T/64）：

```text
① M ≤ C/2                    原模板每核一链的欠载区间
② N ≥ 80（T ≥ 5120）          摊薄固定成本的最小扫描长度
③ 10·M ≤ 3·C 或 N ≥ 128       核利用率 ≤30%，或 T ≥ 8192
④ S = min(⌊C/P⌋, ⌊N/16⌋-1) ≥ 3   至少 3 段（P = ceil(HV/2)）
```

门槛来自 B=1 实测的负收益边界：HV≥8 且 T≤5120 时 CP 为 0.93–0.95×（rnd06/rnd08，
基线已较满载，调度开销是净罚金），③⑤ 圈掉该区域。这是启发式门控，
不保证门槛内每个 shape 都有 5% 以上收益；边界 shape 收益见第 7 节。

kernel 侧 `RunFwdHCp` 只读 `tiling.cpSegments`，与 host 谓词同源，
不存在两侧判定失配导致的 flag 配对残缺。分派顺序：CP → gated → 通用模板，
逐级 fallback。

## 4. 调度与核映射

### 4.1 段边界

```text
q = N/(S+1);  l_0=0;  l_p = 2q + (p-1)·m;  r_p = n0+p·m（尾段吃余数到 N）
m = (S==5 ? q-2 : q)     # 五段中段 -2 是 20 核实测的负载平衡参数
```

首段取 2q：它在阶段 1 和阶段 3 都是关键路径，分得双倍长度换取其余段并行后
关键路径最短。段 token 起点为 64·l_p；输入保留全 T stride，输出 H 基址按段偏移。

### 4.2 核映射（FwdHCpBuildCoreWork）

摘要阶段处理段 0..S-2、重算阶段处理段 1..S-1，各 G=S-1 个工作组。每组基础
P=B·ceil(HV/2) 个 AIC（CG2：1 AIC 串行 2 head 的 Cube，2 AIV 各 1 head）；
剩余 E=L-G·P 个核用于把双 head 核拆成单 head（CG1），每组上限 M 个核。
**摘要优先扩前面的组（首段长）、重算优先扩后面的组（尾段兜余数）**。
组内按 batch 连续分配，工作项不跨 batch；奇数 HV 与 HV=1 由
`hvBegin = localCore < d ? 2·localCore : localCore+d` 映射覆盖。

merge 阶段：GEMM 用前 M 个 AIC 每核一链，prepare/add 用前 M 个 AIV。
初始化/merge/重算的全部核均参与全局同步，**空闲核不得提前返回**。

`SetBlockDim(L)`（L=min(C,(S-1)·M)），`SetScheduleMode(1)`；kernel 用
`GetBlockNum()` 读取，不猜物理核数。

### 4.3 原始用例映射（C=20）

| 段 p | chunk | 摘要 AIC | 重算 AIC |
| ---: | --- | --- | --- |
| 0 | [0,58) | 0..7 CG1×8 | 不重算 |
| 1 | [58,85) | 8..11 CG2×4 | 0..3 CG2×4 |
| 2 | [85,112) | 12..15 CG2×4 | 4..7 CG2×4 |
| 3 | [112,139) | 16..19 CG2×4 | 8..11 CG2×4 |
| 4 | [139,176) | — | 12..19 CG1×8 |

## 5. 同步与资源

### 5.1 同步

阶段间 `SyncAll<false>()` 共 2S-1 次（原始用例 S=5 为 9 次）：初始化后、摘要后、
首 Prepare 后、每轮 merge 的 Cube/Vector 后各一次。所有 L 个 AIC 及其 AIV 必须
参与——集合同步缺员会永久挂起。扫描内部沿用原 mode2 配对与
P/D/right/H 事件协议（flag 0/2/4/6/8），CG1 的 dummy AIV 仍消费/发布事件。
每次 `FwdHCpPass` 退出前完成尾部 credit 消费与 `PIPE_ALL` 才能复用资源；
A2 向量中间结果无通用 RAW 保证，必要的 PIPE_V 与 V/MTE 依赖不可删除。

### 5.2 workspace

CP 在原模板共用四区域之外追加（`(3S+3)·M·K·V·FP32 + cs·V·BF16`）：
A 变换、B 变换、seed 前缀各 S 槽，identity 1 槽，merge 的 BF16 left/right 输入
与 FP32 product 输出各 1 槽，zeroU 常量块。原始用例（S=5、M=8）为
9.02 MiB，总申请量 45.75 → 54.77 MiB（+19.7%，含通用保留，不等于实传量）。
片上资源不超限：单 AIV UB 192 KiB（CP 前缀向量缓冲 FP32 x/y 各 64 KiB、
BF16 x/y 各 32 KiB），AIC L1 320 KiB 沿用原 Cube 实例，每核同时驻留 head
上限仍为 2。

## 6. 精度边界

**CP 不是严格浮点结合运算**。理想推导（第 2.2 节）假设无限精度；真实实现的
摘要/merge 路径包含 BF16 转换（H/right 量化、merge 输入 cast）与 FP32 累加的
重排，段内递推与完整串行递推在有限精度下不逐位一致。因此：

- CP 的验收标准是既有容差（max_re 5 / avg_re 1.5 / RMS 1.5，双标杆），不是
  逐位比对；
- 必须同时检查 h/v_new/final_state 全部输出，不能只查段末；
- 新增 shape 必须实测精度，不得以历史 PASS 外推（初态、gate 衰减率、正 gate
  放大与长段摘要都可能改变误差分布）。

BF16 state 的 CP 已回退：BF16 状态写回逐 chunk 量化，与 FP32 段摘要语义冲突；
精确前缀重放的实验实现（`FwdHCpExactReplay`）比 gated 慢 13–16%，host 侧
`cpEligible` 恒排除 BF16 state。实验代码保留但生产不可达，且含固定 8 head/176
chunk 假设，不得只放开 host 开关就用于新 shape。

## 7. 可行性证据

以下均为 A2 910B3、device 2、1800 MHz、msprof Task Duration 单 kernel、
每侧 3 轮中位；BASE=f-47dd（PR1003 前）、pre-PR1451=origin/main、
PR1451=state UB 驻留、CP=本方案。精度口径为 ct.dual 双标杆。

**收益（16 条 CP 触发用例 + 原始 shape 全胜三个基线）**：

| 场景 | CP vs PR1451 | 机制 |
| --- | --- | --- |
| 欠载长序列（HV≤4、T≥8192） | 最高 7.24×（vs BASE −86%） | 基线 ≤4 链严重欠载，CP 全核并行 |
| 原始 shape（HK4/HV8/T11264） | 901→724 us，1.24× | T 长度补回较高基线利用率 |
| 中等（HV 5–6 或 T 6–8K） | 1.1–1.3× | 部分欠载有余量可补 |
| 门控外（HV≥8 且 T≤5120） | 0.93–0.95×（已由门槛挡回） | 基线满载，调度开销为净罚金 |

规律：**加速比 ∝ 基线欠载度 × T 长度 ÷ CP 固定成本**。精度 20/20 PASS
（含 gate bf16/noexp2/nofinal/vfirst0/initial fp32/noncontig 全参数交叉）。

**回退正确性（本轮补充验证，2026-12-08）**：门控未命中面 500/500 精度
通过（ATK accu2 全维度泛化用例，覆盖 g/gk、三种 state dtype、varlen、
B 1–16、T≤5K——全部正确走回退路径，零报错）。

**边界与未决项**：

1. 准入门槛为启发式，门槛内不保证逐 shape ≥5% 收益；与 #1451（gated 的
   state UB 驻留）合入后基线变化，边界 shape 需重跑配对采数按 5% 规则复核。
2. 奇数 HV/HV=1、非 20 核预算（16/21/24/32）、准入边界 shape 仅有代码静态
   推演，未全部设备验证；B>1 已实测排除（B=2+vfirst0 存在精度 bug）。
3. 泛化映射（动态核数）之后未见完整新精度报告；历史 16/16 为固定 shape
   属性口径。CP 命中面的系统精度用例集（长 T 定向）待补：本轮 1400 条
   泛化用例因生成器 log 均匀 T + 体积守卫仅 1 条命中 CP。
4. 与 #1451 无功能冲突（文件零交集，分派顺序 CP→gated 隔离），唯一耦合是
   `storeFinalState` 私有槽约定，改动 CP pass 结构前需核对。

## 8. 实现索引

| 组件 | 位置（相对算子根） |
| --- | --- |
| 准入与 workspace | `op_host/chunk_fwd_h_tiling.cpp`、`op_host/chunk_fwd_h_tiling_processor.h` |
| 三阶段调度、A/B/seed 布局、merge | `op_kernel/arch22/chunk_fwd_h_cp.h` |
| CP 扫描与 merge GEMM、D 物理布局 | `op_kernel/arch22/chunk_fwd_h_cube.h` |
| bulk S1/S3、零 U 装载、跨核协议 | `op_kernel/arch22/chunk_fwd_h_vec.h` |
| 分派入口 | `op_kernel/chunk_fwd_h.cpp`（`RunFwdHTyped`：CP → gated → 通用） |

优化保留项：首段正式输出复用、省 A_0/尾段摘要、摘要 v_new 跳过写回（仅段 0
保留）、零 U 装载跳过、FP32 state 常驻 UB、bulk S1/S3、紧凑 gate 广播、
seed 驻留复用（merge Add 后 x_ 直通下轮 Prepare）、首尾 CG1 扩核、五段
中段平衡（q-2）。已否决项（direct-D、merge 拆 16 核、去 SyncAll、UB alpha
替代标量 Axpy 等）与各自实测数字见变更历史，不因 API/屏障数量减少而复活。
