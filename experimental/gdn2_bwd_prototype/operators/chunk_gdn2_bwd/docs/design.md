# GDN2 反向 Atlas A3系列产品设计方案

## 1. 目标

主模型 case：B=16,T=4096,H=32,C=64,DK=DV=128。性能目标：研发阶段按完整反向吞吐 0.5×H200，即耗时≤2×同边界 H200；A5 后续为 1.0×。A3 不替代说明书的 A2 产品验收。完整支持域、gate、norm、保存量与输出约定见 api.md。

本方案一次 kernel launch 内完成重计算、正向状态重建、Prepare、反向状态扫描、标准 WY、逐对 local、gate 和 norm 收尾。主策略 PHASE；容量受限时用同一数学链的 SEQ_FINALIZE。A3 首实现位于 implementation，设备精度及启动形态的证据以 validation.md 为准。用户于 2026-11-01 明确要求 H200 后补、性能保持参数化并继续实现，数值性能门禁暂缓，不能据此宣称性能达标。

### 1.1 数据类型

| 范围 | 数据 | 数据类型 |
| --- | --- | --- |
| API 输入 | q/k/v/dO、b/wg、A/Aqk | BF16 主配置；b/wg 或矩阵 FP32 用独立 key |
| API 输入 | g、状态、rstd、raw 参数 | FP32；CPU oracle FP64 |
| API 输出 | dq/dk/dv/db/dwg | 与对应输入相同，最终写回 cast |
| API 输出 | dg/dh0/dA_log/ddt_bias | FP32 |
| Vector 计算 | exp、prefix、mask、局部求和、norm | FP32；非因果位置先屏蔽再 exp |
| Cube 输入与累加 | 所有矩阵乘 | 原生 FP32；入口显式关闭 HF32；不混合 FP32×BF16 |
| 跨 Stage 交接 | Y/R/S、梯度及 GM bank | FP32；尾块物理 64 行，逻辑 c 行 |

### 1.2 理论性能上限分析

以下是可复算的条件模型。A3 已实测确认为 Ascend910_9382 / CANN 9.0.0-beta.1，但完整 Stage 的有效吞吐和 H200 时延仍缺失，保留符号而不填造微秒数，原版严格准出校验因此仍拒绝性能部分。15 组硬件准入结果见 a3-admission.md；探针耗时不能代入完整算子的性能结论。详见 performance-model.md 和 evidence/resource-model.json。

| 约束来源 | 工作量/数据量 | 峰值或带宽依据 | 理论最低耗时 | 重叠/依赖关系 | 证据 |
| --- | --- | --- | --- | --- | --- |
| AIC/Cube | 主 case 858993459200 FLOP，全部 FP32 | Pc，目标设备实测同 tile 同 dtype 吞吐 | F/Pc 秒（参数未实测） | 与另一个 work 的 Vector/MTE 流水；同链依赖不重叠 | 18 GEMM 的精确算量见 plan_model.py |
| AIV/Vector | 至少 2×2080×128×32768 个 pair exp 元素，另有乘加/scan/norm | Pe，目标 exp 吞吐 | E/Pe 秒（部分下界） | 两 AIV 分行/列独占，各自 streaming pair，不全量 rho | S21 公式；其余 Vector 成本在完整 DAG 叠入 |
| GM/MTE | API 最少一遍输入/输出加持久区至少各一写一读 | Bg，同并发访问模式有效带宽 | bytes/Bg 秒（参数未实测） | 独立 work MTE 和 Cube/V 交错；fence 前排空 | cases/model-cases.json 的 mandatory 字段 |
| 必要依赖链 | 每 seq/head 正/反 64 chunk 状态链及全局 phase fence | tau_scan，同 tile 单链微基准 | max_chunks*tau_scan 秒 | 同链不可乱序；不同 seq/head 流水 | S2–S6、S9–S13 的依赖图 |

理论最低耗时：max(Tcube,Tvector,Tgm,Tchain)，phase 细化时每 phase 求关键路径后累加。
目标耗时：2×同 case H200 完整反向时延。
理论可达性：尚不能判定；不会把仅通过结构审查称为可达。

## 2. 变量与任务映射

| 符号 | 含义 |
| --- | --- |
| C,c,DK,DV | 物理 chunk 64、有效行数 1..64、通道 128/128 |
| M,Np | chunk-head 任务总数，Np=64M；M=H×sum_s ceil(Ls/64) |
| m | sequence→head→chunk 线性索引；varlen 由 host 前缀表生成，不信任原表 num_chunk |
| P | 实际准入的 resident MIX cluster 数；每 cluster 1 AIC+2 AIV；不能假定设备核数等于可常驻数 |
| bank | 每 cluster 2 份 GM 银行，每份 960 KiB；bank=e mod 2，epoch=floor(e/2) |
| CG / batch | 一个 work=一个 chunk-head；每批 1 work，两批在途；scan 两批优先来自不同 seq/head |
| tile | L1=(64,64,64)，L0=(64,64,32)，输出 128 维按两块 64 切分 |
| Fbank | user_workspace+bank_base+(cluster*2+bank)*960 KiB |

公式中的 g 均指 STEP 解码值：STEP 直接读；PREFIX 输入直接作为 G 缓存（或逐差分得到 g）；RAW 先按 api.md 的 stable activation 得到 g 再前缀和。S0/S2/S9/S14 把 G 写入本 bank 的 32 KiB 前缀区，S4/S13/S21 读取。g 的原始 API 值在 RAW 的 S21 VJP 仍保留使用。G 不跨 work 保留 UB，因为夹有多次 Cube 与另一 bank 的计算；使用本地 GM 银行避免全局 N×DK 缓存。

```text
PHASE: P0(S0,S1) -> fence -> P1(S2..S6) -> fence -> P2(S7,S8)
       -> fence -> P3(S9..S13) -> fence -> P4(S14..S21) -> fence -> optional P5(S22)
P0/P2/P4: task m = cluster + round*P, two bank work stream
P1/P3: seqhead owner = seqhead % P; two independent seqhead chains interleaved
       each chain forward / reverse in exact chunk order
SEQ_FINALIZE: P0 -> fence -> P1 -> fence -> each owned reverse chain (S7..S21)
              -> fence -> optional P5, using local X/Q0/dR/dSnext bank regions
```

对同一个 work 的依赖必须等待；调度器在等待期间可推进另一个 work 的 ready Stage。两 bank 比较：1 bank 无法隐藏 V/C 生产消费；4 bank 增加每 cluster 1.875 MiB 且不增加一个 AIC 的计算能力，先用 2 bank，实测阻塞证明必要后再升深度。scan 仅一条链时，只能将下一 chunk 的输入预取与本 chunk 计算重叠；状态依赖本身不被虚构成并行。空/不足核任务仍参与 phase fence。

内部所有 GM 矩阵按 row-major FP32；转置通过 CATLASS layout 表达。固定源码 reference/catlass@0d78a73c192fc04741a4fd57c94080209424775c 的 BlockMmad 使用 `MmadAtlasA2Pingpong<true>`、`Arch::AtlasA2`、六个主要模板参数；公开调用接收 gmA/layoutA/gmB/layoutB/gmC/layoutC/actualShape。明确设置 HF32=false，浮点 Copy 不能套 BF16 的 fractal 步长。A3 已完成 64×64×64 原生 FP32 四种 A/B layout 的编译与设备比较，最大绝对误差 1.38518e-7；不同 Stage 的完整尺寸/stride 和有效吞吐仍待验证。

每 AIV UB 峰值 184 KiB≤192 KiB；每 AIC L1 64 KiB≤512、L0A/B 各保留 64 KiB、L0C 16 KiB≤128。已与目标 CANN 的 Ascend910_9382.ini 核对容量一致，平台运行时查询为 24 AIC/48 AIV；这不是完整 kernel 的编译资源报告。两个 GM bank 共用一组片上流水缓冲，前一片 last-reader 完成才复用，不会把两套 UB 同时占用算成一套。

实机 HBM 为 64 GiB。按当前 BF16 主配置、P=24、非 RAW 的 API+用户 workspace 估算，case 8 的 PHASE 为 66.2004 GiB、SEQ 为 48.2004 GiB；因此该配置在本机必须排除 PHASE，SEQ 还须通过实时空闲内存与系统开销检查。其余 26 例静态容量均未超过物理 HBM，但不等于实际分配已成功。完整筛查见 evidence/a3-capacity-screen.json。

S21 每 AIV 独占 token 行 [0,32) / [32,64)，row tile≤8。计算 Lq/Lb 时按源 j 流入；计算本 AIV 输出列 j 的 Rk 时另扫源 i，不向别的 AIV 梯度地址 atomic。exp 可重复算两次，换取唯一写者。各自写 dG 行和 DK 维 tail partial；AIV0 等两份 ready 后合 tail、修正 c-1、按 DK tile 做 reverse scan，独占 dg/raw 参数 partial 输出。dq/dk 的 norm 按完整 DK 行归约，同一行唯一 owner。完整 64×64×128 rho 绝不存入 UB。

## 3. Stage 总览

| Stage | 执行单元 | 主要动作 | 并行与流水关系 | 结束条件 |
| --- | --- | --- | --- | --- |
| S0 | Vector | P0 重算操作数 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S1 | Cube | P0 重算 Y/U | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S2 | Vector | P1 前向状态准备 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S3 | Cube | P1 状态到残差 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S4 | Vector | P1 残差及 decay | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S5 | Cube | P1 状态更新乘法 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S6 | Vector | P1 发布下一状态 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S7 | Vector | P2 Prepare 操作数 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S8 | Cube | P2 输出反向 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S9 | Vector | P3 反向状态准备 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S10 | Cube | P3 state 梯度分支 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S11 | Vector | P3 汇合 dR | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S12 | Cube | P3 erase 状态分支 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S13 | Vector | P3 发布反向 carry | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S14 | Vector | P4 WY 操作数 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S15 | Cube | P4 WY 第一组 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S16 | Vector | P4 dY 符号 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S17 | Cube | P4 erase 梯度 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S18 | Vector | P4 dA 汇合 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S19 | Cube | P4 逆矩阵反向左段 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S20 | Cube | P4 逆矩阵反向右段 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | FIX 完成并发布 ready |
| S21 | Vector | P4 local/gate/norm 收尾 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |
| S22 | Vector | P5 RAW 参数归约 | 与另一 bank 的就绪 Stage 流水；同链依赖 wait | MTE3 完成并发布 ready |

### 3.1 芯片规则应用检查

| 规则 | 结论 | 设计证据/不适用原因 |
| --- | --- | --- |
| R01 | 已应用 | 下表 23 Stage 分别只含 Cube 或 Vector；S16/S18 承担符号与加法 |
| R02 | 已应用 | dY→E0、dA→J→D 各有独立依赖 Stage；S15 内四个 GEMM 独立 |
| R03 | 已应用 | 第 2 章 batch=1，两批在途；比较 1/2/4 bank，scan 不同 seq/head 交错 |
| R04 | 已应用 | 所有 C/V 交接通过第 5 章用户 GM 银行；不引用 A5 直通能力 |
| R05 | 已应用 | S21 局部归约/范数保留 UB；单次 BlockMmad 内操作数按源码复用 L1。跨调用的 J/A 仍经 GM，因为固定 BlockMmad 只提供 GM 输入/输出接口，无直接保留已有 L1 操作数的入口；借 L2 复用，不虚构本地接口 |
| R06 | 已应用 | 2 GM work bank，MTE operand ping/pong；L0C 单缓冲因同 AIC FIX 必须完成后再覆盖；无理由不增份数 |
| R07 | 已应用 | UB/L1/L0A/L0B/L0C 独立列出峰值与地址；两个 AIV 各自 UB，Cube/Vector 可同时活跃 |
| R08 | 已应用 | 输入多 phase 复用/GM 中转使能 L2，rstd/初终态一次读取及最终输出不使能；每张空间表逐搬运标注 |
| R09 | 已应用 | 第 1/2 章和 api/precision-contract：先 mask 再 exp、拒绝 /b 与 K/gamma、FP32 中间及最后 cast；tail 用 c-1，保存量级联另验 |

## 4. Stage 详细设计

空间表中的 Fbank 总是第 2 章定义的本 work GM 地址。所有区间半开；同名不同 Stage 是同一数据生命周期，两个 bank 的基址不同。Snext 仅非末 chunk 写下一个 S 槽；首 chunk 的 S 来自 h0。P3 的 state_base 是当前反向链 carry，必须保留到同 bank 下一 chunk 的 S9；SEQ 还要等本 chunk S21 完成后才能换代。

### S0 · Vector：P0 重算操作数

```text
E=exp(cumsum(g))*b*K; Z=wg*V; A32=float(saved_A)
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| E | GM（用户 workspace） | Fbank + [0,32) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S17 完成才 free（含跨 phase） |
| Z | GM（用户 workspace） | Fbank + [32,64) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S15 完成才 free（含跨 phase） |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 写出；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |
| G | GM（用户 workspace） | Fbank + [881,913) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4,S13,S21 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| K | GM（API 输入） | K_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| V | GM（API 输入） | V_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| b | GM（API 输入） | b_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| wg | GM（API 输入） | wg_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| g | GM（API 输入） | g_base + 4*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S4,S9,S13,S14,S21 完成才 free（含跨 phase） |
| A | GM（API 输入） | A_base + elem_bytes*m*64*64；本次有效量 64*64*elem_bytes B；BF16 8 KiB / FP32 16 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14 完成才 free（含跨 phase） |
| a_log | GM（API 输入） | a_log_base + 4*h；本次有效量 4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| dt_bias | GM（API 输入） | dt_bias_base + 4*h*128；本次有效量 512 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S1 · Cube：P0 重算 Y/U

```text
Y=A32@E; U=A32@Z  # independent GEMMs
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Y | GM（用户 workspace） | Y_base + m*32 KiB；[0,32) KiB | 使能 | 写出；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S12 完成才 free（含跨 phase） |
| U | GM（用户 workspace） | R_base + m*32 KiB；[0,32) KiB | 使能 | 写出；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S4 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |
| E | GM（用户 workspace） | Fbank + [0,32) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S17 完成才 free（含跨 phase） |
| Z | GM（用户 workspace） | Fbank + [32,64) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S15 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S2 · Vector：P1 前向状态准备

```text
G=cumsum(g); Kt=exp(G[c-1]-G)*K; S_m=(h0 if first else previous Snext)
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Kt | GM（用户 workspace） | Fbank + [96,128) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S5,S10 完成才 free（含跨 phase） |
| S | GM（用户 workspace） | S_base + m*64 KiB；[0,64) KiB | 使能 | 写出；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S4,S8,S15,S21 完成才 free（含跨 phase） |
| G | GM（用户 workspace） | Fbank + [881,913) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4,S13,S21 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| K | GM（API 输入） | K_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| g | GM（API 输入） | g_base + 4*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S4,S9,S13,S14,S21 完成才 free（含跨 phase） |
| h0 | GM（API 输入） | h0_base + 4*(seq*H+h)*128*128；本次有效量 64 KiB | 不使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S2 完成才 free（含跨 phase） |
| a_log | GM（API 输入） | a_log_base + 4*h；本次有效量 4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| dt_bias | GM（API 输入） | dt_bias_base + 4*h*128；本次有效量 512 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S3 · Cube：P1 状态到残差

```text
RS=Y@S
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| RS | GM（用户 workspace） | Fbank + [160,192) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Y | GM（用户 workspace） | Y_base + m*32 KiB；[0,32) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S12 完成才 free（含跨 phase） |
| S | GM（用户 workspace） | S_base + m*64 KiB；[0,64) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S4,S8,S15,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S4 · Vector：P1 残差及 decay

```text
R=U-RS; state_base=exp(G[c-1])[:,None]*S
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| R | GM（用户 workspace） | R_base + m*32 KiB；[0,32) KiB | 使能 | 写出；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S5,S8,S15 完成才 free（含跨 phase） |
| state_base | GM（用户 workspace） | Fbank + [192,256) KiB；单份 64 KiB | 使能 | 写出；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S6,S9 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| U | GM（用户 workspace） | R_base + m*32 KiB；[0,32) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S4 完成才 free（含跨 phase） |
| RS | GM（用户 workspace） | Fbank + [160,192) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4 完成才 free（含跨 phase） |
| S | GM（用户 workspace） | S_base + m*64 KiB；[0,64) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S4,S8,S15,S21 完成才 free（含跨 phase） |
| g | GM（API 输入） | g_base + 4*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S4,S9,S13,S14,S21 完成才 free（含跨 phase） |
| G | GM（用户 workspace） | Fbank + [881,913) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4,S13,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S5 · Cube：P1 状态更新乘法

```text
state_update=Kt.T@R
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| state_update | GM（用户 workspace） | Fbank + [256,320) KiB；单份 64 KiB | 使能 | 写出；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S6 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Kt | GM（用户 workspace） | Fbank + [96,128) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S5,S10 完成才 free（含跨 phase） |
| R | GM（用户 workspace） | R_base + m*32 KiB；[0,32) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S5,S8,S15 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S6 · Vector：P1 发布下一状态

```text
S_(m+1)=state_base+state_update; final chunk need not retain final S
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Snext | GM（用户 workspace） | S_base + next_chunk_m*64 KiB；[0,64) KiB | 使能 | 写出；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；仅最终输出消费者在 kernel 返回后读取 |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| state_base | GM（用户 workspace） | Fbank + [192,256) KiB；单份 64 KiB | 使能 | 读取/保护；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S6,S9 完成才 free（含跨 phase） |
| state_update | GM（用户 workspace） | Fbank + [256,320) KiB；单份 64 KiB | 使能 | 读取/保护；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S6 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S7 · Vector：P2 Prepare 操作数

```text
dO32=float(dO); A32=float(saved_Aqk)
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dO32 | GM（用户 workspace） | Fbank + [128,160) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S8,S10 完成才 free（含跨 phase） |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 写出；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dO | GM（API 输入） | dO_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S7,S9 完成才 free（含跨 phase） |
| Aqk | GM（API 输入） | Aqk_base + elem_bytes*m*64*64；本次有效量 64*64*elem_bytes B；BF16 8 KiB / FP32 16 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S7 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S8 · Cube：P2 输出反向

```text
X_raw=dO32@R.T; dR0=A32.T@dO32; Q0=dO32@S.T
# X has a logical inclusive-causal mask; dR0 initially occupies dR region.
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| X | GM（用户 workspace） | X_base + m*16 KiB；[0,16) KiB；SEQ 则 Fbank + [688,704) KiB | 使能 | 写出；FP32，形状 64×64；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S21 完成才 free（含跨 phase） |
| dR | GM（用户 workspace） | dR_base + m*32 KiB；[0,32) KiB；SEQ 则 Fbank + [736,768) KiB | 使能 | 写出；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S11,S12,S15 完成才 free（含跨 phase） |
| Q0 | GM（用户 workspace） | Q0_base + m*32 KiB；[0,32) KiB；SEQ 则 Fbank + [704,736) KiB | 使能 | 写出；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S21 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dO32 | GM（用户 workspace） | Fbank + [128,160) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S8,S10 完成才 free（含跨 phase） |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |
| R | GM（用户 workspace） | R_base + m*32 KiB；[0,32) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S5,S8,S15 完成才 free（含跨 phase） |
| S | GM（用户 workspace） | S_base + m*64 KiB；[0,64) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S4,S8,S15,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S9 · Vector：P3 反向状态准备

```text
G=cumsum(g); Qg=scale*exp(G)*Q; Kt=exp(G[c-1]-G)*K; dO32=float(dO)
dSnext= dht if last_chunk else previous_reverse_carry
# Empty sequence: write dh0=dht or zero, without touching token tensors.
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Qg | GM（用户 workspace） | Fbank + [64,96) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S10 完成才 free（含跨 phase） |
| Kt | GM（用户 workspace） | Fbank + [96,128) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S5,S10 完成才 free（含跨 phase） |
| dO32 | GM（用户 workspace） | Fbank + [128,160) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S8,S10 完成才 free（含跨 phase） |
| dSnext | GM（用户 workspace） | dSnext_base + m*64 KiB；[0,64) KiB；SEQ 则 Fbank + [768,832) KiB | 使能 | 写出；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S10,S13,S15,S21 完成才 free（含跨 phase） |
| G | GM（用户 workspace） | Fbank + [881,913) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4,S13,S21 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Q | GM（API 输入） | Q_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S9,S21 完成才 free（含跨 phase） |
| K | GM（API 输入） | K_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| g | GM（API 输入） | g_base + 4*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S4,S9,S13,S14,S21 完成才 free（含跨 phase） |
| dO | GM（API 输入） | dO_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S7,S9 完成才 free（含跨 phase） |
| dht | GM（API 输入） | dht_base + 4*(seq*H+h)*128*128；本次有效量 64 KiB | 不使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S9 完成才 free（含跨 phase） |
| state_base | GM（用户 workspace） | Fbank + [192,256) KiB；单份 64 KiB | 使能 | 读取/保护；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S6,S9 完成才 free（含跨 phase） |
| a_log | GM（API 输入） | a_log_base + 4*h；本次有效量 4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| dt_bias | GM（API 输入） | dt_bias_base + 4*h*128；本次有效量 512 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S10 · Cube：P3 state 梯度分支

```text
interR=Kt@dSnext; Qstate=Qg.T@dO32
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| interR | GM（用户 workspace） | Fbank + [448,480) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S11 完成才 free（含跨 phase） |
| Qstate | GM（用户 workspace） | Fbank + [320,384) KiB；单份 64 KiB | 使能 | 写出；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S13 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Kt | GM（用户 workspace） | Fbank + [96,128) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S5,S10 完成才 free（含跨 phase） |
| dSnext | GM（用户 workspace） | dSnext_base + m*64 KiB；[0,64) KiB；SEQ 则 Fbank + [768,832) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S10,S13,S15,S21 完成才 free（含跨 phase） |
| Qg | GM（用户 workspace） | Fbank + [64,96) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S10 完成才 free（含跨 phase） |
| dO32 | GM（用户 workspace） | Fbank + [128,160) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S8,S10 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S11 · Vector：P3 汇合 dR

```text
dR=dR0+interR
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dR | GM（用户 workspace） | dR_base + m*32 KiB；[0,32) KiB；SEQ 则 Fbank + [736,768) KiB | 使能 | 写出；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S11,S12,S15 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dR | GM（用户 workspace） | dR_base + m*32 KiB；[0,32) KiB；SEQ 则 Fbank + [736,768) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S11,S12,S15 完成才 free（含跨 phase） |
| interR | GM（用户 workspace） | Fbank + [448,480) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S11 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S12 · Cube：P3 erase 状态分支

```text
Ystate=Y.T@dR
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Ystate | GM（用户 workspace） | Fbank + [384,448) KiB；单份 64 KiB | 使能 | 写出；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S13 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Y | GM（用户 workspace） | Y_base + m*32 KiB；[0,32) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S12 完成才 free（含跨 phase） |
| dR | GM（用户 workspace） | dR_base + m*32 KiB；[0,32) KiB；SEQ 则 Fbank + [736,768) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S11,S12,S15 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S13 · Vector：P3 发布反向 carry

```text
state_base=Qstate+exp(G[c-1])[:,None]*dSnext-Ystate
if first_chunk: dh0=state_base
# dSnext remains protected through S15 and S21.
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| state_base | GM（用户 workspace） | Fbank + [192,256) KiB；单份 64 KiB | 使能 | 写出；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S6,S9 完成才 free（含跨 phase） |
| dh0 | GM（API 输出） | dh0_base + 4*(seq*H+h)*128*128；本次有效量 64 KiB | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Qstate | GM（用户 workspace） | Fbank + [320,384) KiB；单份 64 KiB | 使能 | 读取/保护；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S13 完成才 free（含跨 phase） |
| Ystate | GM（用户 workspace） | Fbank + [384,448) KiB；单份 64 KiB | 使能 | 读取/保护；FP32，形状 128×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S13 完成才 free（含跨 phase） |
| g | GM（API 输入） | g_base + 4*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S4,S9,S13,S14,S21 完成才 free（含跨 phase） |
| dSnext | GM（用户 workspace） | dSnext_base + m*64 KiB；[0,64) KiB；SEQ 则 Fbank + [768,832) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S10,S13,S15,S21 完成才 free（含跨 phase） |
| G | GM（用户 workspace） | Fbank + [881,913) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4,S13,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S14 · Vector：P4 WY 操作数

```text
E=exp(cumsum(g))*b*K; Z=wg*V; A32=float(saved_A)
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| E | GM（用户 workspace） | Fbank + [0,32) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S17 完成才 free（含跨 phase） |
| Z | GM（用户 workspace） | Fbank + [32,64) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S15 完成才 free（含跨 phase） |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 写出；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |
| G | GM（用户 workspace） | Fbank + [881,913) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4,S13,S21 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| K | GM（API 输入） | K_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| V | GM（API 输入） | V_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| b | GM（API 输入） | b_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| wg | GM（API 输入） | wg_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| g | GM（API 输入） | g_base + 4*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S4,S9,S13,S14,S21 完成才 free（含跨 phase） |
| A | GM（API 输入） | A_base + elem_bytes*m*64*64；本次有效量 64*64*elem_bytes B；BF16 8 KiB / FP32 16 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14 完成才 free（含跨 phase） |
| a_log | GM（API 输入） | a_log_base + 4*h；本次有效量 4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| dt_bias | GM（API 输入） | dt_bias_base + 4*h*128；本次有效量 512 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S15 · Cube：P4 WY 第一组

```text
dY_positive=dR@S.T; dZ=A32.T@dR
dAwrite=dR@Z.T; F=R@dSnext.T  # four independent GEMMs
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dY | GM（用户 workspace） | Fbank + [480,512) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S16,S17 完成才 free（含跨 phase） |
| dZ | GM（用户 workspace） | Fbank + [512,544) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S21 完成才 free（含跨 phase） |
| dAwrite | GM（用户 workspace） | Fbank + [576,592) KiB；单份 16 KiB | 使能 | 写出；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S18 完成才 free（含跨 phase） |
| F | GM（用户 workspace） | Fbank + [656,688) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S21 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dR | GM（用户 workspace） | dR_base + m*32 KiB；[0,32) KiB；SEQ 则 Fbank + [736,768) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S11,S12,S15 完成才 free（含跨 phase） |
| S | GM（用户 workspace） | S_base + m*64 KiB；[0,64) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S4,S8,S15,S21 完成才 free（含跨 phase） |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |
| Z | GM（用户 workspace） | Fbank + [32,64) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S15 完成才 free（含跨 phase） |
| R | GM（用户 workspace） | R_base + m*32 KiB；[0,32) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S5,S8,S15 完成才 free（含跨 phase） |
| dSnext | GM（用户 workspace） | dSnext_base + m*64 KiB；[0,64) KiB；SEQ 则 Fbank + [768,832) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S10,S13,S15,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S16 · Vector：P4 dY 符号

```text
dY=-dY_positive
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dY | GM（用户 workspace） | Fbank + [480,512) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S16,S17 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dY | GM（用户 workspace） | Fbank + [480,512) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S16,S17 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S17 · Cube：P4 erase 梯度

```text
E0=A32.T@dY; dAerase=dY@E.T
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| E0 | GM（用户 workspace） | Fbank + [544,576) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S21 完成才 free（含跨 phase） |
| dAerase | GM（用户 workspace） | Fbank + [592,608) KiB；单份 16 KiB | 使能 | 写出；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S18 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |
| dY | GM（用户 workspace） | Fbank + [480,512) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S16,S17 完成才 free（含跨 phase） |
| E | GM（用户 workspace） | Fbank + [0,32) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S17 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S18 · Vector：P4 dA 汇合

```text
dA=dAwrite+dAerase
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dA | GM（用户 workspace） | Fbank + [608,624) KiB；单份 16 KiB | 使能 | 写出；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S19 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dAwrite | GM（用户 workspace） | Fbank + [576,592) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S18 完成才 free（含跨 phase） |
| dAerase | GM（用户 workspace） | Fbank + [592,608) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S18 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S19 · Cube：P4 逆矩阵反向左段

```text
J=dA@A32.T
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| J | GM（用户 workspace） | Fbank + [624,640) KiB；单份 16 KiB | 使能 | 写出；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S20 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dA | GM（用户 workspace） | Fbank + [608,624) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S19 完成才 free（含跨 phase） |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S20 · Cube：P4 逆矩阵反向右段

```text
D_raw=A32.T@J
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| D | GM（用户 workspace） | Fbank + [640,656) KiB；单份 16 KiB | 使能 | 写出；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S21 完成才 free（含跨 phase） |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A32 | GM（用户 workspace） | Fbank + [865,881) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S1,S8,S15,S17,S19,S20 完成才 free（含跨 phase） |
| J | GM（用户 workspace） | Fbank + [624,640) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S20 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| A/B ping/pong | L1 | L1[0,16)/[16,32) KiB (A)；L1[32,48)/[48,64) KiB (B) | 不涉及 | 64×64 FP32；各 2 份，共 64 KiB；原生 BlockMmad 源码固定偏移；MTE1 最后读后复用 |
| A fragments | L0A | L0A[0,8) KiB / L0A[32,40) KiB；保留 L0A[0,64) KiB | 不涉及 | 64×32 FP32，2 份；源码 stride=32 KiB，不自行压紧；M 完成后 free |
| B fragments | L0B | L0B[0,8) KiB / L0B[32,40) KiB；保留 L0B[0,64) KiB | 不涉及 | 32×64 FP32，2 份；M 完成后 free |
| C tile | L0C | L0C[0,16) KiB | 不涉及 | 64×64 FP32，单缓冲；同 work 不同 output tile 复用，FIX 完成后才清零；不额外分配第二 C |

### S21 · Vector：P4 local/gate/norm 收尾

```text
D=-tril(D_raw,-1); X=tril(X_raw)
Lq_i=sum(j<=i) X_ij*K_j*exp(G_i-G_j)
Lb_i=sum(j<i) D_ij*K_j*exp(G_i-G_j)
Rk_j=sum(i>=j) scale*X_ij*Q_i*exp(G_i-G_j)+sum(i>j) D_ij*b_i*K_i*exp(G_i-G_j)
dq=scale*exp(G)*Q0+scale*Lq
dk=exp(G)*b*E0+delta*F+b*Lb+Rk; db=exp(G)*K*E0+K*Lb
dv=dZ*wg; dwg=dZ*V
dG=scale*Q*exp(G)*Q0+b*K*exp(G)*E0-K*delta*F+scale*Q*Lq+b*K*Lb-K*Rk
tail=exp(G[c-1])*sum_DV(dSnext*S)+sum_rows(K*delta*F)
dG[c-1]+=tail; dg=reverse_cumsum(dG)
# optional RAW activation VJP and norm VJP, then cast final outputs
# raw mode also writes per-chunk dA_log/ddt_bias partials.
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dq | GM（API 输出） | dq_base + sizeof(output)*(t_global*H+h)*128；本次有效量 c*128*sizeof(output) B；满块 BF16 16 KiB / FP32 32 KiB | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |
| dk | GM（API 输出） | dk_base + sizeof(output)*(t_global*H+h)*128；本次有效量 c*128*sizeof(output) B；满块 BF16 16 KiB / FP32 32 KiB | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |
| dv | GM（API 输出） | dv_base + sizeof(output)*(t_global*H+h)*128；本次有效量 c*128*sizeof(output) B；满块 BF16 16 KiB / FP32 32 KiB | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |
| db | GM（API 输出） | db_base + sizeof(output)*(t_global*H+h)*128；本次有效量 c*128*sizeof(output) B；满块 BF16 16 KiB / FP32 32 KiB | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |
| dwg | GM（API 输出） | dwg_base + sizeof(output)*(t_global*H+h)*128；本次有效量 c*128*sizeof(output) B；满块 BF16 16 KiB / FP32 32 KiB | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |
| dg | GM（API 输出） | dg_base + sizeof(output)*(t_global*H+h)*128；本次有效量 c*128*sizeof(output) B；满块 BF16 16 KiB / FP32 32 KiB | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |
| dG | GM（用户 workspace） | Fbank + [832,864) KiB；单份 32 KiB | 使能 | 写出；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；仅最终输出消费者在 kernel 返回后读取 |
| tail_partials | GM（用户 workspace） | Fbank + [864,865) KiB；单份 1 KiB | 使能 | 写出；FP32，形状 2×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；仅最终输出消费者在 kernel 返回后读取 |
| raw_partials | GM（用户 workspace） | partial_base + m*1024 B；[0,1024) B | 使能 | 写出；FP32 129 项/块，物理 1024 B 对齐；只在 RAW 分配；S21 两 AIV 合并后写一次，S22 读一次释放 |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| Q | GM（API 输入） | Q_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S9,S21 完成才 free（含跨 phase） |
| K | GM（API 输入） | K_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| V | GM（API 输入） | V_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| b | GM（API 输入） | b_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| wg | GM（API 输入） | wg_base + elem_bytes*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*elem_bytes B；满块 BF16 16 KiB / FP32 32 KiB | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S14,S21 完成才 free（含跨 phase） |
| g | GM（API 输入） | g_base + 4*(b*sB+t*sT+h*sH+d)；本次有效量 c*128*4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S4,S9,S13,S14,S21 完成才 free（含跨 phase） |
| Q0 | GM（用户 workspace） | Q0_base + m*32 KiB；[0,32) KiB；SEQ 则 Fbank + [704,736) KiB | 使能 | 读取/保护；FP32，形状 64×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S21 完成才 free（含跨 phase） |
| E0 | GM（用户 workspace） | Fbank + [544,576) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S21 完成才 free（含跨 phase） |
| F | GM（用户 workspace） | Fbank + [656,688) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S21 完成才 free（含跨 phase） |
| X | GM（用户 workspace） | X_base + m*16 KiB；[0,16) KiB；SEQ 则 Fbank + [688,704) KiB | 使能 | 读取/保护；FP32，形状 64×64；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S21 完成才 free（含跨 phase） |
| D | GM（用户 workspace） | Fbank + [640,656) KiB；单份 16 KiB | 使能 | 读取/保护；FP32，形状 64×64；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S21 完成才 free（含跨 phase） |
| dZ | GM（用户 workspace） | Fbank + [512,544) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S21 完成才 free（含跨 phase） |
| dSnext | GM（用户 workspace） | dSnext_base + m*64 KiB；[0,64) KiB；SEQ 则 Fbank + [768,832) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S10,S13,S15,S21 完成才 free（含跨 phase） |
| S | GM（用户 workspace） | S_base + m*64 KiB；[0,64) KiB | 使能 | 读取/保护；FP32，形状 128×128；每 chunk-head 1 份；U/R 仅 S4 安全覆盖；写一次后按本表各消费者读取（dR 于 S8/S11 两次写），跨 phase 保持；逻辑消费者 S3,S4,S8,S15,S21 完成才 free（含跨 phase） |
| q_rstd | GM（API 输入） | q_rstd_base + 4*(b*sB+t*sT+h*sH)；本次有效量 c*4 B | 不使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S21 完成才 free（含跨 phase） |
| k_rstd | GM（API 输入） | k_rstd_base + 4*(b*sB+t*sT+h*sH)；本次有效量 c*4 B | 不使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S21 完成才 free（含跨 phase） |
| a_log | GM（API 输入） | a_log_base + 4*h；本次有效量 4 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| dt_bias | GM（API 输入） | dt_bias_base + 4*h*128；本次有效量 512 B | 使能 | 读取/保护；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；逻辑消费者 S0,S2,S9,S14,S21 完成才 free（含跨 phase） |
| G | GM（用户 workspace） | Fbank + [881,913) KiB；单份 32 KiB | 使能 | 读取/保护；FP32，形状 64×128；2 bank×1 份，写一次，各列明消费者读一次；同 bank 不重叠 work，整个 work 的最后读取/MTE 完成后复用；逻辑消费者 S4,S13,S21 完成才 free（含跨 phase） |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

### S22 · Vector：P5 RAW 参数归约

```text
dA_log=sum_chunks(partial_a); ddt_bias=sum_chunks(partial_bias)
# Fixed ascending (sequence,chunk) order for each head/channel. Empty sum=0.
```

**本 Stage 产生/写出**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| dA_log | GM（API 输出） | dA_log_base + 4*h；本次有效量 4 B | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |
| ddt_bias | GM（API 输出） | ddt_bias_base + 4*h*128；本次有效量 512 B | 不使能 | 写出；dtype/stride 见 api.md；仅有效区搬运，可选缺省不访问；1 份 API 存储；仅最终输出消费者在 kernel 返回后读取 |

**其它 Stage 提供、当前 Stage 读取或需保护**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| raw_partials | GM（用户 workspace） | partial_base + m*1024 B；[0,1024) B | 使能 | 读取/保护；FP32 129 项/块，物理 1024 B 对齐；只在 RAW 分配；S21 两 AIV 合并后写一次，S22 读一次释放 |

**本 Stage 临时/固定**

| 对象 | 存储位置 | 分配地址 | L2Cache | 功能 |
| --- | --- | --- | --- | --- |
| 预留 operand ping/pong | UB | UB[0,32) KiB / UB[32,64) KiB | 不涉及 | 各 32 KiB，2 份共 64 KiB；初版行向量直接放临时区并显式等待本地 DMA，本区预留，不声称已实现此局部搬运重叠；跨 work C/V 流水仍保留 |
| 当前 work resident | UB | UB[64,96) KiB | 不涉及 | 32 KiB 单缓冲；保留 X/D 小块或 row 片；仅当前 AIV 使用 |
| 预留归约扩展 | UB | UB[96,128) KiB | 不涉及 | 32 KiB 单缓冲预留；初版 row tile=1，accumulator 位于临时区；不存完整 64×64×128 rho |
| G prefix | UB | UB[128,160) KiB | 不涉及 | 32 KiB 单缓冲，S0/S2/S9/S14 重算当前 work 前缀，MTE3 读完才复用；S21 逐行由 bank 读取 |
| 临时/转换/归约 | UB | UB[160,184) KiB | 不涉及 | 24 KiB；48×128 元素 FP32 向量用于 cast/exp/局部累加/scan/reduce；余下 [184,192) KiB 不使用；ReduceSum 显式指定独立临时缓冲 |

## 5. 用户额外 workspace

仅计算额外 GM，不含 API 输入、最终输出、系统 workspace 和片上空间。系统同步区大小通过实际 CANN workspace 查询追加，独立计入总设备内存预算，不混写用户区域公式。

| 区域 | 数量×单份大小 | 主模型 case 大小 |
| --- | --- | --- |
| Y | M×32 KiB，S1 写，S3/S12 最后读 | 1024 MiB |
| U/R | M×32 KiB，S1 写 U，S4 覆盖 R，S8/S15 最后读 | 1024 MiB |
| S | M×64 KiB，S2/S6 写，S3/S8/S15/S21 最后读 | 2048 MiB |
| X（PHASE） | M×16 KiB，S8 写，S21 最后读 | 512 MiB |
| Q0（PHASE） | M×32 KiB，S8 写，S21 最后读 | 1024 MiB |
| dR（PHASE） | M×32 KiB，S8 写，S11 更新，S12/S15 最后读 | 1024 MiB |
| dSnext（PHASE） | M×64 KiB，S9 写，S10/S13/S15/S21 最后读 | 2048 MiB |
| 临时银行 | P×2×960 KiB | 1.875P MiB |
| 同步诊断账本 | P×8 KiB，cacheline 隔离，非轮询替代硬件同步 | 0.0078125P MiB |
| raw 参数 partial | RAW 时 M×1024 B，其余 0 | RAW 32 MiB |

```text
align(x)=ceil(x/512)*512
Y_base=0; R_base=align(Y_base+32768*M); S_base=align(R_base+32768*M)
base_end=align(S_base+65536*M)
PHASE:
 X_base=base_end; Q0_base=align(X_base+16384*M)
 dR_base=align(Q0_base+32768*M); dSnext_base=align(dR_base+32768*M)
 bank_base=align(dSnext_base+65536*M)
SEQ:
 bank_base=base_end   # X/Q0/dR/dSnext use bank-local areas
ledger_base=align(bank_base+P*2*983040)
partial_base=align(ledger_base+P*8192)
workspace_size=align(partial_base+(M*1024 if RAW else 0))
```

PHASE 主 case 持久区 9126.806528 MB（8.5 GiB），SEQ 为 4294.967296 MB（4 GiB）；两者均另加 P 相关空间及 RAW 区。case #8 为 34/16 GiB 持久区。API 全部驻留、框架其他分配、系统区均须额外纳入可用容量校验。32 位 offset 不够；所有 size/offset/product 使用 uint64 并在加乘前检查溢出。

不做跨 bank 盲目别名。单 bank 960 KiB 中的完整区间在 evidence/resource-model.json 的 bank_regions_KiB，最大使用至 913 KiB，余量 47 KiB；不存在原方案 400 KiB raw frame 覆盖全部中转量的假设。临时区的 D/S 等绝不与尚存活的 dSnext 重叠。PHASE 结束后中间区可供下一次调用重新分配；本方案不依赖框架在 kernel 内回收内存。

## 6. 跨 Stage 同步契约

每个 slot 标签是 (phase,seqhead,chunk,epoch)，编号一致只是寻址，不代表数据完成。ready 由实际写回完成后发布；free 要等最后消费者的读与所有在途 MTE 完成。逻辑事件不假定无限硬件 flag；每 cluster 重用深度 2 的有界通道，下面列出按方向的契约，运行时按当前 phase 的固定 Stage 次序使用。

| 数据边 | Producer | Consumer | ready | free/复用条件 | 本地 pipe 完成 | 回绕/退出处理 |
| --- | --- | --- | --- | --- | --- | --- |
| V→C 操作数 | S0/S2/S4/S7/S9/S11/S14/S16/S18 | 各后继 Cube Stage | 两 AIV 完成所属行写出，由聚合者 set V2C_ready | AIC 最后 MTE2 读取完成后 set V2C_free；V 才可覆盖 operand 区 | V→MTE3→GM→event；AIC wait 后 MTE2→MTE1→M | bank 两份按严格序号轮转；跨 phase 先 drain |
| C→V 结果 | S1/S3/S5/S8/S10/S12/S15/S17/S20 | 各后继 Vector Stage | AIC FIX 写 GM 完成，分别 set C2V_ready | 两 AIV 最后 MTE2 读完成并合并 free，AIC 才复用输出 tile/GM 槽 | M→FIX→GM→event；AIV wait 后 MTE2→V | 空 row AIV 仍参与 ack，尾块不跳出通信 |
| J | S19 | S20 | FIX 完成后同 AIC event | S20 MTE2 最后读取结束 | FIX→MTE2→MTE1→M；不同 Cube Stage | 不借用仅保障 V/C 的 flag；stage 尾 drain |
| dSnext | S9 | S10/S13/S15/S21 | copy/store 完成；SEQ 同 bank carry 转存完成 | 以 S21 tail 最后读取为准，不能在 S13 发布 dSprev 时 free | MTE3/FIX 完成后发布；所有读取完成后 free | SEQ 下一 reverse chunk 先等 final_free，再复制新 carry |
| dG/tail 两行域 | S21 两 AIV | S21 AIV0 scan | 两份 MTE3 完成，各 set rows_ready | AIV0 完成读取、反向 scan、RAW partial 写完后 set scan_free | 两侧 V→MTE3；AIV0 MTE2→V→MTE3 | 空半区仍 ack；c-1 有效末行，绝不读尾 padding |
| 持久区 phase 边 | 所有活跃 cluster | 下一 phase 所有 cluster | 所有本地 pipe/通道 drain 后全核 fence | 依据第 5 章最后消费者，不把 fence 当所有数据可覆盖 | AIC/AIV 分别 drain；cluster 汇合后才全核 barrier | P 必须常驻；无任务核同样进入，固定次数；无早退 |
| raw partial | S21 | S22 | P4 完整 fence | S22 fixed-order 读完且输出写回完成 | MTE3→全核 fence→MTE2→V | M=0 写零参数；最后统一出口 drain |

```text
initialize two FREE slots per cluster; do not wait for an unseeded free token
for each phase:
    while live work or pending stage:
        for slot in round_robin(0,1):
            if new work: wait(slot_free); assign monotonically increasing tag
            if my_next_stage_dependencies_ready(slot):
                wait(required_ready)
                enqueue MTE2; wait(local_copy); execute Cube OR Vector
                complete FIX/MTE3 before set(output_ready)
                ack every input after its last physical read
                if work_final_consumer_done: set(slot_free)
    wait(all outstanding consumer acknowledgements)
    drain M/MTE1/MTE2/FIX on AIC, V/MTE2/MTE3 on both AIV
    all launched clusters execute the phase barrier (even if zero tasks)
after final phase: wait(final stores); drain event channels; return uniformly
```

固定 CATLASS cross_core_sync.hpp 暴露 CrossCoreSetFlag/WaitFlag 和有 reverse ack 的封装，并说明单向未消费 set 不得超过 15。这里深度 2、每次 slot 复用都 ack，不能把逻辑 Stage 数直接用作 flag ID。A3 实测 MIX 1 AIC:2 AIV，mailbox mode=2：V→C READY 0/1，C→V READY 2/3，V→C FREE 4/5，按 bank 取号；每一次两 AIV 均参与，包括空半区。CATLASS barrier 8/9/10 保留；目标 CANN SyncAll<false> 另占 11/12/13，全部排除出 mailbox。AIC/AIV 本地 HardEvent 按方向分开，探针 Vector 使用本地 ID6，与 Cube 组件既有事件隔离；最终主核仍需为所有边完整分配并检查事件生命周期。跨核 FREE 不能代替本核 MTE3_V：UB 输出被 Vector 重写前必须等待最后一次 MTE3 读取完成。

单 launch 是必须满足的验收条件。已在目标 A3 使用 rtGetC2cCtrlAddr→SetSyncBaseAddr 和 SyncAll<false> 验证双 bank、65 work 回绕、0/1/31/32/33/63/64 行、空 work 和 24 cluster 中仅一个有效/全部为空的退出；fence 后从相邻 cluster 读取 GM 标记全部正确。启动 blockDim 不得超过实际 GetCoreNumAic()，本机已覆盖 24；不得推广到超额 block。普通 msprof 确认探针为单个 MIX_AIC、Block Dim=24；这证明目标环境的基本同步机制可用，不证明 S0–S22 全部依赖、完整工作集下的生命周期或最终性能已验收。完整数据与限制见 a3-admission.md。

### A3 初版执行映射

每批最多两个独立 work，按 Stage→slot0→slot1 的顺序在 AIC、两 AIV 各自执行；因此 V(slot1) 可与 C(slot0) 重叠，绝不先做完一个 work 的全部 Stage 再处理另一个。独立 phase 的 work 为 cluster+2P×round、其加 P；扫描 phase 绑定两条独立 seqhead 链，同一链的下一 chunk 等当前批最终 FREE。连续 Vector S13/S14 和连续 Cube S19/S20 保持本地依赖，只有切换执行单元才发布跨核 ready；最后两侧 drain，逐 slot 汇合 FREE。每次 C→V ready 已蕴含该 Cube 的所有输入读取和 FIX 写出完成，可以同时释放对应 V→C 操作数；每次后继 V→C ready 蕴含先前 C→V 消费完成，无须重复发布额外 token。

S21 两 AIV 分别处理 token 行 [0,32)、[32,64) 和 state K 行 [0,64)、[64,128)。各自写 128 个 tail partial 到 bank.tail，使用保留的 AIV 子核 barrier 10 汇合；AIV0 再按有效行逆序扫描 dG。最终 FREE 由两 AIV 发出并由 AIC 聚合，覆盖 AIV0 scan/RAW partial 的最后写回。RAW 每 work 的 1024 B 内先放 128 个 bias partial，接着一个 a_log partial，其余 padding；S22 按 seq/chunk 固定顺序归约。无 bias 时仍计算保留区，但不输出 dbias。

Vector 初版 UB 地址固定：X/Draw 各 16 KiB 位于 [64,96) KiB，G 的完整有效/零填充块位于 [128,160) KiB，48 个 128 元素 FP32 临时向量位于 [160,184) KiB，最后 512 B 也用作非重叠时段 BF16 cast 缓冲。最大使用 184 KiB，小于 192 KiB。工作表 metadata 为每序列四个 uint64（token 起点、长度、首 work、chunk 数），由 host 校验后上传，不属于浮点 workspace。PHASE/SEQ workspace 均保留 P×8 KiB 账本地址，即使正式核不读写该诊断预留区。
