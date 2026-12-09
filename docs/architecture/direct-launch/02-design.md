# KDA / GDN 大融合直调：修改方案与详细设计

> 实施状态：完整 SDK 为设计提案。现有代码可构建四算子所需的独立 stage launcher，并已在 A2/A5 做最小设备诊断；`launch_backend`、完整 C SDK、Stable direct bridge、有界 workspace 和完整 GVA 尚未实现。不能据此认定 #675—#678 已解决或已通过验收。

接口先读 [01-interface.md](01-interface.md)，底层声明见 [api-proposal.h](api-proposal.h)。本文件只展开实现和验收，不重新定义公开参数。方案设计规则版本参考仓库 V2；现有数学子 kernel 的片上布局与事件协议优先复用，新增路径单独说明。

基线：`flashserve/flash-linear-attention-npu@da487f99bcdcc73a65ffb61773eb45d41d2a91c2`，取证日期 2026-12-07。本文是可评审的实现设计；开发原型的编译、失败和阻塞见 [validation.md](validation.md)。正式精度、性能和显存验收尚未完成，文中容量是静态核算，不能作为实测通过证据。

## 1. 目标、改动边界与实施结论

### 1.1 四个 issue 应当一起做公共层，分别完成闭环

| issue | 当前事实 | 必须完成的改动 |
| --- | --- | --- |
| [#675 KDA 正向](https://github.com/flashserve/flash-linear-attention-npu/issues/675) | 已有 `chunk_kda_fwd_direct` 样例，但只覆盖 dense BNSD，gate/beta 为 FP32，gate 输入已累计；函数末尾同步 stream | 复用当前顶层 g 语义，补 BF16 gate/beta、packed、布局、保存值、异步生命周期和平台分发 |
| [#676 KDA 反向](https://github.com/flashserve/flash-linear-attention-npu/issues/676) | 总接口有保存/重算及平台组合实现；当前按单一 H 校验 Q/K/V | 补 GVA 的 HK/HV 区分、组内 dq/dk 归约，再提供完整 bwd 的 direct 调度 |
| [#677 GDN 正向](https://github.com/flashserve/flash-linear-attention-npu/issues/677) | ACLNN 入口已可选择三段式或私有融合实现；其 Python 包装有独立开关和十元组契约 | 提取公共 route/tiling，直接启动所选实现；保持 gate/norm/sigmoid、None 和别名规则 |
| [#678 GDN 反向](https://github.com/flashserve/flash-linear-attention-npu/issues/678) | ACLNN 组合 Intra → FwdH → Dhu → Finalize；A2/A3 的公开 GVA 文档与当前 L2 guard 有差异 | 为四段链建立直接启动与工作区计划，逐子 kernel 验证 R=1…16，统一支持声明 |

`<<<>>>` 是 C++ 启动语法。Python 仍可调用该路径；“direct”与“Python”不是两种互斥语言接口。性能比较必须是同一个 Python 入口、同一功能配置下的 direct 与 ACLNN 基线。

顶层“大融合”也不承诺只有一个物理 kernel。当前主线已存在多阶段启动；本方案保留架构和场景对应的合法融合边界。将原融合 kernel 随意拆成大量小 launch，或者把多个小接口放在 Python 循环中，均不能当作整改完成。

### 1.2 验收指标及 200M 的明确处理

四个 issue 均要求 BF16 QKV、BF16/FP32 beta/g、K=V=128、C=64、R=1…16；典型输入为：

| case | 配置 | 必须固定的测试信息 |
| --- | --- | --- |
| F1 | B=1，HK=16，HV=32，T=11264，定长 | QKV layout、两项 gate dtype、保存策略、state/norm/sigmoid 开关、SoC |
| V1 | B=1，HK=16，HV=32，T=65536，变长，平均序列长度约 1K | 保存完整 cu 数组与种子；不能只写平均长度。可先用 64 条各 1024 的序列，再追加固定总 T 的非均匀长度组 |

性能基线与待测使用相同配置；不能用 direct 的推理模式对比基线的保存全部反向中间态模式。

issue 未定义“额外显存 200M”如何扣除输入输出，需在评审记录中冻结口径。本方案推荐较严格的临时显存口径，同时记录三项，避免混淆：

```text
M_total = 同一设备上本次调用的最高同时存活内存
M_temp  = M_total - 外部输入存储 - 按公开语义实际请求的输出存储
ΔM      = M_total(direct) - M_total(同功能 Python/ACLNN 基线)

建议门槛：M_temp <= 200,000,000 bytes，同时报告 ΔM。
```

按 200 MB 十进制先收严设计，不把 200 MiB 混用。保存张量只有在调用方确实请求、按既有语义返回并消费时才可算输出；不能把隐藏 scratch 改成返回值来扣除。allocator 缓存、库首次加载和 persistent plan 的占用分别列出；plan 的 device 常量仍计入本次临时/持久开销。

如果项目最终采用“相对 Python 的新增峰值 ΔM≤200M”，复用既有 workspace 的 direct 适配更容易满足，但这不证明临时绝对峰值已达标。两项测量保留，结论分别给出。

### 1.3 现有样例为什么不能直接复制

旧 KDA direct 以 `E=B*HV*T*K` 个元素规划全序列 scratch，至少存在一张 BF16 qgScaled 和两张 FP32 output scratch，其容量下界为 `2E+8E=10E` 字节。

| case | 一张 BF16 `[B,HV,T,128]` | 一张 FP32 同 shape | 旧样例上述 scratch 下界 |
| --- | ---: | ---: | ---: |
| F1 | 88 MiB | 176 MiB | 440 MiB |
| V1 | 512 MiB | 1024 MiB | 2560 MiB |

尚未计入其它临时量和系统 workspace。因此，若 200M 指临时显存绝对峰值，单纯把 ACLNN 换成 `<<<>>>` 明确不能闭环；必须复用已请求输出或做有界分窗。旧样例末尾的同步是为了保护原始 device buffer，删掉同步时必须同时更换内存所有权实现。

## 2. 公共调用层详设

### 2.1 组件与数据流

```mermaid
flowchart TD
    P[现有四个 Python API] --> N[公共参数与输出策略]
    N --> S{上下文选择后端}
    S -->|aclnn| A[既有 Stable ABI 适配]
    S -->|direct| D[Stable ABI direct 适配]
    A --> AP[ACLNN executor]
    D --> PL[校验 / capability / plan]
    PL --> L[纯 C 接口的 Ascend C launcher]
    AP --> K[共享算法与 tiling helper]
    L --> K
    L --> ENQ[在 current stream 以 <<<>>> 启动]
```

default wheel 继续遵守已有 Stable ABI 架构。新增 Ascend C 共享库只依赖 CANN 和仓内 kernel/helper；不把样例中的 ATen、`torch_npu` C++ 头、`OpCommand` 或 CPython 引入默认交付 ABI。若暂时保留原 `ascend_ops` 示例 wheel，它只用于诊断，不作为这四个 issue 的最终 Python 验收入口。

direct 的 Stable 适配层复用当前 TensorMeta、输出分配、device guard、current stream 和 allocator 能力。参数约束、shape/dtype/layout、输出组合和能力错误由共享 host 校验/plan 层返回，Python/Stable 不新增拦截。真正执行路径中不调用 `aclnn*GetWorkspaceSize`、`aclnn*`、`CommonOpExecutorRun` 或小算子的 ACLNN；Host tiling/helper 复用不受此限制。

当前 `ascendc/__init__.py` 已有 `_get_direct_op/_prepare_direct_runtime` 这类内部名称，实际用于加载 Stable/OPP 的 ACLNN 路径，不代表已支持 `<<<>>>`。新增后端用明确的新模块和内部名称，不能仅重用这些名字便把旧调用链标记为 direct。

### 2.2 参数整理的唯一事实来源

把现有每个 Python wrapper 中与执行后端无关的参数整理抽成公共准备逻辑，数值与支持范围校验在共享 host 层完成：

1. 解析默认值、layout/rank、scale、gate/norm/sigmoid 与可选参数配对。
2. 生成输出槽与输出 metadata，保留已有别名和 None 策略。
3. 规范化 Host 序列元数据，保留空序列原编号。
4. 根据显式后端选择转发；由该后端共享 host 校验/plan 层判断 capability 和支持范围。

两种后端消费同一份已规范化参数，并复用 host 约束定义。Python/Stable 只整理、分配和转发，不在其中复制算子参数校验；也不能绕过旧 wrapper 后直接用低层 gk 参数替换公开 g。

KDA/GDN 的具体 rank 与缓存布局不统一成一个猜测规则，而是共享底层 Tensor descriptor 工具、各自保留明确的算子 contract。

### 2.3 plan 构造与缓存

plan 保存不可变信息：op/ABI、目标 device/arch、输入输出 descriptor 的 shape/stride/dtype、optional presence、全部数学开关、cu/ci 的内容副本、路由、tiling key、各阶段 blockDim、kernel 符号、常量及 scratch 区间和生命周期。

缓存 key 至少包含这些信息，另外含编译产物的 build ID。tensor 地址不进 key；metadata 哈希命中后仍比较原数组内容，防止内容变化或哈希冲突误复用。不能只用 T、Nseq、Nc 或 tensor 指针作为 varlen 缓存 key。

plan cache 有容量上限和 LRU 淘汰。常量区随 plan 生命周期释放，scratch 由每次执行租借，不能无限增长。图捕获引用的 plan 不被淘汰；切换 device/stream 时复用规则分别检查。

`CreatePlan` 在首次查询 CANN 平台后生成计划，不启动 NPU 计算；`PreparePlan` 在设备常量区写入 cu/ci/chunk-offset/tiling。后者在同 stream 先于 Launch，或通过 event 建立跨 stream 依赖。

### 2.4 常量区与 scratch 的布局

所有 device 区域按 plan 返回的对齐值分配；初版按现有路径的 512 字节对齐规划。令 `A(x)=ceil(x/512)*512`。

| 常量区 | offset | 逻辑大小 | 生命周期 |
| --- | --- | --- | --- |
| cu_seqlens | 0 | `8*(Nseq+1)`，dense 可省略 | Prepare 到最后一个引用 plan 的执行结束 |
| chunk_offsets | `A(end_cu)` | `8*(Nseq+1)` | 同上，避免每个 chunk 从头扫描 cu |
| chunk_indices | `A(end_offsets)` | `16*Nc` | 同上；dense 可由算术推导 |
| tiling records | `A(end_ci)` | 各实际 kernel 的固定 ABI 记录 | 同上；record 带内部版本 |

scratch 使用按“首次写入—最后消费”做 interval packing 的规划器：只有最后一次读取结束的区间才可复用。系统 workspace 与用户区分开登记，包含 `GetLibApiWorkSpaceSize` 对应需求；需要 `SetSysWorkspaceForce/GetUserWorkspace` 的 wrapper 必须传正确基址，不能把 user 地址冒充完整 workspace。

同一 stream 串行 launch 之间可按消费顺序复用 scratch。单 kernel 内相互重叠的子阶段沿用原 ready/free 协议，不能仅凭逻辑 DAG 认为空间已释放。并发 stream 不复用同一 scratch。

### 2.5 提交、引用与异常

```text
输入校验 -> 分配公开输出 -> 查找/创建 plan -> 准备 device 常量
          -> 租借 scratch -> 注册 stream 生命周期 -> enqueue 全部 kernel
          -> 返回输出；由 stream/event 管理对象的延迟释放
```

不得用栈对象析构立即 `aclrtFree` 仍被异步 kernel 引用的地址，也不得用每次 `stream.synchronize()` 维持存活。Python 适配层持有输入、输出、scratch 与常量的 storage 引用，并通过所用 allocator 的 stream 记录/完成 event 回收；按仓内 runtime 的已有机制接入，不自建一个不受限的全局列表。

中途 enqueue 失败时，已成功入队的部分仍保留引用直到完成，再报告包含 op、stage、device、tiling key 和底层 CANN 错误码的异常。C 层采用状态返回，异常不得越过 C ABI。

捕获模式不执行 plan 创建、动态分配、Host 读取设备元数据或同步。对新 shape 缺少预热计划时明确报错，提示先准备；不能默默在图内分配或改走 ACLNN。

## 3. 四个算子的执行详设

### 3.1 公共数学边界与任务域

用逐 token 递推定义独立数学标杆；实际 kernel 继续使用原有 chunk/WY/三角求解算法，不以逐 token 慢实现替换融合计算。

对 `(seq,hv)`，取 `hk=hv//R`，内部状态 `S` 为 `[K,V]`：

```text
GDN: Sbar = exp(g_step) * Sprev
KDA: Sbar = exp(g_step[:, None]) * Sprev

r    = v - k^T @ Sbar          # [V]，表达为向量/矩阵乘
u    = beta * r               # [V]
Snew = Sbar + k[:,None] * u[None,:]
o    = scale * q^T @ Snew     # [V]
```

`g_step` 指实际有效的自然对数衰减；exp2 模式及输入累计缓存按接口与现有 helper 转换。kernel 使用 BF16 操作数、FP32 累加及既有 cast/补偿时机；FP64 标杆用于数学交叉验证，不能据此任意改变当前数值序列。

并行任务分两类：

- chunk 内计算任务：`(seq,local_chunk,hv)`，读取对应 hk；全局 chunk ID 由 chunk_offsets 推导。
- 状态递推任务：`(seq,hv)`，前向按 chunk 升序，反向按降序；不能把同一状态链的 chunk 当作独立任务。

F1 中每序列 176 个 chunk，总 chunk/value-head 任务 5632，状态链 32 条。V1 若用 64 条各 1024 的序列，则 Nc=1024、chunk/value-head 任务 32768、状态链 2048 条。实际 blockDim 从设备查询并由共享 tiling 选择，不写死为某种芯片的核数；各 worker 使用 grid-stride 处理任务和 tail。

### 3.2 #675 KDA 正向

复用主线默认融合路线或 V2 组合路线，选择条件抽成公共 route helper；direct 与 ACLNN 对同一输入必须得到相同的算法路线。

| 阶段 | 功能与输出 | 生产者 → 消费者 | 显存与同步 |
| --- | --- | --- | --- |
| KF0 gate / norm / beta（Vector） | 计算逐 token gate、chunk cumsum；可选 hats/rstd/beta_eff | 原输入 → Prepare、State、必要保存出口 | FP32 gate/rstd；BF16 hats；只导出按契约请求的槽 |
| KF1 score（Cube） | 生成块内 score，Q/K source head 使用 hk | q/k/gk → 三角求解 | 复用原 prepare 的 matmul、mask 和累加；不把非因果区参与指数计算 |
| KF2 solve 与修饰（Vector/Cube 原子阶段沿用） | 形成 Aqk/Akk、qg/qg_scaled、w/u seed | score → Post-WU / Output | 现有求解子阶段与片上布局完整复用，不把逻辑合并误标为单一 Cube/Vector stage |
| KF3 Post-WU（Cube/Vector 子阶段） | 生成 w/u/kg、v_new seed | prepare → State | w_seed 可否原位覆盖以旧数据最后消费为条件；u_seed 不照抄 w 的覆盖策略 |
| KF4 State（递推子流水） | `v_new=u-w@h_prev`；`h_next=exp2(gk_last)*h_prev+kg^T@v_new` | w/u/kg/gk/初态 → h/v_new/末态 | 每条状态链顺序执行；key-wise gate 沿用 log2 缓存语义 |
| KF5 Output（Cube） | `o=qg_scaled@h + Aqk@v_new` | Aqk/v_new/h → BSND/TND o | FP32 累加，最终 BF16；不新建全序列 FP32 o1/o2 再相加 |

物理 kernel 数量由原 route 决定：可以是单 kernel 内子阶段，也可以沿主线的阶段边界提交。首版 direct wrapper 调用提取的 device `Run...` helper，避免直接 include 同一个导出 `.cpp` 导致重定义或错误架构实例化。

关键修改：公开输入仍是 g，补齐 gate 处理；beta/g 由各自 dtype 独立实例化；保留初态、末态及额外保存值出口。旧 `gk` 低层样例改名或明确标为诊断入口，不能替换公开函数。

### 3.3 #677 GDN 正向

```text
GD0 Prepare -> GD1 ChunkFwdH -> GD2 ChunkFwdO
或：相同语义的已存在私有融合路径
```

| 阶段 | 主要计算与接口边界 | 生命周期 |
| --- | --- | --- |
| GD0 Vector 子阶段 | 可选 q/k norm、beta sigmoid，生成 scalar gate chunk cumsum；g/beta 固定 BSN 读取 | hats/rstd/beta_eff 按公开策略存活；内部计算值到后继使用完成 |
| GD0 Cube/solve 子阶段 | `L=tril(beta*(K@K^T)*decay,-1)`，求解 `(I+L)` 对应 WY 表示；具体 FP32 求解序列复用既有实现 | A 可写入请求的公开输出，不能无条件另分配同 shape 内部副本 |
| GD1 State | 标量 gate 的块间扫描，生成 h/v_new，可选末态 | h/v_new 给 Output；未请求公开 h 时可按窗口消费后复用 |
| GD2 Output | `o=scale*(Q_g@h + causal_scores@v_new)`，复用既有 FwdO 的 scale 分布 | 直接写 sequence-major BF16 o；禁止重复乘 scale |

A2/A3 默认自然指数；A5 同时按既有支持处理 exp/exp2。前端当前拒绝 gate-in-kernel，不因底层 ACLNN 已支持一部分组合而在 direct 中悄悄开放。

R 比例映射只影响 Q/K 读取，不把 g/beta 的头数误写成 HK；norm/rstd 按 HK 计算一次，不能为 HV 重复生成不同舍入的 hats。

### 3.4 #676 KDA 反向

```text
保存模式：Prepare -> Dhu -> Finalize -> 必要的参数归约
重算模式：Recompute -> FwdH -> Prepare -> Dhu -> Finalize -> 参数归约
```

| 阶段 | 输入输出与职责 | 约束 |
| --- | --- | --- |
| KB0 Recompute（条件执行） | 从 q/k/v、raw_g、beta、Akk 等恢复 gk/w/qg/kg/v_new，再 FwdH 恢复 h | 与保存模式的 dtype、布局、gate 公式一致；不能读 None 缓存 |
| KB1 Prepare | 由 Aqk/v_new/h/d_o 得到 dAqk、dq_raw、dv0 | do 固定 token-major；不能凭 T==H 猜布局，plan 显式记录 |
| KB2 Dhu | qg/kg/w/gk/do/dv0 反向扫描状态，生成 dh/dv_scan | owner 为 seq/hv，反向 chunk 递推；初态/dht 功能继续按原接口拒绝 |
| KB3 Finalize | 生成每个 hv 对 q/k 的贡献、dv、db、dg；可选 L2Norm 与 gate 参数梯度 | 新增 HK/HV 分离，按下一节的固定组序合并 dq/dk |
| KB4 Gate 参数归约 | 固定顺序合并 dA/dbias partial；输出 FP32 | 不用浮点 atomic 改变确定性；dt_bias=None 时 dbias=None |

必须同时修改总接口 shape guard、重算、Prepare、Dhu、Finalize 与输出分配。只删除 `q.shape==v.shape` 校验而不改 kernel 会造成越界或丢失组内梯度。

KDA 的 dg 是 key-wise `[...HV,128]`，A_log 按 HV；不能在 Q/K 梯度归约时连 gate 梯度一起按 HK 合并。A2/A3 与 A5 的 norm/sigmoid 能力分别保留，不在 direct 中伪造 A5 已支持 sigmoid 反向。

### 3.5 #678 GDN 反向

```text
GB0 Intra -> GB1 FwdH -> GB2 Dhu -> GB3 Finalize
```

| 阶段 | 必需数据流 | 生命周期 / 风险 |
| --- | --- | --- |
| GB0 Intra | q/k/v、累计 g、beta、A、do → w/u/dv_local | q/k 通过 hk 寻址；A、g、beta 通过 hv 寻址 |
| GB1 FwdH | k/w/u/g/初态 → h/v_new | 状态与 chunk 之间的依赖需保留；不能因接口没传 h 就漏算 |
| GB2 Dhu | q/k/w/do/dv_local/g、可选 dht → dh/dv2/可选 dh0 | 空序列单独处理；state 末两维按真实布局解释 |
| GB3 Finalize | q/k/v/v_new/do/dv2/g/beta/h/dh/A → dq/dk/dv/dbeta/dg | 正确完成 scalar gate reverse-cumsum；norm/sigmoid 反向使用前向保存值 |

direct wrapper 复用这四段 device helper、tiling 与数值策略，不能从最终的小 Finalize 函数倒推为“反向大融合只调用 Finalize”。A2/A3 的 R=5…16 必须追踪全部子 kernel 的索引与归约；L2 guard 接受 16 不等于这些子 kernel 都已有通过证据。

### 3.6 GVA 的梯度归约与确定性

共享 Q/K 的数学梯度必须为：

```text
dq[hk] = sum(r=0..R-1, dq_from_value_head[hk*R+r])
dk[hk] = sum(r=0..R-1, dk_from_value_head[hk*R+r])
```

Q/K norm 的反向在组内贡献合并后执行一次：

```text
dx = rstd * (dhat - hat * sum(hat * dhat, dim=K))
```

本方案优先选择“同组 owner 写出”：Finalize work owner 改为 `(seq,chunk,hk)`，按固定 r 顺序消费 R 个 value head，保留 dq/dk 的 FP32 累加，最后只写一份 HK 头 BF16 梯度。dv/dbeta/dg 仍按各 hv 独占写回。

不分配两张全序列 `[B,HV,T,K]` FP32 q/k partial。R=1 直接使用原路径；R>1 的 group worker 复用每个 value head 的子流水，活跃 value-head 工作集限制为一个，组内只额外保留 Q/K 累加器。该分核改变须在 arch22/arch35 分别 profiling，不能假定固定 R=16 最优。

新增“归约/最终写回”Vector 子阶段的资源上界按每个 AIV 8 行、K=128 规划，两个 AIV 横切一个 16 行 tile：

| 每 AIV 的 UB 字节区间 | 数据 | 首次写入、最后消费与复用 |
| --- | --- | --- |
| `[0,4096)` | 当前 dq 或 dk partial，`[8,128]` FP32 | 每个 r 搬入/接收；加到对应 accumulator 后才复用 |
| `[4096,8192)` | dq 累加，`[8,128]` FP32 | r=0 前清零，最后一个 r 后归一化/写回 |
| `[8192,12288)` | dk 累加，`[8,128]` FP32 | 同上 |
| `[12288,14336)` | q_hat，`[8,128]` BF16 | 仅 norm 反向读入，最后 dq 回代后释放 |
| `[14336,16384)` | k_hat，`[8,128]` BF16 | 仅 norm 反向读入，最后 dk 回代后释放 |
| `[16384,16896)` | rstd、行归约结果，FP32，含对齐保留 | 当前 tile 回代后释放 |
| `[16896,18944)` | BF16 输出转换缓冲 `[8,128]` | 先 dq 后 dk，等待 MTE3 完成后复用 |
| `[18944,24576)` | 对齐与实现 scratch 预算 | 只能在原 kernel 未占用的独立子阶段使用 |

本子阶段没有 GEMM，L1/L0 需求为 0。上述 24 KiB 不直接叠加到已满的 Finalize UB；必须在原子流水的源缓冲完成消费后复用同一地址，或拆为明确的后继子阶段并记录 ready/free。融合计算若一次需要全 64 行，则按四个 16 行 tile 处理并保持同一个组内顺序。

dA/dbias 跨 chunk 的合并使用固定 task ID 顺序或固定二叉树。每个 partial 地址由 `(seq,chunk,hv)` 唯一确定，禁止依赖 block 抢占顺序；可重复运行必须检查 bitwise 确定性，精度则继续采用原阈值。

独立数学反向标杆可使用以下 token 级链式表达交叉检查，实现仍采用原 chunk 算法：

```text
D       = dS_future + scale * q[:,None] * do[None,:]
dq      = scale * (Snew @ do)
du      = k^T @ D
dr      = beta * du
dv      = dr
dbeta   = sum(du * r)
dk      = D @ u - Sbar @ dr
dSbar   = D - k[:,None] * dr[None,:]
dlogdecay = sum_V(dSbar * Sbar)      # KDA：保留 K 维
dlogdecay = sum_KV(dSbar * Sbar)     # GDN：scalar
dSprev  = decay * dSbar
```

随后按模型实际 gate/sigmoid/norm 做链式回代。这个标杆验证 head 映射与梯度语义，不替换 BF16 DUT 的数值验收。

## 4. 显存有界方案与数据生命周期

### 4.1 先做零复制与输出复用

1. 请求了公开缓存时，直接在对应出口生产可被下游消费的 compute 数据；不用完整同 shape 临时量再 ViewCopy。
2. 未请求缓存时，按最后消费释放并复用区域，不能仍保留全部前向保存态。
3. BF16 gate/beta 在片上升 FP32，避免整张 FP32 gate/beta 临时副本；累计缓存确实需要 FP32 时按其实际生命周期规划。
4. Output 在片上合并两路 FP32 累积再写 BF16，删除旧 direct 中全序列 o1/o2。
5. 优先直接按公开 layout 搬入/写出；必要变换先核算峰值，不能无条件把 QKV 全量 `.contiguous().transpose()` 后再计较小的 direct workspace。

这一步可以保持原算法与主要 launch 边界，但必须由实际 workspace planner 证明每个 case 是否满足绝对 200M。不能因为 ΔM 小就跳过下一步。

### 4.2 前向按 chunk 窗口执行

若未请求的中间量仍超预算，plan 选择 `Wc` 个连续 chunk、`Wh` 个连续 value head、`Ws` 条逻辑序列的工作窗口，所有地址保留对原完整张量的基址与全局 stride，避免复制输入切片。窗口只裁剪计算域，不裁剪输入值域。

窗口内顺序为 Prepare → State → Output；h、v_new 等在 Output 最后消费后归还。进入下一个窗口时，状态 carry 保留在原递推精度，不能在窗口边界新增 BF16 截断。若用户要求全量保存出口，各窗口将相应结果写到公开张量的全局位置。

| scratch 区域 | 典型逻辑量 | 生产 / 最后消费 |
| --- | --- | --- |
| gate bank | KDA `Wtokens*Wh*128` FP32；GDN `Wtokens*Wh` FP32 | gate → 当前窗口最后一个 gate 消费者 |
| score/solve bank | `Wtokens*Wh*64`，按求解实际 FP32/BF16 缓冲数核算 | Prepare/solve → WY 或 Output |
| feature bank | w/u/kg/qg_scaled/v_new 等实际存活项 | Prepare/Post-WU → State/Output |
| state bank | 窗口 h 和跨窗口 carry | State → Output；carry 到下一窗口 State |
| per-core scratch | 原 matmul、求解与事件标志 | 由原 kernel 的 ready/free 控制 |

前向分窗改变了调度粒度：优先在持续执行的私有 group kernel 内循环窗口，复用原数学 helper；若必须用多次物理 launch，launch 数进入 plan 和性能验收，不能隐藏其开销。保持主线快路径作为待测候选，不能无条件用小窗口替换所有 case。

### 4.3 反向重算使用两级检查点，避免全量 h 暂存

保存模式可直接消费输入 h。GDN 反向及 KDA 重算模式若内部 h/dh 超预算，采用按 `(seq,hk-group)` 独占的检查点方案：

1. 首次正向扫描仅保存每 `S` 个 chunk 的边界状态，dtype 使用原状态 carry 精度；没有公开 h 时不保存全部 h。
2. 反向按 segment 降序；从该 segment 检查点按原算法重建本段所需的 h/v_new 等。
3. 在段内按 chunk 降序执行 Dhu/Finalize；保留上一段要用的反向状态 carry。
4. 当前段临时量被最后消费后原位复用；空序列直接写状态梯度。

检查点只改变保存/重算策略，不改变 gate、mask、cast 或累加顺序。必须确认原算法真正的 carry 是 FP32 还是 BF16，不能仅根据公开 h 的 BF16 dtype 选择检查点 dtype。

令 `Ns=ceil(L/64)`、`a=Wh*128*128`，则状态数据的容量上界为：

```text
W_checkpoint = ceil(Ns/S) * a * sizeof(carry)
W_segment_h  = S * a * sizeof(saved_h)
W_carry      = 2 * a * sizeof(carry)       # forward / reverse carry
```

再加当前段 feature、gate、solve、参数 partial 和 per-core scratch；plan 根据总和选 S、Wh 和同时活跃的 group 数 P，使用完整峰值而非只比较状态项。

以最不利的单条 L=65536、Ns=1024 为静态例子：取 S=64、每 group 的 Wh=2、carry FP32、saved_h BF16，则 checkpoint 为 2 MiB、segment h 为 4 MiB、两路 carry 为 0.25 MiB。与全量 HV=32 的 1 GiB BF16 h 相比，可以通过按 group 激活来控制暂存。这个例子只说明状态内存可压缩，尚未包含 feature/scratch，更不能作为性能达标证据。

代价是每段的前向重建和不同 group 的调度，额外计算不能忽略。对 V1 的多短序列，Ns 约 16，可直接一段处理；对 F1 的长序列应重点评估检查点重算代价。

### 4.4 总预算和窗口选择

```text
W_total_temp = W_constants + W_system + W_per_core
             + P * (W_checkpoint + W_segment + W_carry + W_group_accum)
             + W_parameter_partials + W_required_layout_adaptation
```

plan 的静态估计必须逐区域生成 `(offset,size,first_writer,last_reader)`，乘法与加法均检测溢出。先选择最大合法窗口和 group 并发，预算不够时依次减小 P、窗口/segment、Wh；Wh 不能破坏 GVA Q/K 的唯一写入 owner。

建议初始预算分配为：窗口与检查点共不超过 128 MiB，系统与 per-core scratch 不超过 32 MiB，carry 与 group accumulator 不超过 16 MiB，常量和余量不超过 4 MiB；合计 180 MiB=188,743,680 字节。各项是规划预算，可重新分配，实际编译/平台报告的 scratch 必须代入，不能强行认作这组固定数字。

若一个最小合法 group 仍超 200,000,000 字节，plan 返回包含区域明细的 unsupported，开发任务保持未闭环，继续调整 kernel 空间；不能在最终验收中排除该 case。若有界重算损失导致性能不过，同样记录为未完成，不能通过放宽性能指标结案。

### 4.5 数据搬运与写入所有权

| 数据 | 搬运与所有权 | 释放 / 复用条件 |
| --- | --- | --- |
| Q/K | 依 hk、layout、stride 读取；同 group 尽量在片上复用 | 当前 group 的 score、state、梯度消费结束 |
| V/do/g/beta | 依 hv 读取，BF16 在片上升精度 | 相应数学子阶段完成 |
| A/Aqk/Akk | 直接读写请求的保存出口；无公开出口时按窗口暂存 | 当前窗口 solve/WY/Output/Finalize 最后消费 |
| h/v_new/dh | 沿原状态链顺序生产，消费者只读已完成的区间 | Output 或 Finalize 末次消费后归还 |
| dq/dk | 单个 hk-group owner 合并后写出；按 K 列或行 tile 的 AIV 分工互不重叠 | 写回完成后释放 UB accumulator |
| dv/dbeta/dg | 每个 hv 独占输出 | 当前 tile MTE3 完成 |
| dA/dbias partial | 每个 task 独占 record，固定树归约 | 最终归约最后读取后 |

按窗口或检查点重算产生的重复读取单独记入 profiling 数据搬运表，不以“原 helper 每项读一次”掩盖整体调用重复读取。

## 5. 同步、任务 tail 与数值要求

### 5.1 同步资源边界

| 资源 | 范围 | 生产者 / 消费者 | 初始化与复用 |
| --- | --- | --- | --- |
| stream 顺序 | 不同物理 kernel | 上一阶段 / 下一阶段 | 同 stream 保持顺序；跨 stream 显式 event |
| 现有 AIC/AIV ready/free | kernel 内 | Cube/Vector 对应 buffer | 沿原 kernel，不重用同一 event ID 表示新协议 |
| workspace flags | 原融合 kernel 全局阶段 | 原有全核参与者 | 每次执行按需要清零；graph replay 同样初始化 |
| 新 group accumulator | 同一 hk owner 的两个 AIV | 各自负责不重叠行片 | 每个 tile 首个 r 前清零；最后写回后复用 |
| checkpoint/segment bank | 单个状态 group | 前向重建 / 反向消费 | 最后一项消费后释放；异步流水则额外建立对应 free |

不在本次重用设计中虚构新的跨核 ready 协议。需要窗口并行流水时，必须另列 flag 数量、起始值、生产者/消费者、slot 回绕和数量上限，再进入 kernel 开发。

```text
prepare constants on stream
for each execution:
    initialize only required flags/accumulators
    for each planned task/group (grid-stride):
        if group is an empty sequence:
            perform specified state copy/zero
        else:
            compute bounded windows / segments in dependency order
            reuse bank only after final consumer / MTE3 completion
    perform deterministic parameter reduction if required
return without stream synchronization
```

如果保留 `SyncAll` 的融合路径，所有已启动的 MIX block 都必须到达相同次数的屏障。无有效任务的核只跳过计算，不能提前 return 让其它核永久等待。AIC/AIV 的 block/sub-block 映射沿用已验证的模板。

### 5.2 tail、空序列与 padding

- 读取只覆盖本序列剩余有效行；不跨下一个 packed 序列。
- 三角矩阵无效行/列使用求解算法要求的单位对角与零非对角；输出 mask 在地址形成前生效。
- 指数计算前屏蔽非因果项，避免先算出 Inf 再乘零产生 NaN。
- 空序列不生成 work，但 state 输出与 dh0 有定义；对应逻辑任务不制造没有生产者的等待。
- R、最后一个 head group 和每核 task tail 都要分别测，不以 T 对齐用例替代。

### 5.3 数值等价

不更改精度阈值、gate 值域、随机分布或比较区域。保留原 FP32 累加、safe-gate 稳定化、BF16 残差补偿、cast 和 exp/exp2 语义；禁止添加无契约依据的 clamp 或把异常输入过滤掉。

BF16 gate/beta 的四种组合必须真实进入 DUT。需要公共计算类型时在片上统一，不把输入预先全部转为 FP32 后声称已覆盖 BF16 路径。归一化先按 HK 计算，GVA 梯度固定序合并后仅回代一次。

## 6. 文件级修改与构建交付

以下是建议落点，新增路径名是设计建议；现有路径均已核对固定版本源码。

| 文件 / 目录 | 修改内容 |
| --- | --- |
| `torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py` | 提取公共准备逻辑，四个函数接后端分发，保留签名及输出策略 |
| 同目录新增 `_launch_backend.py` | ContextVar、launch_backend 上下文、能力检查和 direct 加载 |
| 同目录 `__init__.py` | 导出 launch_backend，现有函数别名仍指向同一准备逻辑 |
| `torch_custom/fla_npu/csrc/src/stable_chunk_{kda,gated_delta_rule}_*.cpp` | 复用现有 TensorMeta/分配工具，新建内部 direct schema 或分支；不改现有 dispatcher schema 的参数顺序 |
| 建议新增 `common/include/direct_launch/` | 本次 C 接口、descriptor、plan、capability 和 lifecycle 声明 |
| 建议新增 `common/src/direct_launch/` | 规范化、内容缓存、scratch interval planner、错误格式化 |
| 四个算子的 `op_host/` | 抽出可被 ACLNN 与 direct 共用的 contract/route/tiling helper；KDA bwd 补 HK/HV |
| 四个算子的 `op_kernel/` | 提取可实例化 device helper；仅 GVA、显存有界路径按需增改计算与状态调度 |
| 建议各算子新增 `direct_launch/arch22/`、`arch35/` | Bisheng 编译的 host launcher、明确实例化和 `<<<>>>` wrapper |
| `examples/fast_kernel_launch_example/` | 旧样例标明 gk 低层语义，修正异步 buffer 管理；新增四算子公开入口示例 |
| `tests/atk/` 对应四工程 | 两后端运行同一冻结 case 清单；输出按名称匹配、统计总数；不删旧用例 |
| 各算子 `docs/api.md` / `docs/design.md` | 归档已确认接口与详设；GDN 前向现有 README 内容按仓库规则整理引用 |
| `docs/architecture/`、构建脚本与包 API 检查 | 记录 direct 可选产物、版本与架构清单、wheel 加载与符号检查 |

Ascend C launcher 共享库按 arch22/arch35 编译，Host 对外只导出 C 符号；kernel 模板明确实例化 BF16 QKV、两种 gate/beta 类型及数学开关。架构不匹配在加载/plan 构造时拒绝，避免调用一个有符号但空实现的 template 分支。

Stable 适配库通过延迟符号解析调用 direct C ABI；不把所有算子强制改走新路径。ABI version、build ID、SoC 与包内算子 manifest 一致后才允许创建 plan。审查 default wheel 的动态依赖，确认没有因复用样例而重新绑定 libtorch_npu C++ ABI。

## 7. 验证与验收设计

### 7.1 正确性：必须走指定 Python 入口

```python
from fla_npu.ops import ascendc

# 对于可能修改 initial_state 的路径，给两次调用独立、内容相同的输入快照。
with ascendc.launch_backend("aclnn"):
    expected = ascendc.chunk_kda_fwd(*baseline_args, **baseline_kwargs)
with ascendc.launch_backend("direct"):
    actual = ascendc.chunk_kda_fwd(*direct_args, **direct_kwargs)

# 不改变已有阈值；逐槽检查 shape/dtype/None/alias，再调用既有比较器。
```

这只是使用方式，真实验收还要与独立 CPU 标杆比较，不能只比较两个共用同一错误 helper 的 NPU 路径。反向增加 FP64 小 shape 的方向导数/自动求导交叉检查，以发现共享头贡献漏加、norm 重复回代等问题。

| 测试维度 | 覆盖要求 |
| --- | --- |
| dtype | QKV BF16；g/beta 的 BF16-BF16、BF16-FP32、FP32-BF16、FP32-FP32 |
| GVA | R 的 1…16 全部覆盖；HK=16/HV=32 典型值必含，额外用 HK=1/3 检查非二次幂映射 |
| T / tail | 1、63、64、65、127、128、129；F1/V1 不可省略 |
| layout | BNSD/BSND；KDA rank-3 TND/NTD；GDN rank-4 的 TND/NTD 别名 |
| packed | 均匀、非均匀、空首/中/尾序列、短尾；同一 T/Nseq 但 cu 内容不同的 plan 重用负例 |
| 保存策略 | KDA save/recompute，GDN 前向各独立输出开关；逐槽验证 None、返回长度与别名 |
| norm/sigmoid/gate | 每平台合法组合与拒绝组合；配套保存值、原始值和有效值不能互换 |
| state | GDN BF16 state 训练闭环、FP32 前向；KDA 前向非零初态、反向拒绝不支持 state；空序列状态语义 |
| 异步 / 并发 | 非默认 stream、连续调用、不同 stream 并发、返回后丢弃输入引用、不同 device（有设备时） |
| capture | 预热后 capture/replay，scratch/常量存活，多次重放确定性；捕获内新 plan 需明确失败 |
| DFX / 内存 | 参数负例、descriptor 越界、错 ABI、错 op、scratch 不足、alias；各新增 tiling/key 做 mssanitizer |

用同一个 case ID 清单分别运行，报告至少含 total/executed/pass/fail/error/skip；`executed=total`、skip=0、fail/error=0 才满足完整验收。既有支持外的负例独立统计，不能把必需正例改成“期望拒绝”来通过。

源码中的部分 ATK README 仍有旧接口/dtype说明，必须先与当前 api.md、wrapper、CPU reference 对齐；尤其不能直接把“CPU 仅 shape 检查通过”当成 NPU 精度验收。

### 7.2 性能：kernel 与调用链分别测

每个 SoC、四个算子、F1/V1、保存策略分别记录。建议固定预热 20 次、正式 100 次、至少 3 轮交错 A/B，原始样本全部保存；出现波动先检查环境和采样，不擅自放宽“不劣化”阈值。

| 指标 | 测量 / 判定 |
| --- | --- |
| kernel 性能 | `msprof` 的 `op_summary` 中 `Task Duration(us)`；同次逻辑调用的实际 kernel duration 固定求和，包含 direct 新增的归约、重建、清零、copy kernel |
| 设备调用链 | ACL/NPU event 观察完整区间，包含 kernel 间间隙与必要 metadata copy，单独报告 |
| Python wall time | 预热后批量调用，批次末统一同步；记录 Host 参数整理、plan 命中、分配和提交成本 |
| 冷启动 | 首次加载、首次 plan、首次 compile 单独列出，不混入稳态，也不省略 |

对 kernel 和调用链分别给出 direct/base 比率及波动范围。减少 Host 开销不能用来掩盖 kernel 退化；同样，kernel 时间相同不能替代 `<<<>>>` 调用链收益评估。输入输出开关、layout 转换和所有 mandatory kernel 都纳入统计。

KDA 旧总接口不支持 R=2 的事实必须写进基线报告：旧版本不能执行的域，不产生伪造的旧版本耗时。先通过共享 GVA 实现使当前 Python/ACLNN 路径可运行，再做同版本两后端比较；同时保留旧版本已有支持域的历史性能回归。若存在已验证的公开组合 Python 链，可另列模型基线，但不得与旧大融合基线混为一行。

性能运行入口建议交付为 `tests/direct_launch/bench_four_ops.py`，支持 op/backend/case/soc/seed/repeats；示意 profiling 命令：

```bash
msprof --application="python tests/direct_launch/bench_four_ops.py --op chunk_kda_fwd --backend direct --case fixed_11264 --warmup 20 --repeats 100" --output=work/prof_kda_fwd_direct
```

该脚本为后续需实现的工具，不是当前仓库已有命令。实际 kernel 名、Task ID 与一次逻辑调用的映射由脚本输出，避免把整份 profiling 里重复采样误算成一个调用。

### 7.3 内存：静态计划与设备实测互相校验

每个 case 保存 plan 区域清单与峰值图，实测分 allocated/reserved/原始 runtime 分配。基线和 direct 使用相同输出策略、独立测试进程或一致的缓存状态；调用前预分配的输入按唯一 storage 去重，别名不能重复扣减。

分别报告 `M_temp`、`ΔM`、`M_total`、workspace/常量与保存输出量。事件完成前后核对仍存活的引用；循环运行至少足够确认 cache 达上限后内存不继续增长。检查跨 stream 并发的两个 scratch 是否真正隔离。

### 7.4 交付顺序和关闭条件

| 阶段 | 产出 | 完成条件 |
| --- | --- | --- |
| A 接口与基线 | 本接口草案、固定 commit 的 API/实现/测试差异、支持矩阵 | 数学与输出语义明确，特别冻结显存口径和初态 mutation 回归依据 |
| B 公共启动层 | C ABI、plan/metadata/allocator/capture、构建接入 | ABI/descriptor/异步基本验证通过，默认路径回归通过 |
| C GDN 正向与 KDA 正向 | 两个 fwd 的 direct 完整调用 | F1/V1、四种 gate dtype、GVA/layout/输出槽精度通过 |
| D GDN 反向与 KDA GVA | GDN 四段 bwd、KDA HK/HV 补齐、固定序归约 | 1…16 的 ratio 全覆盖，独立数学标杆与完整 Python 回归通过 |
| E KDA 反向与有界内存 | 保存/重算 direct、必要检查点/窗口路径 | 两个模型 case 的内存门槛与性能均实测通过 |
| F 逐 issue 闭环 | 四份相互独立的验收记录、示例、API/design 文档 | 每个 issue 都有编译、总用例数/通过数、性能、内存、确定性与 mss 证据 |

GVA、checkpoint 与分核是数学/实现变化，不能捆绑在“仅调用方式改造，无需回归”的描述下。建议分 PR 交付公共层、前向、GDN 反向、KDA GVA/反向和显存路径，最后各 issue 关联真实验收记录。

当前设计的主要待实测风险是：有界重算的额外计算、R 大时 group owner 的并行度、A2/A3 GDN 全部子 kernel 的 R=5…16 行为、现有 norm/gate 路径的 UB 连续空间，以及默认 wheel 的 direct 构建适配。没有这些设备数据时，不给出加速百分比、最终窗口参数或“200M 已通过”的结论。

## 8. 源码证据索引

### 开发期 GDN O 阶段精度定位（2026-12-08）

固定 seed=20260810，B=HK=HV=1、T=64、K=V=128、BF16 QKV/beta、FP32 g。
输入范围沿用现有 GDN 标杆：QKV 为 [-0.05, 0.05)，g/beta 为 [-1, 1)。
独立 direct 诊断的 W/U/v_new 与 FP64 分块计算接近，O relative L2 为 0.91419；
把 CPU O 的指数改为 `exp(min(g_i-g_j, 0))` 后，与设备的 relative L2 降至 0.00338。
这证明已有 O epilogue 把合法的正 gate 差值截断，改变了递推数学语义。

修复保持完整 gate 差值，只在指数计算前将因果掩码外的差值置零，指数后再清零。
这样保留有效位置的 `exp(g_i-g_j)`，同时避免未来位置无用的指数溢出。
按同一 seed、原输入及 FP64 标杆重跑，逐一保存 O/g_cumsum/A 和 W/U/h/v_new；
不得通过调整输入符号或阈值规避该问题。独立 stage 诊断不能替代公开 Python 全量 ATK。

- [现有 KDA direct 样例：scratch 规划和同步](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/examples/fast_kernel_launch_example/csrc/chunk_kda_fwd/chunk_kda_fwd_direct.cpp#L403)
- [KDA 正向主线设计与多阶段路由](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/kda/chunk_kda_fwd/docs/design.md)
- [KDA 反向总接口的当前等头数 shape 校验](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/kda/chunk_kda_bwd/op_host/op_api/aclnn_chunk_kda_bwd_v2.cpp#L254)
- [KDA 反向保存/重算与平台适配设计](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/kda/chunk_kda_bwd/docs/design.md)
- [GDN 反向四段实际 L0 调度](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd/op_host/op_api/aclnn_chunk_gated_delta_rule_bwd.cpp#L911)
- [Stable ABI 架构及默认 wheel 的依赖边界](https://github.com/flashserve/flash-linear-attention-npu/blob/da487f99bcdcc73a65ffb61773eb45d41d2a91c2/docs/architecture/torch-npu-decoupled-architecture.md)
