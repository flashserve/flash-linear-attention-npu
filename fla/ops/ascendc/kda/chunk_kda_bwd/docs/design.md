# KDA 反向优化设计

## A6 V2 组合接入

方案设计规则版本：V2。公开契约见 [api.md](api.md)。A6 Recompute 的
[输入搬运](../../chunk_kda_bwd_recompute/docs/design.md#a6-输入搬运与任务映射)
复用 A5 的内部布局属性。五个 L0 的公式、tile、分核、UB/L1 规划和事件协议保持不变。

保存模式为 Prepare → Dhu → Finalize；重算模式前置 Recompute → FwdH。
FwdH 和 Dhu 各自在 L0 内完成顺序状态扫描，executor 保持生产者到消费者的执行依赖。
整体按 `CHUNK_DEPENDENT V1` 开发参考组织；本次不重新实现子 kernel。

| 数据 | A6 L2 适配及消费者 | 生命周期 |
| --- | --- | --- |
| do | 总是 Transpose+Contiguous 为 head-major，Prepare/Dhu 共用 | 转置写入后到 Dhu 最后读取 |
| beta | 沿用总接口已有 head-major betaHead，Recompute/Finalize 共用 | 转置写入后到 Finalize 最后读取 |
| q/k | 无 rstd 时按模型布局，有 rstd 时按 head-major 读取 q_hat/k_hat | 原始输入由 Recompute/Finalize 共用 |
| v | 按模型布局直接读取 | 同上 |
| raw_g | 按 token-major 直接读取，保留 BF16/FP32 dtype | 同上 |
| h/v_new/gk/w/qg/kg | 保存时直接复用；重算时复用现有分配和 FwdH 输出 | 生产后至各后续 L0 最后读取 |

A5/A6 的 Recompute 均传公开 layout 与 qkHeadMajor。有 rstd 时不重复归一化。
Finalize 仍传公开 layout 作为 outputLayout/modelLayout，直写公开梯度。
packed Recompute/Dhu 沿用 BatchView，四维 varlen Prepare 去掉 B=1 view。

令 E=B×H×T×128，packed 的 B=1。A6 重算移除的转置临时张量逻辑容量为
raw_g 的 sizeof(raw_g 元素)×E 字节，模型为 token-major 时再加 v 的 2E 字节，
若同时无 rstd 则再加 q/k 共 4E 字节。doHead 的 2E 字节和 betaHead 保留。
Recompute 用户 workspace 前后均为 0，另加 SDK 系统 workspace。整链申请量
须用相同输入实测 GetWorkspaceSize，executor 会按生命周期复用内存。

## A2/A3 输出直写

设计规则版本：V2。本轮调整 Finalize 输出寻址及总接口的输出适配，Stage、tiling、workspace
地址和同步不变，接口以 [api.md](api.md) 的 A2/A3 输出约定为准。

- Stable C++ 与 ctypes 直接按 q/k dtype 分配 dq/dk，Finalize 直写。
- dq/dk/dv/db/dg 统一按 output_layout 分配，Finalize 直接写回，删除总接口中的布局转置。
- db/dg 按原始 beta/raw_g dtype 分配，dA/dbias 固定 FP32，A2/A3 和 A5 V2 由 Finalize
  写回时转换；内部 FP32 工作张量不会改变对外输出 dtype。A5 legacy 保留
  FP32 kernel ABI，通过 L2 转换输出。
- Finalize 的 A2/A3 写回使用 outputTokenMajor 选择输出地址和行间 stride；A5 总接口
  另外区分 q/k/v 梯度与固定 token-major 的 Gate 梯度寻址。
- A5 V2 的公开 dg/db 固定 token-major，dq/dk/dv 随单一 layout；输入 Gate 的必要适配见
  “A5 V2 单 layout 适配”。
- C++ 绑定在 legacy/auto/optimized 全部模式下识别 A2/A3；A5 分支按 PR993 契约分配输出。

## 原 ACLNN 入口的形状描述

A2/A3 总接口在创建 executor 和调用 L0 前校验 `safe_gate=True`，覆盖保存缓存和
重计算路径。组合调用直接复用 Finalize 的 L0，不经过独立 Finalize ACLNN 入口，
因此总接口须自行保证这一属性约束，避免由 tiling 失败转换成内部空指针错误。

`aclnnChunkKdaBwdGetWorkspaceSize` 在调用 L0 前，将所有非空输入和输出的
`OriginalShape` 统一为 `ViewShape`，避免一维存储描述导致 tiling 误判逻辑 rank。
该操作原地更新 descriptor，不改变 StorageShape、stride、offset 或数据布局；
连续布局要求及 dense/varlen 的 rank 校验保持不变。V2 入口不受本次修改影响。

## 执行流程

V2 由三个阶段组成，保存中间量模式跳过前向重计算：

| 阶段 | 工作 |
|---|---|
| Prepare | 生成 dAqk、dq_raw 及后续阶段所需数据 |
| Dhu | 反向扫描状态，生成 dh 与 dv_scan |
| Finalize | 合并 dq/dk/dv/db，计算 Gate 与参数梯度；可融合 Q/K 归一化反向 |

重计算模式先恢复 gk/w/qg/kg/v_new/h 等中间量，再执行同一反向链路。
A2/A3 与 A5 V2 总接口直接将原始 dtype 的 raw_g 传给 Recompute；BF16 在其 Vector
读入后转为 FP32，移除总接口的独立 Cast 及 FP32 GM 临时张量。FP32 输入路径、
计算公式和 kernel 同步不变；回归覆盖 BF16/FP32、四种 layout、定长/变长及 L2Norm 开关。
保存模式直接读取前向的 chunk-major h；Prepare 与 Finalize 使用对应偏移，
Finalize 对 h、dh 分别寻址，Dhu 和内嵌 state_scan 均产生 NT-first dh。
重计算模式由 ChunkFwdH 直接写出 chunk-major h，不再增加 Transpose/Contiguous；
保存模式不增加转换。h 与 dh 均按 dense `[B,NT,H,K,V]` 或 packed `[totalNT,H,K,V]` 分配。
入口约束见 [接口说明](api.md)。

## 数值处理

- 按 32 行分带，使用首尾 Gate 值的中点平移指数，并在指数计算前屏蔽无效位置。
- 矩阵计算使用 BF16 高位与残差补偿，累加及归约使用 FP32。
- 严格下三角 dA 放大 2^16 后计算，再乘 2^-16 还原；对角项单独处理，不计入 Gate 梯度。
- 保留标准 DFX 初始化，避免 BF16 冷启动转换异常。

## 存储与流水

- Prepare 使用 128 KiB UB。
- Finalize 使用每 AIV 248 KiB UB、每 AIC 128 KiB L1；双头窗口内每个 AIV 处理一个头。
- Q/K/beta 常驻片上，矩阵数据直接组织为 NZ，按分带写回输出。
- **O1**：A5 Finalize 的 Stage2、Stage5 dAqk、Stage10、dW residual 和 residual 五组 VF
  在同一成对循环内交错两组独立操作 A/B，循环外保留独立单尾；逐行/逐块算术、掩码及
  写回顺序不变。
- **O2**：Stage7 将 `exp2(g-center)` 的 FP32 bandExp 保存在已释放的 qPos 高位区
  [80,96) KiB，Stage9 按同布局复用；下一 band 才复用 qPos，UB 峰值、算术顺序和
  跨核旗均不变。
- 本轮性能机制为上述 O1/O2，以及后文 O4 原生 token-major do 输入。A5 raw tiling、
  DFX、host/ATK 资产和文档调整均为非性能修改，不据此分配性能收益。普通 beta 的
  既有转置不属于 O4，也不计入其收益。
- A5 host 的 `ChunkKdaBwdFinalizeTilingData` 逻辑大小为 184 字节，raw tiling size 设为
  `sizeof(TilingData)+8`，即 192 字节，与设备 `opParaSize` 一致；Arch22 路径不变。
- dg 及参数梯度部分和写入 workspace，采用固定顺序归约，不使用原子累加。
- 融合反向入口在同一块私有 workspace 内依次铺设 dv0/dq_raw/dAqk/dh/dv_scan/dAkk 六个跨阶段缓冲、
  Kernel B 与 Kernel C 区域；各区域按 512 字节对齐，跨阶段偏移以 512 字节为单位写入 tiling，
  因此在 tiling payload 大小不变的前提下，单次发射可寻址的私有 workspace 上限由 4 GiB 提升到 2 TiB。
- q_rstd/k_rstd 成对提供时，在 Finalize 内完成归一化反向，不增加第四个 kernel。
- A5/V2 的 dq/dk/dv 按公开 layout 写回，dg/db 固定按 token-major 写回；Finalize 分别
  使用 outputTokenMajor 与 gateOutputTokenMajor 选择地址和 stride。独立 Finalize 的
  output_layout 仍控制全部五个梯度，内部 model_layout 默认空字符串表示独立调用。
  输出 shape 仅用于校验，`T == H` 时不猜测布局；这些布局与 ABI 修正不属于 O1/O2。

Python 层统一处理参数校验、空序列压缩和规范 chunk 元数据。

### 通用 state_scan 初始化同步

通用融合路径的 state UB 使用 ping/pong 缓冲。正常加载通过
`MTE3_MTE2 → MTE2 DataCopy → MTE2_V` 保护复用；零初始化不执行
MTE2 DataCopy，因此等待缓冲可复用后仍需显式 Set/Wait `MTE2_V`，
将此前 MTE3 读取完成的依赖传给 Vector，再执行 Duplicate。
复用既有的逐缓冲事件，不新增事件资源或更改内存布局。

### WY/Intra 的掩码与源缓冲生命周期

WY 的逐行 Duplicate 使用两个 uint64_t 的位掩码数组，FP32 的高位掩码
显式置零，避免 API 读取数组外的元素。WY/Intra 的 FP32 Store 先用 Adds
将源 Plane 复制到输出队列；Adds 后执行 PIPE_V 屏障，再允许调用方覆写源
Plane。输出队列的事件继续负责队列缓冲与 MTE3 之间的同步。

WY 的 EndFusedMmadPhase 消费最后一个 FIX_M 信号后，通过 M_FIX 的
Set/Wait 将消费完成传回 FIX，再允许 BeginFusedMmadPhase 重发 FIX_M。
这使阶段重置的发送端等待接收端消费完成，避免 FIX 流水连续发送同一事件。

Finalize 的输入输出及源码入口见
[算子说明](../../chunk_kda_bwd_finalize/README.md)。


## 原始 beta 与 beta_eff 分离（A2/A3）

接口以 [api.md](api.md) 为准。本次数学公式、FP32 累加、分核、tile、workspace 和同步不变。
总接口从 beta descriptor 分配 db，从 beta_eff（融合）或转换后的 beta（不融合）选择计算输入。
Prepare/Dhu 不新增 beta 输入；Recompute/Finalize 共享所选有效 beta。
Finalize 注册额外两种组合：raw_g 为 BF16/FP32、有效 beta FP32、db BF16；原四种组合保留。
仅融合且 model_layout 路径可解耦有效 beta 和 db dtype，独立小接口的校验保持原约定。
A2/A3 vector 写回改用输出 DTYPE_D_BETA，使用已有每行 32 字节对齐的 UB 暂存和 DataCopyPad；输入仍用 BetaT。
梯度先在 FP32 中完成 sigmoid 导数，再在写回时一次 CAST_RINT 至 BF16，不新增 GM 临时张量或独立 Cast。
CPU 公式不变；新增 BF16 db 的预期为旧 FP32 梯度按模型 beta dtype 舍入。验证需覆盖原始 beta 两种 dtype、融合开关/scale=2、保存/重计算、四种 layout、两套 Python 后端、独立 Finalize 回归与非法缓存。


## A5 V2 的 FP32 反向扫描

A5 的组合入口保留 Prepare 的 dAqk 和 dqRaw，改由内部 KdaBwdScan
直接从 Aqk 和原始 token-major dO 在片上计算 dvLocal。Prepare 公开接口的
低精度 dvLocal 输出不参与递推。A6 和独立 Dhu 的接口及调度不变。

每个 AIV 独占一个序列、一个头和 64 列 V，沿 chunk 逆序执行以下 FP32 计算。
空序列不占用 chunk。状态在每个序列开始时清零。

```
dh[i] = state
dvScan = Aqk.T @ dO + kg @ state
state = exp2(gk_last) * state + scale * qg.T @ dO - w.T @ dvScan
```

组合入口内部约定 dh 和 dvScan 的最后一维为 256，物理布局为两张连续的
128 列矩阵集合。前一半保存 BF16(x)，后一半保存 BF16(x - FP32(BF16(x)))。
Finalize 的 Stage0 通过两次矩阵乘累加或两次点积归约同时消费两部分。
两路残差各使用 48 KiB，复用 Stage3 写入 Tza 之前的 L1 空间。
独立 Finalize 的 128 列输入仍按单平面读取。

这条路径额外占用一份 dh 和 dvScan，并增加计算量。固定前向缓存可单独验证
扫描误差。与原始输入的 FP64 递推对比时，还会包含前向缓存本身的舍入误差。

### A5 参数梯度的条件重算

对每个 head 扫描所有序列。门控后状态 A 的更新矩阵为
`I - beta * k @ k.T`，在 k 方向的特征值为 `1 - beta * sum(k * k)`。
若所有 token 的特征值绝对值不大于 1，保留 Finalize 输出。
若任一 token 的特征值绝对值大于 1，BF16 的 Aqk、Akk、w、qg、kg、v_new、h
可能引入跨块放大的舍入误差。针对该 head 重新求导，避免直接使用这些缓存。
判定只使用 k 和 beta，不依赖输入形状、样例编号或精度阈值。

令 `s = sigmoid(exp(A_log) * (raw_g + dt_bias))`、`z = exp(lower_bound * s)`。
对每条序列从零状态前推，并从零伴随状态反推。逐 token 公式如下。

```text
A = z[:, None] * S_prev
r = v - k.T @ A
S = A + k @ (beta * r).T
D = dS + scale * q @ dO.T
p = k.T @ D
db = r.T @ p
dA_state = D - k @ (beta * p).T
dS_prev = z[:, None] * dA_state
dg = rowsum(A * dA_state) * lower_bound * s * (1 - s) * exp(A_log)
```

对 token 累加 dg 得 dbias，对 dg 与 raw_g + dt_bias 的内积累加得 dA_log。
每个 AIV 独占一个 head 的全部序列，同一 head 的梯度跨序列累加，状态在序列边界清零。
db、dg、dA、dbias 以 FP32 原位传给内部核，BF16 输入输出沿用接口类型转换。
不重新计算 dq、dk、dv，原有布局、对外缓存和接口不变。

每个 AIV 申请 160 KiB UB，前 128 KiB 分别存放 64 KiB 状态和 64 KiB 伴随状态，
判定阶段这两块空间暂存 K 和 beta。其余空间存放行向量、门控导数和 BF16 搬运缓冲。
两级检查点在 GM 每 256 个 token 留存一个状态，并复用两组 16 个状态的窗口。
每核工作空间为 `(floor((T-1)/256) + 32) * 64 KiB`，不含系统空间。
按块反向恢复时只重算检查点之间的前缀，不做逆衰减。MTE2 与 V 通过双向事件保护搬入，
V 到 MTE3 的事件发布结果，MTE3 完成后再复用相应 UB 或读回检查点。


## A5 V2 单 layout 适配

本节扩展总接口；历史 legacy 的流水和 workspace 说明不代表 V2 实现。
公开契约以 [api.md](api.md) 为准。前向及 A5 重计算 H 限制保持原样。

| 阶段 | 当前设计 |
|---|---|
| Python/Stable/ctypes | 共用单一 layout 的校验和输出分配；A5 auto/optimized 路由 V2，legacy 拒绝新契约 |
| ACLNN V2 | 按 v 与 layout 解析维度；缓存固定 head-major；do 以原始 token-major 直接传给 Prepare/Dhu，普通 beta 转置一次供 Recompute/Finalize；A5 保留 sigmoid 参数并拒绝非默认值 |
| Prepare | 接收原始 token-major do；四维变长通过 B=1 的 reshape view 进入现有 NTD kernel |
| Dhu | 与 Prepare 共用原始 token-major do；内部可选标志控制实际行距，独立调用默认 head-major |
| Recompute | reserved 位分别控制 raw_g、q/k、v 的 stride 读取；两条 Vector 分支一致，缓存写出不变；BF16 raw_g 片上升精度，接收已转换的 head-major 普通 beta |
| Finalize | q/k、v、raw_g 分别按标志读取，有 rstd 时 q/k 固定 head-major；Cube 两处 v 读取同步调整；内部 beta 为 head-major，dq/dk/dv 随 layout，公开 dg/db 固定 token-major |

公开 do/raw_g/beta 始终为 token-major，dg/db 同样固定 token-major；dg 跟随 raw_g
dtype（BF16/FP32），db 跟随 beta dtype，A_log/dt_bias 及其梯度固定 FP32。
总接口不增加 input_layout/output_layout 参数；独立 Finalize 的 output_layout 语义不变。

不改变数学公式、累加 dtype、tile、分核、UB/L1 布局、workspace 或事件协议。
GM→UB 每行连续 128 元素，非连续行使用 DataCopyPad；GM→L1 保持原 CATLASS
搬运与尾块清零，只调整实际 GM leading dimension。beta 的 BF16/FP32 转换仍在片上完成。

验证分三层：保留独立小接口的 output_layout 组合为布局等价基线，使用独立 CPU
递推标杆检查数学结果，再检查真实前向缓存接入。覆盖定长/三维及四维变长、四种 layout、
`T == H`、尾块、空段压缩、L2Norm、raw_g/beta 四种 dtype、保存/重算、双 Python 后端及
直接 ACLNN 拒绝检查。当前 ATK 入口保持 BSND/TND，CPU golden 保持 head-major，
输出在比较前转回该排列；资产设计不替代实际设备结果。

BF16 raw_g 的 Stage 11 转换使用 BF16 全掩码，覆盖全部 128 个元素；此前误用 FP32 掩码会遗漏部分 BF16 lane，影响 dg/dA/dbias。本次同步修正，不改变 FP32 路径。

## A5 V2 原生 token-major do 输入（原 Dhu 方案）

模型输入 do 始终为 BSND/TND，与 qkv 的 layout 无关。旧路径先在总接口执行
`SwapHeadToken + Contiguous`，生成 head-major dOHead，再由 Prepare 和 Dhu 顺序共用。
O4′ 在非方形 shape 上直接下传原始 do，不再生成 dOHead：

```text
旧：do GM -> Transpose/Contiguous -> dOHead GM -> Prepare/Dhu L1/L0
新：do GM -- 原生 stride 读取 ----------> Prepare/Dhu L1/L0
```

Prepare 用 vNew、Dhu 用 dv 推导规范 B/H/T/V。仅在 A5、输入满足交换后的 shape
且 H!=T 时，host 才能无歧义识别 token-major：Dhu 选择私有 `DO_TOKEN_MAJOR`
TilingKey，Prepare 仅选择 `(BNSD,fixed)` 或 `(NTD,varlen)` 的 direct 实例。
外层 kernel 将该编译期值传给 Cube 的内部 Init，按 `((b*T+t)*H+h)*V` 和 H*V
行距读取，head 间距为 V；packed 的 b 为 0。四维变长 Prepare 去 B=1 view、Dhu
补 B=1 view，均不搬运数据。

T==H 时两种布局具有相同 shape 和连续 stride，不能通过 shape 消歧。总 V2 仅在该
情况下保留 `SwapHeadToken + Contiguous`，让独立小接口继续收到确定的 head-major 输入；
非 direct 和非法 shape 仍按原校验处理，不能根据 shape 猜测布局。

该方案不增加 op_def 属性、L0 尾参或 raw tiling 字段，公开 Python、总 ACLNN 和独立
小接口契约均不改变。tiling 数据布局保持原样，A2/A3 与 legacy 保持原寻址；direct
仅改变私有 TilingKey 和 GM 地址生成。L1/L0 tile、UB/workspace、cache hint、分核和
事件协议保持不变，HV*V/NV*128 的 uint32 行距检查继续生效。

普通 beta 仍由总接口转置一次为 head-major，供 Recompute/Finalize 共用；本项不改变
该数据流，也不计入 beta 的性能或显存变化。do 的独立性能与显存结果以 ATK README
和最终 wheel 的实测记录为准。
