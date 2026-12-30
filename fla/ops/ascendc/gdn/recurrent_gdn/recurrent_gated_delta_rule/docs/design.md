# RecurrentGatedDeltaRule 统一实现

方案设计规则版本：V2

## 1. 目标

接口契约见 [api.md](api.md)。将既有融合实现迁入 arch22，移除历史 A2/A3 kernel，
使用原 ACLNN 接口名承载完整融合契约，仅保留一套 host ABI。接口收敛不改变融合实现的计算、
任务划分、地址规划和同步协议。
host 统一按融合契约校验 dtype 与属性，不再设置版本选择字段或隐藏属性。A2/A3 与 A5
分别编译 arch22 和 arch35，各架构均由同一完整参数表进入既有融合实现。
原 V2 的描述符校验就地保留在 `aclnn_recurrent_gated_delta_rule.cpp`，在 DFX 缓存检查前以单次遍历完成
视图越界与字节区间计算；零偏移连续 `FORMAT_ND` 输入/输出采用直接绑定快路径（兼容 PyTorch 一维
扁平 `storage_shape` 的二维辅助张量，且 `out` 零偏移连续 `FORMAT_ND` 时直写省去冗余 `ViewCopy`），
非连续、非 `FORMAT_ND` 或带 `storage_offset` 的 Q/K/V/State/out 视图与辅助输入的 `Contiguous` 路径均
完整保留原 V2 语义。
CPU 标杆独立实现递推及开关预处理，比较 out 和完整 State；保持原输入值域及 ATK 原生双标杆标准。
性能采用 msprof `Task Duration(us)`，本次没有额外性能提升目标。

## 2. A2/A3 Stage 0–N 完整详设

### TilingKey 模板与跨架构契约

A2/A3 与 A5 共享模板参数顺序：State、g、beta 的 dtype，随后为 Q/K L2 norm、
kernel gate、beta sigmoid、negative eigenvalue 四个布尔参数。host 仅通过
`GET_TPL_TILING_KEY` 选择实例；beta sigmoid 关闭时将 negative eigenvalue 规范化为 false。
因此 128 个注册模板中有 96 个可达 key，另外 32 个组合不由 host 选择。
A2/A3 将四个布尔参数传入 arch22 模板，在 Stage 0 使用 `if constexpr` 选择归一化、
门控和 beta 预处理。数学公式、dtype 舍入、UB 布局、任务划分和全部同步保持当前设计。
旧 fast-launch 的三个 dtype 参数调用使用全 false 的默认属性，保持原有非融合语义。
每个可达 key 的输入、SDK 生成的数值 key 和实际 host 选择由专用 ATK 用例建立映射。

令 B 为请求数，T 为总 token 数，HK/HV 为 QK/value head 数，K=V=128。
任务域为 `[0,B*HV)`：`batch=task/HV`，`hv=task%HV`，`hk=hv/(HV/HK)`。
所有计算均为 Vector，沿用既有 AIV-only 分核；不使用 Cube、L1、L0 或私有 GM workspace。
host 按可用 AIV 数限制 blockDim，任务按连续区间均匀分配。
例如 B=2、HK=2、HV=4 时共 8 个独立任务，每个任务独占一个请求和 value head。

### Stage 0：Vector，输入准备

每次窗口最多 8 token。Q/K/V 按各自 stride 搬入双 raw bank，转为 FP32。
Q/K 可选归一化并对 Q 乘 scale。beta 与 g 按窗口收集、转换，完成可选 sigmoid/
softplus 门控；使用非正指数实现稳定 sigmoid，softplus 修正小尾部舍入损失。
g=None 时直接依据输入地址跳过 gate 读取，不在 tiling 中另存存在性标志。
空序列不进入计算及窗口同步。

### Stage 1：Vector，逐 token 递推与写回

初始 State 由 accepted token 对应索引读入，按 State stride 搬入 FP32 bank。
每 token 顺序为 `S_decay=exp(g_eff)*S_prev`、`delta=(v-S_decay@k)*beta_eff`、
`S_next=S_decay+outer(delta,k)`、`out=S_next@(q*scale)`；这里的行点积由 Vector
乘法和固定归约实现。状态在两份 FP32 bank 间交替，归约临时值复用已消费的 source bank。
BF16 checkpoint 放到已消费 source bank 的上半区，FP32 checkpoint 直接使用目标 bank，
只有 checkpoint 舍入，递推状态不量化。每个有效 token 的 out/State 各写回一次。

UB 总量沿用原固定布局 162240 字节，另检查 2048 字节保护余量。
两份 State bank 位于 `[0,65536)` 和 `[65536,131072)`；BF16 快照分别复用每 bank 的
后 32768 字节。后续为两份 raw bank、三份 FP32 Q/K/V 窗口、delta/out/reduction、
broadcast、beta/gate/临时向量、两份 BF16 输出和 metadata。
具体半开区间由 arch22 头文件连续的 `k*Offset` 常量唯一确定，搬迁保持所有常量不变。

### 搬运与同步

每 task 的初始 State 从 GM 读一次，每窗口 Q/K/V 各读一次；beta/gate/indices
按窗口收集。MTE2→V ready 按 raw bank 与 Q/K/V 分配；V→MTE2 free 保护 raw bank
覆写。V→MTE3 ready 与 MTE3→V free 分别按 State bank 和输出 bank 配对。
task 复用前使用 V→MTE2 与 MTE3→MTE2 闭环，metadata 使用 S→V 同步。
所有 EventID 由 AllocEventID 分配，在 task 尾等待 pending，再在 kernel 尾 ReleaseEventID。
V 内读写复用使用 PIPE_V barrier；跨 pipe 依赖由硬事件表达。
窗口尾只消费有效 count，后续窗口复用遵循同一 ready/free 协议。

### 验证范围

本次 A2/A3 使用 513 条合法用例，覆盖四个布尔属性、三类可变 dtype、变长/零长度序列、
accepted token、State padding/offset/转置、QKV view，以及窗口和长序列边界。
另用 96 条专用用例逐个覆盖 host 可达 TilingKey；每条沿用原矩阵的输入规格与 seed，
key 数值由 CANN SDK 生成，并通过实际 host 日志核对，不能仅凭属性组合推断覆盖。
精度使用 `cv_fused_double_benchmark` 比较 NPU DUT、FP32 bench 和 FP64 golden，
阈值和输入值域保持不变；执行数、精度结果及失败复检记录见当前 ATK README。

## 3. A5 arch35 流水

A5 任务域同样为 `[0,B*HV)`，每个 work 只处理一个 batch 的一个 value head。
每 tile 为 4 token，Q/K/V、beta 和可选 g 使用双输入 buffer；递推 State 使用三个
FP32 bank 轮换。MTE2 预取下一 tile 或下一 task 的初始 State，Vector 顺序推进 token，
MTE3 写回已完成 token 的 out 和 checkpoint。State 为 BF16 时额外使用一份 State IO
buffer，BF16 舍入不反馈到后续 token。

A5 使用静态 UB Tensor，显式 mutex 管理 MTE2/Vector/MTE3 所有权，不依赖
`--cce-auto-sync=on`。VF 按 tiling dtype 与融合属性模板化，单次调用完成 gate/beta
处理、两行 State 并行更新、output dot-product 和 State 写回。rank-1/rank-2 State
索引、accepted token、Q/K/V stride 和 State stride 均直接由统一 tiling 数据驱动。

A5 回归使用 223 条 ATK 矩阵，并使用 issue 679 的 36 个模型 shape 检查性能；最终
验收数据必须来自合并后的统一算子，不能沿用 standalone V2 的历史记录。

## 4. A6 arch92 流水

A6（`ascend960dt`，`__NPU_ARCH__ == 9201`）采用面向 384 KiB 向量 UB 与三发射向量流水定制的
自适应双路径架构：默认任务域 `[0,B*HV)`，长序列 Prefill（平均长度 `>= 16`）或不满核小 Batch
场景（`B*HV < aivNum`）在波次调整成本下降 `>= 10%` 时沿独立的 `V` 行维度自适应切分为
`vStep ∈ {128, 64, 32}`（任务域 `[0, B*HV*(128/vStep))`）；短序列（`T <= 4*B`，含单步 Decode
与 MTP 投机校验）使用紧凑的 4-token tile，长序列（`T > 4*B`）使用 32-token tile，Q/K/V 双输入
buffer，递推 State 使用三个 FP32 bank 轮换。
与 A5 的差异在于：

- 不使用 `TPipe`，UB 由 `InitBuffers` 以静态偏移一次性划分（`TPosition::VECCALC` 上的
  `LocalTensor`），host 侧 `CalUbSize` 通过 `SelectA6TokenTile(totalTokens, batchSize)`
  计算 `tilingData_.tokenTile` 并下发给 kernel 侧 `RGDRV2` 直接读取（避免 device 侧
  调用未标注 `__aicore__` 的 host 辅助函数），按同一 `tokenTile` 核算预算（4-token tile 下
  BF16 State 路径 `268,288 B` / FP32 State 路径 `202,752 B`；32-token tile 下 BF16 State
  路径 `331,776 B` / FP32 State 路径 `266,240 B`）；不满核短序列切分 `vStep` 时额外约束
  `waves == 1` 以避免把单波次 Decode 切进两波次。
- 除 State bank 与双输入 buffer 外，State 为 BF16 时使用两块轮换的 BF16
  checkpoint staging buffer（`stateIo_[2]`），并在计算 VF 产生 FP32 next State 的同时
  按 `CAST_RINT` 写出对应 BF16 checkpoint，避免独立 `STORE_STATE` 全矩阵转换 pass。
  `stateIoPhase` 跨 task 持续轮换，使 `T=1` 或奇数发射次数的序列也能在相邻 task 间重叠
  Vector 与 MTE3；在序列末 token（含所有 `T=1` decode token）的 BF16 路径通过编译期模板
  分支跳过无后续消费者的 FP32 State bank 写回。MTE3 写回 staging slot `i` 时，Vector
  可在另一个 slot 计算并生成下一 checkpoint；复用 slot 前由该 slot 独立的 V/MTE3 mutex
  等待消费者完成。FP32 State 继续直接从 FP32 State bank 写回，不分配 staging；输出侧沿用
  VF 循环内 `StoreUnAlign` 直接写出，并移除无用的跨步搬运暂存与初始化循环。
- TilingKey 只编入三个 dtype 维度，四个融合开关与 `hasG` 由 kernel 入口 `DispatchQk` /
  `DispatchBeta` / `ProcessImpl` 一次性分发为编译期常量；核心单步体 `RecurrentGatedDeltaRuleStepVf`
  按 **4 行展开（`row += 4`）** 组织单基本块无分支循环，将 4 路 `Value` 加载/转换与 4 路 `State`
  写回分别填入前后两组 4 路长延迟 `ReduceSum` 的发射阴影以匹配 A6 一长两短三发射流水，融合
  `NORMALIZE_QK` 的 `MulAddDst` 与标量 `scale` 折叠并将 `RAW_GATE` 负指数脱离关键路径，使活跃
  向量寄存器数严格 `<= 26`。在此之上仅保留单步包装 `RecurrentGatedDeltaRuleVf` 与单份原地多步循环
  `RecurrentGatedDeltaRuleMidRunVf`（循环外提升 `-exp(A_log)`，并在 token header 之后下沉
  `LocalMemBar<VEC_STORE, VEC_LOAD>()` 掩盖上一步 UB 写回），既保持与瘦身版本相同的指令体积
  （相对多份内联 `RunVf` 压缩 ~75%），又将 `T=512` Prefill 的 VF 发射次数从 512 降至 18（BF16）/
  16（FP32），`PipeBarrier<PIPE_V>` 从 496 降至 2（BF16）/ 0（FP32）。
- **单步 Decode 专用快路径（`ProcessSingleTokenHead`）与多步 Tile 路径（`ProcessMultiTokenHead`）分流**：
  当 `task.seq1 - task.seq0 == 1` 时直接进入极简无外层 Tile 循环、无 checkpoint 预扫描滑窗的单步快路径：
  BF16 State 读取 `stateBanks_[bank]` 并直写 `stateIo_` 双缓冲（跳过无消费的 FP32 bank 写回）；
  FP32 State 采用分离双 bank（`bank -> (bank + 1) % 3`，预取落于 `(bank + 2) % 3`）避免同 bank
  UB 读写竞争与 `PIPE_V ↔ PIPE_MTE3` 串行化，且按 task 独立语义移除跨 task `prevSlot` 误屏障；
  首 task 在扫描下一 task 元数据前同步下发初态与首输入 MTE2，且在将当前 task 的 VF 推入 `PIPE_V`
  队列后再发起下一 task 的 MTE2 预取，在保持跨 task MTE2/Vector/MTE3 重叠的同时消除首 task 启动气泡。
  多步序列（`tokenCount > 1`）在每个 tile 内预扫连续同槽区间 `[runStart, runEnd]`：FP32 State 每次 run
  轮换独立 `liveBank = (currentBank + 1) % 3`，仅在初态首步对 `srcBank` 加 `PIPE_V` 锁，其余步
  `srcBank` 只读并与 `PIPE_MTE3` `CopyStateOut` 并发重叠；`runEnd > runStart` 的内部区间由
  `RecurrentGatedDeltaRuleMidRunVf` 在 `liveBank` 原地递推；BF16 State 仅在首 token 展开时锁定双 bank，
  其余全部内部区间在单 bank 原地递推，并跨 task 缓存 `A_log`/`dt_bias` 标量以消除重复 GM 读取。
- 跨 MTE2/Vector/MTE3 的依赖由显式 mutex 管理，不依赖 `--cce-auto-sync=on`。
- BF16 checkpoint 的转换与计算融合；两份 staging slot 和独立 mutex 保护 producer /
  MTE3 consumer 生命周期；无 `accepted` 时首 token 直接复用初始 `task.stateSlot`，相邻 token
  映射至同一物理槽位时无损折叠跳过必然被下一步覆盖的中间 BF16 转换与 MTE3 写回，仅在切换物理
  槽位或序列末 token 时落盘（MTP 多槽位场景仍逐 token 完整写出）；FP32 非相邻重槽通过 per-task
  标量寄存器检测并插入 `PIPE_MTE3` 屏障保序；State 读写统一走 `vStep` 行 `DataCopyPad`（行间距由
  `stateStrides[2] - 128` 指定），单步 Q/K/V/`out` 统一走单行 `DataCopyPad`，规避单块 `DataCopy`
  在 A6 大 B 带宽饱和场景下的退化并天然兼容非 32B 对齐 `storage_offset` 与跨步视图。所有最终可见的
  逐 token checkpoint 及其 State slot 映射不变，递推继续使用 FP32 bank，不把 BF16 checkpoint 反馈到下一 token。
- 每个 BF16 staging slot 大小为 `128*128*2 = 32 KiB`，由跨 task 持久化的 `stateIoPhase`
  奇偶轮换。Vector 获取 slot mutex 后写满 checkpoint 并释放，MTE3 获取同一 slot mutex 后
  整块写回再释放；下次复用该 slot 时 Vector 会等待 MTE3 消费完成。BF16 MTE3 只读 staging，
  不锁 FP32 State bank。
- sequence boundary 由每个 block 的 `seqBatch_` / `seqStart_` / `seqEnd_` 缓存，且 task
  遍历以增量 `(curBatch, curHeadSlice)` 步进并用移位/预计算分组替代每 task 64 位除法。
  task 按递增 task index（包括 lookahead task）访问时，同一 batch 的后续 value head / `V` 分片复用
  已计算的边界；前进到后续 batch 时从上一 `seqEnd_` 增量累加长度，避免每个 task
  从 batch 0 重扫 `actual_seq_lengths` 前缀。该缓存只影响 metadata 地址计算，不改变
  State slot、token 顺序或输出 checkpoint。

A6 回归使用 `tests/atk/recurrent_gated_delta_rule/atk_recurrent_gated_delta_rule_a6.json`
中的 23 条 V2 专项用例（`RGDR-V001`~`RGDR-V023`），由
`gen_recurrent_gated_delta_rule.py --a6` 生成。该矩阵的 `soc` 属性为 `ascend960dt`，
已列入 `recurrent_gated_delta_rule.yaml` 的合法取值。

稳定入口 `fla_npu.ops.ascendc.recurrent_gated_delta_rule` 通过共用的 Stable adapter
调用原名 ACLNN 接口，参数覆盖 `A_log` / `dt_bias`、四个融合开关、无 gate 与全部
8 组 State/g/beta dtype 组合。A6 的 arch92 路径沿用相同的完整参数契约。
