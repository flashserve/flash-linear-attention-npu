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

A6（`ascend960dt`，`__NPU_ARCH__ == 9201`）采用面向 384 KiB 向量 UB 定制的自适应三路径架构：
默认任务域 `[0,B*HV)`，长序列 Prefill（平均长度 `>= 16`）或不满核小 Batch 场景（`B*HV < aivNum`）
在波次调整成本下降 `>= 10%` 时沿独立的 `V` 行维度自适应切分为 `vStep ∈ {128, 64, 32}`
（任务域 `[0, B*HV*(128/vStep))`）；短序列（`T <= 4*B`，含单步 Decode 与 MTP 投机校验）使用紧凑的
4-token tile，长序列（`T > 4*B`）使用 32-token tile，Q/K/V 双输入 buffer；FP32 State 使用
**4 个 FP32 bank** 轮换（消除 MTE3→MTE2 回写冲突），BF16 State 使用 3 个 FP32 bank + 2 个
BF16 `stateIo_` 暂存槽。
与 A5 的差异在于：

- 不使用 `TPipe`，UB 由 `InitBuffers` 以静态偏移一次性划分（`TPosition::VECCALC` 上的
  `LocalTensor`），host 侧 `CalUbSize` 通过 `SelectA6TokenTile(totalTokens, batchSize)`
  计算 `tilingData_.tokenTile` 并下发给 kernel 侧 `RGDRV2` 直接读取（避免 device 侧
  调用未标注 `__aicore__` 的 host 辅助函数），按同一 `tokenTile` 加上 `4 × 512 B = 2,048 B`
  VF scratch（`scratchKey_` / `scratchQuery_` / `scratchDecayKey_` / `scratchOut_`）核算预算：
  FP32（4 bank）与 BF16（3 bank + 2 `stateIo_`）同为 4-token tile 下 `272,896 B`、
  32-token tile 下 `333,824 B`（加 `4 KiB` guard 后 `<= 384 KiB`），并通过编译期
  `static_assert` 与 host 公式严格对齐；不满核短序列切分 `vStep` 时额外约束 `waves == 1`。
- **精简二进制与 I-Cache 优化（R4）**：TilingKey 只编入三个 dtype 维度；内核侧移除 18 路
  `DispatchQk` / `DispatchBeta` 模板展开，改为仅保留 `HAS_G`（2 路）模板参数 + 构造函数拼装的
  `uint32_t vfFlags_` 位掩码（`RGDR_VF_NORM` / `RGDR_VF_RAW_GATE` / `RGDR_VF_BETA_SIGMOID` /
  `RGDR_VF_ALLOW_NEGATIVE`），仅在每 token 入口 header 判断一次，热循环内零运行时分支，
  代码体积相对 18 路展开缩小约 9×（参照 `recurrent_kda/op_kernel/arch92/recurrent_kda.h`）。
- **单步 Decode 快路径（`ProcessSingleTokenHead`）**：恢复 `02705021` 实测最优的 **2 行展开（`row += 2`）**
  与编译期 `128` 维（避免 4 行展开引发寄存器压力回退），将下一 task 的 `CopyInitialState` /
  `CopyFirstInput` MTE2 预取前移至 `ComputeOne` 之前（匹配 `02705021`/`d407f191` 重叠流水）。
  FP32 State 在 4 个 bank 上保持源/目的/预取分离（`bank -> (bank + 1) % 4`，预取 `(bank + 2) % 4`）；
  BF16 State 直接在主计算 VF 内按 `CAST_RINT` 写出至双缓冲 `stateIo_[2]`（跨 task 持续轮换
  `stateIoPhase`），跳过无后续消费者的 FP32 bank 写回；当 `vStep == 128` 且输出为 BF16 时，
  128 个 FP32 归约结果先通过 `StoreUnAlign` 写入 512 B `scratchOut_`，再由 2 条向量
  `LoadAlign` + `StoreContiguous` 批量转换写出，消除 128 次单元素标量 `Cast`。
- **Prefill K-First 零 `ReduceSum` 引擎（`ProcessPrefillKFirstHead`）**：当
  `tokenCount >= 8 && vStep == 128` 时，在载入初态后通过 `TransDataTo5HD`（FP32 与 B16 分型）
  将 `[V=128, K=128]` State 转置为 `[K=128, V=128]` 放入 `liveBank`（BF16 路径经 `scratchBank`
  先转置再 `CastB16BankToFp32Vf` 转入 FP32 `liveBank`）。随后在 32-token tile 内调用
  `RecurrentGatedDeltaRuleKFirstRunVf`（沿 `k = 0..127` 按 `k += 2` 双累加器纯 `MulAddDst`
  列向 FMA 递推，**每 token `ReduceSum` 从 258 条降至 2 条**，输出直接由 2 条对齐向量
  `StoreContiguous` 写出），仅在需要发射 checkpoint 时转置回 `[V, K]` 写回 GM：
  - FP32 在 4 bank 上严格分离 `initialBank`（预取）、`liveBank`（递推）与两个交替的
    `exportBank`（转置与 MTE3 写回），同时保留 per-task `prevSlot0/prevSlot1` 同槽保序屏障；
  - BF16 经 `scratchBank` 执行 `CastFp32BankToB16Vf` → `Transpose128x128B16` 写入双缓冲
    `stateIo_[2]` 后再由 MTE3 写回，`nextTask` 初态预取直接重叠到已释放的 `initialBank`。
- **短多步与 V 切片路径（`ProcessMultiTokenHead`）**：`2 <= tokenCount < 8` 或 `vStep < 128`
  沿用 `row += 2` 的 V-first `RecurrentGatedDeltaRuleVf` + `RecurrentGatedDeltaRuleMidRunVf`
  （循环外提升 `-exp(A_log)` 并在 token header 之后下沉 `LocalMemBar<VEC_STORE, VEC_LOAD>()`），
  保留相邻同槽无损折叠与 per-task `prevSlot0/prevSlot1` 保序。
- **DMA 与同步契约**：跨 MTE2/Vector/MTE3 的依赖由显式 Mutex（`INPUT={3,4}`、`OUTPUT={5,6}`、
  `STATE={7,8,9,10}`、`STATE_IO={11,12}`）管理，不依赖 `--cce-auto-sync=on`。State 读写统一走
  `vStep` 行 `DataCopyPad`（行间距由 `stateStrides[2] - 128` 指定），单步 Q/K/V/`out` 统一走单行
  `DataCopyPad`，规避单块 `DataCopy` 在 A6 大 B 带宽饱和场景下的退化并天然兼容非 32B 对齐
  `storage_offset` 与跨步视图。所有最终可见的逐 token checkpoint 及其 State slot 映射不变，
  递推继续使用 FP32 bank，不把 BF16 checkpoint 反馈到下一 token。
- sequence boundary 由每个 block 的 `seqBatch_` / `seqStart_` / `seqEnd_` 缓存，且 task
  遍历以增量 `(curBatch, curHeadSlice)` 步进并用移位/预计算分组替代每 task 64 位除法；
  `A_log` / `dt_bias` 跨 task 按 `cachedHead_` 缓存。

A6 回归使用 `tests/atk/recurrent_gated_delta_rule/atk_recurrent_gated_delta_rule_a6.json`
中的 23 条 V2 专项用例（`RGDR-V001`~`RGDR-V023`），由
`gen_recurrent_gated_delta_rule.py --a6` 生成。该矩阵的 `soc` 属性为 `ascend960dt`，
已列入 `recurrent_gated_delta_rule.yaml` 的合法取值。

稳定入口 `fla_npu.ops.ascendc.recurrent_gated_delta_rule` 通过共用的 Stable adapter
调用原名 ACLNN 接口，参数覆盖 `A_log` / `dt_bias`、四个融合开关、无 gate 与全部
8 组 State/g/beta dtype 组合。A6 的 arch92 路径沿用相同的完整参数契约。
