# Finalize 输出布局、dtype 与片上转换

设计规则版本：V3。接口见 [api.md](api.md)。布局直写、梯度 dtype 和参数片上转换
共用原有 FP32 数学计算与 workspace。下面分别说明布局、写回、类型转换和 raw tiling。

## 布局与内部总接口适配

独立 Finalize 的 `output_layout` 控制 dq/dk/dv/db/dg 全部五个逐 token 梯度，
dA/dbias 不受其控制。op 定义另有内部可选 string 属性 `model_layout`，默认空字符串
表示 standalone，非空仅接受 `BSND/BNSD/TND/NTD`。属性总数为 11，内部 L0 函数签名
在末尾追加 `modelLayout`；独立 ACLNN 不新增公开参数，继续通过默认值进入 standalone。

A2/A3 使用现有 outputTokenMajor：token-major 地址为 `(b*T+t)*H+h`，
head-major 地址为 `(b*H+h)*T+t`。dg 按 D=128 展开，db 为标量。
token-major 行间跳过 H-1 个 head；head-major 行间无间隔。
db 写出按 gateOutputTokenMajor 选择。跨头写出时，每行在 UB 中按 32 字节对齐。
同一头的 token 连续时，向独立输出槽写入连续的 FP32 值或转换后的 BF16 值，
每片只发一笔 DataCopyPad，字节数为有效行数乘以 db 元素大小。

A5 的 GatePost 和 dBeta 写回复用 FinalizeOutputOffset，并按布局标记选择 GM stride。
总接口内部将同一公开 layout 传给 `output_layout` 与 `model_layout`：

- q/k/v 及 dq/dk/dv 随 layout；成对提供 rstd 时，q/k 固定为 head-major q_hat/k_hat。
- 公开 do/raw_g/beta 及 dg/db 固定 token-major。A5 do 由 ACLNN 直接传给 Prepare/Dhu
  进行原生 stride 读取；普通 beta 转置一次供 Recompute/Finalize 共用，因此 Finalize 的 beta 输入仍为
  head-major，raw_g 则保持 token-major。
- outputTokenMajor 控制 q/k/v 梯度，gateOutputTokenMajor 控制 db/dg；混合布局路径的
  Gate 梯度始终为 token-major，独立路径则由 `output_layout` 决定。

布局只由显式字符串确定，输出 shape 仅用于校验。`T == H` 时不得交换 H/T 或根据同形
维度猜测布局；非法 `model_layout` 在 host 报告中给出参数名、实际值和合法集合。

验证设计覆盖 dense/packed、独立调用的两种输出顺序、总接口四种 layout、非对齐尾块、
奇数 head、H=T、raw_g/beta 四种 dtype 和 norm/sigmoid 分支。预期值由独立 CPU 数学
标杆生成；比较布局转换只存在于测试侧，不改变数学公式、输入值域、精度阈值或公开契约。

## 历史 A2/A3 布局定向验证

2026-10-28，在 Ascend910B3 / CANN 9.2.0 上重建 wheel 后，24 组独立 Finalize
用例的七个输出与旧实现按目标布局排列后的结果逐元素一致，12 组默认布局检查通过。
覆盖 dense B=2、packed 含空序列、T=65 尾块、H=3、H=T=4、norm 开关及 BF16/FP32 beta。
这是当时写回布局等价性验证，不替代当前实现的完整 ATK 或 A5 设备验收。

## Gradient dtype writeback

All gate arithmetic, chunk partials and parameter reductions remain FP32.
The A2/A3 final gate stage writes FP32 dg directly or uses CAST_RINT to pack
BF16 dg after reduction. MTE3 completion protects each output slot before its
next vector write and both slots at the band boundary.
The A5 gate stage uses its retired raw-gate tile at UB[176,208) KiB for the
BF16 result; the existing stage7 MTE3-to-MTE2 event protects its lifetime.
No UB allocation or workspace size changes are needed.

Stage 12 reduces and writes dA/dbias in FP32, retaining the original
FP32 parameter reduction and writeback path. A_log/dt_bias are FP32 inputs.
The output descriptors select writeback types; no extra launch is introduced
in A2/A3 or A5 V2. A5 legacy retains its FP32 device ABI and L2 converts its
outputs as a compatibility fallback; it does not gain the V2 fusion benefit.

Validation compares all four raw_g/beta dtype combinations with FP32 A_log/dt_bias against
FP32-output baseline results rounded once to each requested output dtype.
Cover both standalone output orders, the total-interface layouts, saved/recompute,
dense/packed, empty sequence and partial chunks. Separately compare the independent
CPU mathematical golden. These are coverage requirements, not a device-pass claim.

## 原始 gate 参数的片上类型转换

Finalize 的 raw_g/beta 支持 BF16/FP32，dg/dbeta 跟随对应输入；A_log/dt_bias 及其梯度
固定 FP32。FP32 累计量 gk、d_aqk、dq_raw、归约 workspace 不变，独立 Finalize 的
output_layout 仍控制五个逐 token 梯度。

### Arch22 的任务分配与流水

A2/A3 的 101、102 两个 tiling key 共享调度和 UB 布局，保持原有的输入、输出、
host tiling、workspace 大小和 192 KiB UB 预算。令 C 为 chunk 数，H 为头数，K 为
启动的 AIC 数，初始任务数为 W = ceil(H/2) × C。每个 AIC 与两个 AIV 配合。

- 变长输入的相邻头对按相反方向遍历 chunk。工作序号决定双缓冲 bank，物理
  chunk 和 head 决定所有张量索引，包括 S12 的 partial。定长输入保持正序。
- H 为奇数时，最后一个头最多能配对 P = min(floor(C/2), W − K) 组。只有
  ceil((W − P)/K) 小于 ceil(W/K) 时才配对。前 P 项与后 P 项对应，每路都处理
  一个完整的 chunk，长块分给 owner 0。其余任务只占一路，统一排在末尾。
  这样每个已启动的核至少有一项工作，S0 的状态预取不跨越空闲后又激活的通路。
- 两路若有不同的带数，较短的一路参与上带的空握手，不访问该带的 GM。
  AIC 在各路首个有效带加载下三角矩阵。S8 的低带和 S10 的最后一段有效行只做
  K=32 的乘法，另一带需要跨带贡献时保留 K=64。AIC 与 AIV 对每个有效带
  使用同一套 ready、loaded 事件计数，空伙伴也完成握手。
- 首轮 S0 预取下一轮状态。稳态将预取移到 S6 发出就绪信号后，避免占用 S2
  的 MTE2 队列。L1 内预取区与 S8、S10 使用的区间不相交。

### Arch22 的片上数据与数值顺序

- S3 在 UB 保存逐行的严格下三角位掩码，S5 结束时保留 Q、K、gk、dBeta 和
  逆向首带的 dG。dG 使用原下三角浮点矩阵的 [64,80) KiB 区间。尾块只搬有效
  行，最后一片补零，空片不发起越界 DMA。
- S7 使用 32 行分带。令 c 是中心值，d 是有方向的指数差。整数部分使用
  FP32 加减 1.5 × 2²³ 取最近偶数。同一带先夹到 [−127,127]，在选定方向
  后再执行下限 −126，跨带直接使用 [−126,127]。按原顺序从 c 和 gk 还原
  残差，保留 FP32 Exp 和幂的乘法。该处理不依赖门控值单调。同带正指数
  直接保留在 bandExp，供 S9 和 S11 读取。
- S9 一次处理最多 32 行。归一化投影和逐行乘积采用同一块临时区，dQ 直接
  写入用户输出，dG 留给 S11。行归约将 128 通道分为两半，每半先按 8 通道
  归约，再合并 8 个部分和。32 行所需的临时区是 [182,184) KiB。
- S11 每带使用两个 16 行槽，分别占用 [88,120) 与 [120,152) KiB。每槽包含
  left、right、dK 和 raw_g。BF16 的 raw_g 在片上转换为 FP32。先处理高行，
  每 8 行保留原逆扫树、跨组进位及参数归约顺序。短组仍逐行累积。dK 归一化、
  dBeta 与 gate 计算穿插到独立的向量指令之间。两个输出都在带末等 MTE3 完成。
- 最后一带的 MTE2 读完工作区就发布 WORKSPACE_FREE。随后只有 UB 计算、
  用户输出和独立 partial 写回，不再访问该 bank。S12 在全体 AIV 同步后按原
  chunk 顺序累加，完整的 16 项循环展开，尾项只处理实际个数。中间结果采集
  保留诊断布局与写回路径。

### A5 及总接口

A5 在 Stage11 VF 加载 BF16 寄存器后转换 FP32，沿用原有 FP32
链式求导；BF16 全掩码覆盖全部 128 个元素，不能复用只覆盖一半 lane 的 FP32 掩码。
Stage12 的参数跨 chunk 归约及写回均保持 FP32。

总接口 saved/recompute 均直接透传原始 raw_g，不为其插入独立 GM FP32 Cast；
Recompute 在 Vector 读入 BF16 raw_g 后升精度。Finalize 接收原始 raw_g，普通 beta 已在
ACLNN 中转换为内部 head-major。A5 legacy 单体实现保留原有支持范围，融合覆盖
A2/A3 staged 和 A5 V2/独立 Finalize。

验证应覆盖 raw_g/beta 四种 dtype 组合、dense/packed、输出布局、saved/recompute、
可选 bias、空序列和尾块，并检查 BF16 dg/db 写回及 FP32 参数梯度。性能结论必须来自
当前实现的独立实测，不能由 Cast 数量或历史结果推断。

## A5 raw tiling 与 host 检查

A5 `ChunkKdaBwdFinalizeTilingData` 的逻辑结构大小为 **184 字节**。host 在写入结构后
将 raw tiling size 设置为 `sizeof(TilingData)+8`，即 **192 字节**，与设备侧
`opParaSize` 一致。Arch22 保留自己的 tiling 数据和处理路径。

host 测试通过 `static_assert` 固定 184 字节逻辑 ABI，并在 A5 成功路径检查 192 字节
raw size。typed getter `GetTilingData<T>()` 会重置 raw size，所以必须先读取并保存
`GetRawTilingData()->GetDataSize()`，再使用 typed getter 检查布局字段。
raw tiling 修复、DFX、host/ATK 资产和文档更新均属于正确性与可验证性工作，
不作为 O1/O2 性能机制。

## 总接口内部 FP32 beta_eff / BF16 db

A2/A3 总接口按原始 beta dtype 分配 db，通过现有 model_layout 调用 Finalize。
输入 BetaT 与输出 DTYPE_D_BETA 分离，原 FP32 数学和 UB 生命周期保持不变，
仅最终 pack/store 使用输出类型。独立 Finalize API 继续要求 db dtype 与其 beta 输入一致；
新增组合只供融合 sigmoid 的总接口路径使用。

## A5 块内梯度精度

Stage5 将严格下三角的 `dAqk`、`dAkk` 和重定标后的 Q/K 操作数直接排成 FP32 NZ，供 Stage6/8 的 IEEE FP32 Cube 乘法使用。原有 UB 和 L1 分区可容纳同样大小的 FP32 数据。矩阵保留 $2^{16}$ 缩放，Stage7/9 在恢复 band 指数因子后再撤销缩放，以保留饱和门控下的小值。

每个 32 行 band 只搬运和计算因果三角形覆盖的 K 范围，尾部向上对齐至 8 个 FP32 元素。转置乘法拼接右侧的两项；拼接结果占用两个 L0B 槽时，Cube 等待两个槽的读取完成信号，乘法结束后归还。

Stage11 使用 `t = exp(-abs(x))`、`sigmoid'(x) = t / (1 + t)^2` 求门控导数，避免正饱和区计算 `1 - sigmoid(x)` 时丢失有效位。

A6（DAV_9201）沿用 A5 的公式、Stage 依赖和 CG=2 任务粒度，核组改为 1 AIC : 1 AIV，
由单个 AIV 依次处理两个 head。UB 主区为 368 KiB，由 144 KiB 阶段临时区和两个
112 KiB head 常驻区组成；保留 A5 的双 head L1 布局，并调整跨核握手及临时区复用。
A6 在 arch92 中独立维护 kernel 和 VF，保留 A5 的 FP32 块内梯度及稳定 gate 导数修复，
适配 A6 的向量访存宽度与循环边界；A5 的 arch35 实现保持不变。Host 复用现有 tiling
结构与 key 1–4，A6 入口使用 MIX_AIC_1_1。
