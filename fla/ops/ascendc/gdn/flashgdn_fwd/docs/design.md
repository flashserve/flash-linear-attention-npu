# FlashGdnFwd 显式布局适配

方案设计规则版本：V2

接口见 [api.md](api.md)。Python wrapper 扩展之后，追加独立的 mask24 门控搬运候选。既有数学 CPU 标杆与冻结输入输出继续复用。

## 1. 目标

调用方明确给出 Q/K/V 的 token/head 轴，支持真实连续 BNSD/NTD 存储。优先使用现有 ACLNN 的 stride 判断，无须增加 Stable schema 或 C ABI 参数。

## 2. 调用及数据流

显式定长 head-major 输入在 Python 交换轴 1/2，packed 输入交换轴 0/1。`transpose` 生成共享存储的 token-major 逻辑 view，随后走原 Stable 桥。原 ACLNN `InputStorage` 从 view 的 strides 识别底层连续 head-major，形成内部 `[B,H,T,D]` 描述并清除 QKV 对应的 token-major mask 位。

g/beta 原样传入；普通连续门控的 mask 为 24。基线 `BuildPlan` 为 rawG/beta 分配搬运区域，`FlashGdn::Run` 内的 `MaterializeFullInputs` 将门控转为 BHT 后调用 Prepare。O 保持 token-major 直写。

适配不执行 `contiguous`、clone 或设备计算。非连续 head-major 输入仍保留原始 offset/stride，由既有后端选择所需连续化。显式 layout 的 rank/cu 冲突在 wrapper 拦截，原默认调用保持原转发方式。

离线验证覆盖四种 layout、共享存储和数值次序、offset/尾轴 stride、非法布局和默认调用。硬件验证覆盖真实连续 BNSD/NTD、同值 token-major 对照、两个输出逐位比较及单次原始设备任务表。

## 3. mask24 门控搬运候选

仅对 `tokenMajorMask==24` 启用 `QkvLayout=0, RawBthPrefix=true`。host 不再分配 rawG/beta 整域转换区，kernel 跳过这两路 GM 重排与对应的阶段 barrier。workspace 减少 `2*B*T*Hv*sizeof(float)`，原区域均按 512 字节对齐。

双窗路径保持 `PrefixPairPublic` 的 AIV head 所有权、逐 token 加法、补偿和后续计算顺序。新 loader 用原 InputBth 暂存区按块读取 BTH 的 beta/g，通过 Gather 写入原 `[head,BT]` UB 槽；随后执行既有计算。单窗复用既有 RawBthPrefix loader。暂存区换义由 V→MTE2、MTE2→V 和 Gather 后的 V→MTE2 事件闭合；不增加 UB、L1 或 GM 槽。

其他 mask 维持原分支。候选先以同一冻结 perf1/perf4 输入检查两输出原始字节，再同卡比较性能；实际 SDK 构建与 host workspace 检查单独记录。

## 4. BT32 U 对角精度修订候选

冻结基线为 `1bf5319675d59e7bef6914c55806470368050ffd`，私有 tiling 改为 ABI10。
公开接口、W、BF16 A、有效 FP32 beta 和既有 CPU 标杆不变。记 `R` 为 BF16 `CAST_RINT`，
`X=FP32(V_bf16)*beta_fp32`。Prepare 的 CU 改为 `U32=A_bf16 @ R(X)`，操作数仍为 BF16、
累加及 Fixpipe 输出为 FP32。H 的 V1 先计算 `U32+(X-FP32(R(X)))`，再减原来的 `W @ H_bf16`。
A 的对角为 1，修正仅补回对角输入的舍入差；非对角输入、W 和最终 Vnew/Vdecay 的 BF16 舍入边界沿用基线。

不另建非对角 A 或 GM 槽。U 的 head-major GM 区域为 `4*B*Hv*T*128` 字节，较基线增加
`2*B*Hv*T*128` 字节；Score lookahead 的别名证明同步按 FP32 U 范围计算。
Prepare/H scratch 及三个原生 tiling 的序列化尺寸、偏移不变。共享 Prepare/H 的编译期开关默认关闭，
只有本融合入口显式开启，旧独立 Prepare64/128 与 ChunkFwdH 继续消费 BF16 U。

H 接收与 Prepare 相同的 V/beta 地址，实际已物化的 mask 位清零；V 和 beta 独立选择 token/head-major
行距。dense 使用 shapeBatch，packed 使用物理 batch=0 与真实序列 token 前缀；均按真实块长分为两个
AIV 半片，空行 AIV 保持原有握手后退出。有效长度 1..32 对应每个 AIV 最多 16 行。

V1 的 UB 半开区间：`[0,8192)` 为 FP32 U，`[8192,16384)` 为 FP32 X/舍入差，
`[16384,20480)` 为原始 V/舍入后的 BF16 临时量，`[24576,32768)` 为转回 FP32 的 R(X)。
两份常驻 state 仍在 `[32768,65536)` 和 `[98304,131072)`，均不被覆盖。
FP32 U 改为 MTE2 直写 calc，写入前使用配对 Set/Wait `V_MTE2(ID1+slot*4)` 等待前次 V1/V2
的向量读取结束；之后 `MTE2_V` 发布 U 与 V 输入。修正的各 Cast/Sub/Add 之间用 PIPE_V barrier，
V1/V2、ping/pong、尾块和退出的原有跨核 flag/本地信用闭环保留。

数值风险沿用有限 FP32 beta、BF16 V 的既有输入域，新增的乘法和 BF16 舍入与原 RHS 相同，
没有新增 exp、除法或规避无效 token 的要求。离线 BF16 模型不能证明 Cube 指令序列逐位等价，
实际 SDK 编译、设备精度和性能结果见开发期验证记录。

## 5. BT32 Vdecay 双 BF16 精度候选

基线为第4节源码 `a5ea36385825f9c78235a03e1feea6a1cbe587e1`，私有协议 ABI11。
仅在既有 BT32 精度实例开启 `VDECAY_RESIDUAL`，独立 H 默认关闭。W、A、U 对角修正、H快照、
Vnew/O 的舍入边界与输入/精度标准不变，不按模型或shape选择分支。

V1 在 FP32 中计算 `Vg=Vnew_fp32*exp(g_last-g)`，再拆为 `hi=R(Vg)`、
`lo=R(Vg-FP32(hi))`。C2 使用原始 BF16 K，一次搬到 L1/L0A 并保留，执行
`C=K^T @ hi`（BF16操作数、FP32累加、初始化C），再执行 `C+=K^T @ lo`
（同一FP32 L0C延续累加），最终一次Fixpipe写原hWorkspace。无需额外FP32 H中间量或V2向量加法。
两次MMAD的unit flag依次为`0b10/0b11`，只有低部末条发布最终Fixpipe许可。

原H host固定按`4槽*64行`预留vUpdate区，gated BT32的hi/lo各按`2槽*32行`使用。
记`planeBytes=cubeCores*2*32*128*sizeof(BF16)`，hi为
`[vUpdateOffset,vUpdateOffset+planeBytes)`，lo紧接其后，二者总共为原预留的一半。
两平面使用相同`vWorkOffset=(core*2+slot)*32*128`元素偏移。host/device都检查
`2*planeBytes<=kDecayOffset-vUpdateOffset`；workspace总容量及tiling尺寸/偏移不变。

V1复用第4节临时区：`[24576,32768)` FP32存hi转回值，`[16384,20480)` BF16存lo。
g广播的calc有效切片随尾长变化，最大末地址15360，小于16384，因此拆分不与活跃calc重叠。
hi仍在原ping/pong输出区，两份常驻state不动；两个GM写在同一次PIPE_MTE3 vec1Done发布前完成，
之后原MTE3_V等待保护UB复用。0行AIV仍只做原有握手，不搬hi/lo。

C2复用原块的第0组L1/L0A/L0B及事件：K的MTE1读完即释放L1，L0A保留至两次MMAD完成才释放；
每个B部分分别完成L1/L0B的ready/free闭环。同一块只等待一次vec1Done、发布一次cube2Done。
V2和两槽vec2Done信用、C1资源预置与最终事件回收均沿用原协议。

hi/lo把原单次BF16舍入的剩余部分保留为第二个BF16操作数，有限且BF16 hi可表示的输入下减少
Vg舍入误差。FP32累加顺序仍需设备验证；离线模型只验证公式与地址/事件计数，不替代硬件结果。
