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
