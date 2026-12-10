# FlashGdnFwd 显式布局适配

方案设计规则版本：V2

接口见 [api.md](api.md)。本次实现只扩展 Python wrapper，计算、资源、同步及 workspace 继续使用固定基线。既有数学 CPU 标杆与冻结输入输出继续复用。

## 1. 目标

调用方明确给出 Q/K/V 的 token/head 轴，支持真实连续 BNSD/NTD 存储。优先使用现有 ACLNN 的 stride 判断，无须增加 Stable schema 或 C ABI 参数。

## 2. 调用及数据流

显式定长 head-major 输入在 Python 交换轴 1/2，packed 输入交换轴 0/1。`transpose` 生成共享存储的 token-major 逻辑 view，随后走原 Stable 桥。原 ACLNN `InputStorage` 从 view 的 strides 识别底层连续 head-major，形成内部 `[B,H,T,D]` 描述并清除 QKV 对应的 token-major mask 位。

g/beta 原样传入；普通连续门控的 mask 为 24。当前 `BuildPlan` 为 rawG/beta 分配搬运区域，`FlashGdn::Run` 内的 `MaterializeFullInputs` 将门控转为 BHT 后调用 Prepare。QKV 无整域重排，门控有整域重排；设备任务数需由实际 profiler 验证。O 保持 token-major 直写。

适配不执行 `contiguous`、clone 或设备计算。非连续 head-major 输入仍保留原始 offset/stride，由既有后端选择所需连续化。显式 layout 的 rank/cu 冲突在 wrapper 拦截，原默认调用保持原转发方式。

离线验证覆盖四种 layout、共享存储和数值次序、offset/尾轴 stride、非法布局和默认调用。硬件验证覆盖真实连续 BNSD/NTD、同值 token-major 对照、两个输出逐位比较及单次原始设备任务表。
