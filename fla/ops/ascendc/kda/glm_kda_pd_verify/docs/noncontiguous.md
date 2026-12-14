# 外层非连续实现约定

非连续支持需要贯通声明、Host 和 kernel：普通 Ascend C 图算子应在 OpDef 中为需要保留布局的张量输入及原地输出声明 `IgnoreContiguous()`（标量 attr 无此项），ACLNN 不对这些张量调用 `Contiguous` 或物化副本，而是保留 shape、stride、storage_offset 与别名；Host 校验末维 stride=1、外层正步长且不重叠、真实 storage 边界和 DMA 参数范围，再把步长传给 kernel；kernel 按 page/request/head/time 的真实 stride 计算每块起址，向量搬运使用 `DataCopyPad`，正确填写 `DataCopyExtParams` 的块数、每块字节数及 GM 侧源/目的块间字节间隙，UB 侧间隙遵守 32B 块单位，写回原存储并保护 padding 和未使用区域。参考 [recurrent_gated_delta_rule](https://github.com/flashserve/flash-linear-attention-npu/tree/main/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule)；本算子实际使用 DirectInvoke + CATLASS DSL，没有 OpDef 图入口，因此在已有描述符和启动 ABI 中保留布局，以带真实 stride 的 `tla.copy` 表达向量 DMA 及 checkpoint 的 GM→L1 搬运，不添加无效的 `_def.cpp`。

新 kernel ABI 为 19 个一维物理-span memref、2 个 i32、18 个 i64、2 个 f32，共 2136 字节；公共 17 张量 Python 接口和 ACLNN 签名保持不变。18 个 i64 顺序是 hp/hr/sp/sh/sv/page_stride，随后 correction、key_gate、decay、normalized_key 各自的请求行/head/时间步 stride。memref 起址来自 descriptor 的 GetData（已含 offset），不得再次累加 offset。Host 仅对旧版一维历史/状态描述符使用兼容寻址规则。

Stable 桥接对 checkpoint 显式选择真实 storage 大小：通用 `nd_tensor` 在连续 view 上采用逻辑 shape 作为 storage shape，带非零 offset 时不足以描述原始分配。这里只修改本算子的 TensorArg，不改变公共 descriptor helper。历史及四份记录的输出描述符本来就保留真实 storage 大小。
