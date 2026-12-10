# Prepare 在整体前向中的验证范围

本次 Prepare 变更随公开 `npu_chunk_kda_fwd` 整体前向验收，当前功能、精度、
协议、性能证据及最终包待办统一见
[整体前向验证](../../chunk_kda_fwd/docs/validation.md)。

冻结 a744bfd82 包含 Small/SL2 数值稳定路径、归一化语义保护和已采用的批量搬运/计算
优化。组件和原始诊断数据保留在任务证据中，未把 experimental 源码或失败候选放入本次 PR。
组件通过不单独构成整体前向通过证明。

独立 BF Prepare、公开 BF 缓存经低层 FwdH/Finalize 独立重放不属于本次整体验收项，
也未声明其既有精度问题已经解决。不要把完整 V2 的私有 FP32 执行缓存与公开 BF
导出缓存视为同一计算链。无新增公开 dtype、算子注册、schema 或 replay 入口。
