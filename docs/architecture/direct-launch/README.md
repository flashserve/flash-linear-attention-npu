# KDA / GDN `<<<>>>` 调用方式整改

先阅读 [现有接口与后端配置](01-interface.md)，再阅读
[修改方案与详细设计](02-design.md)。四份既有算子的 `docs/api.md` 继续定义其已发布
Python/ACLNN 接口；本次复用这些签名和原生产计算链，补充 `<<<>>>` 启动适配。

详设按仓内 V2 规则组织：目标与模型 case、四条实际调用链、Host / device ABI、
TilingKey 与构建、布局与可选输出、stream 同步、GM/workspace 生命周期、容量与搬运推导，
最后列出原 ACLNN 同输入对照、性能/显存证据以及未完成门禁。

关联需求：[#675](https://github.com/flashserve/flash-linear-attention-npu/issues/675)、
[#676](https://github.com/flashserve/flash-linear-attention-npu/issues/676)、
[#677](https://github.com/flashserve/flash-linear-attention-npu/issues/677)、
[#678](https://github.com/flashserve/flash-linear-attention-npu/issues/678)。

当前分支包含四算子的内部调度适配、生产 tiler 桥接和
[stage launcher](../../../fla/ops/ascendc/common/direct_launch/README.md)，
并修复 GDN output epilogue 及 A2 backward Finalize 对合法正 gate 差值的错误截断。
直调 bundle 仍显式构建，默认调用继续使用原 Stable/ACLNN。
公开入口通过环境配置选择开发中的 direct 适配；不增加四个函数的参数或返回槽。

[开发验证记录](validation.md) 第 8 节列出本轮完整公开入口对照和性能/内存表，前文保留历史诊断。
泛化精度使用原 ACLNN 公开调用做同输入对照，原 ATK/CPU 回归独立保留。
A2/A5 各尝试 108 例，原 ACLNN 可执行的各 89 例全部输出精确相等；其余原接口/缓存准备错误单列。
KDA fwd、GDN fwd/bwd 的 F1/V1 两平台各 6 例通过，独立进程正常退出。
KDA backward GVA、性能、额外 200M 显存、确定性及完整回归尚未闭环；PR 保持草稿。
