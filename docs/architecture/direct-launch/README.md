# KDA / GDN `<<<>>>` 调用方式整改

先阅读 [接口定义](01-interface.md) 和 [C ABI 草案](api-proposal.h)，再阅读
[修改方案与详细设计](02-design.md)。四份既有算子的 `docs/api.md` 继续定义其已发布
Python/ACLNN 接口；此处定义的是尚未实现的跨算子 direct 后端提案。

关联需求：[#675](https://github.com/flashserve/flash-linear-attention-npu/issues/675)、
[#676](https://github.com/flashserve/flash-linear-attention-npu/issues/676)、
[#677](https://github.com/flashserve/flash-linear-attention-npu/issues/677)、
[#678](https://github.com/flashserve/flash-linear-attention-npu/issues/678)。

当前分支交付完整接口/设计提案与四算子相关的十项
[stage launcher 原型](../../../fla/ops/ascendc/common/direct_launch/README.md)，
并修复 GDN output epilogue 及 A2 backward Finalize 对合法正 gate 差值的错误截断。
原型显式构建，不进入 wheel，不注册公开 Python 算子，不替代当前 Stable/ACLNN
调用链；它不能作为四个需求已解决的证据。

[开发验证记录](validation.md) 列出 A2/A5 最小设备诊断、公开 ACLNN 基线、失败和剩余工作。
完整 SDK、四算子的生产 direct 调度、KDA backward GVA 扩展、有界 workspace 和公开 Python/Stable
bridge 都仍需实现和验收。目标模型的精度、性能、200M 显存和确定性尚未达标确认。
