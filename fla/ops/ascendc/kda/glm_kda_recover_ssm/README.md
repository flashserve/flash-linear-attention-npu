# GLM KDA RecoverSSM Verify

Ascend 950 的单层融合 Verify 算子，覆盖输入投影、因果卷积、KDA 状态递推、门控 RMSNorm、
输出投影和验证记录写回。普通 Verify 保持 checkpoint 不变；延迟 Verify 的状态规则见接口文档。

- [接口、状态语义与显式权重准备](docs/api.md)
- [分核、流水和资源设计](docs/design.md)
- [用例、同条件性能与验证边界](../../../../../tests/atk/glm_kda_recover_ssm/README.md)

## 支持范围

原 ND 入口保留。主形状 B=1～50 使用参数化共享程序；显式 Prepared 入口支持 B=1～5，
由调用方在模型加载或重载时准备并持有两份不可变权重。准备成本与逐次 Verify 耗时分别统计。
DSL 仅用于构建，运行时通过 Stable ABI 包装与两段式 ACLNN 调用已编译的设备资源。
