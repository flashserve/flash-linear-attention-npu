# FlashKdaFwd

面向 Atlas A2 / A3 的 KDA 分块前向算子。每块处理 32 个 token，K、V 维度均为 128。
按序列和值头分配任务，支持分组查询、变长序列、小 B*H 多核 V-band 切分以及训练所需的中间结果。

算子由 OPP 生成内部 ACLNN 接口。上层按需传入输出张量，推理时可以只提供注意力输出。

- [输入、输出与状态约定](docs/api.md)
- [分块计算、调度与资源](docs/design.md)
