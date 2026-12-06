# kda_recoverssm_commit_compact_fused

## 支持范围

融合执行多层 KDA 状态提交与卷积历史整理，支持 A2/A3 和 A5。输入的层列表按同一顺序排列，输出原位写回 initial_state 和 conv_state。支持 FP32、BF16 及 PCW、PWC 卷积布局。

- [Python 与 ACLNN 参数、步长、别名及精度约定](docs/api.md)
- [工作项、地址计算及流水](docs/design.md)
- [测试脚本与验收用例](../../../../../tests/atk/kda_recoverssm_commit_compact_fused/README.md)
- [设备验证记录](docs/validation.md)
