# kda_recoverssm_commit_compact_fused

## 支持范围

融合执行多层 KDA 状态提交与卷积历史整理，支持 A2/A3、A5 和 A6（`ascend960dt`）。输入的层列表按同一顺序排列，输出原位写回 state 和 conv 各层的原始存储。state 支持 FP32/BF16，conv 支持 FP16/BF16 和 PCW/PWC 布局，correction 为 FP32，normalized_key 和 decay 为 BF16。

- [Python 与 ACLNN 参数、步长及别名约定](docs/api.md)
- [工作项、地址计算及流水](docs/design.md)
- [CPU 标杆与状态快照 L1 判定](../../../../../tests/atk/kda_recoverssm_commit_compact_fused/executor_kda_recoverssm_commit_compact_fused.py)
