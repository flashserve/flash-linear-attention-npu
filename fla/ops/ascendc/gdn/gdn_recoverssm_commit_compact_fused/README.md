# gdn_recoverssm_commit_compact_fused

## 功能

按提交计划回放推测解码中已接受的 token，在一次调用中更新多层 GDN 状态并压缩卷积历史。跨块时可同时保存边界快照。

## 输入

按层传入卷积缓存 `convstates`、状态缓存 `state`、修正向量 `correction`、归一化 Key `normalized_key` 和衰减系数 `decay`。各层共用一份请求提交计划。

## 输出

原地更新 `convstates` 和 `state`，Python 返回 `None`。其余输入只读。

## 属性

`null_block_id` 指定无效块标记，`align_mode` 控制是否按边界计划保存快照。

## 支持范围

支持 A2/A3 和 A5。所有张量采用同一 NPU 上的连续 ND 布局。状态支持 FP32/BF16，卷积缓存支持 FP16/BF16，修正向量为 FP32，Key 和衰减系数为 BF16。

## 已知限制

固定 `K = V = 128`，Value 头数须为 Key 头数的正整数倍。调用方负责生成提交计划，并保证不同请求的写目标互不重叠且不会覆盖其他请求的源块。

## 文档与示例

- [Python 与 ACLNN 接口、参数约束及调用示例](docs/api.md)
- [状态回放、卷积窗口与分核设计](docs/design.md)
- [ACLNN 调用示例](example/example_aclnn.cpp) 和 [运行脚本](example/run.sh)
- [CPU 标杆](tests/reference.py) 和 [接口回归测试](tests/test_npu.py)
