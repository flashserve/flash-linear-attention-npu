# FlashGdnFwd ATK 验收入口

该目录登记 FlashGdnFwd 的正式设备验收范围。当前 PR 已完成 CPU Stable 桥接回归，A2/A3 的真实构建、部署、精度、性能和确定性结果仍需按仓库 ATK runner 生成并回填。

## 验收范围

- `ascend910b`、`ascend910_93`
- BSND、BNSD、TND、NTD 四种 layout
- dense、packed、initial state、尾块和非法参数
- O/HT 精度、workspace、重复调用确定性和性能

设备回执需记录源码 commit、构建产物、输入矩阵、返回码和误差阈值。
