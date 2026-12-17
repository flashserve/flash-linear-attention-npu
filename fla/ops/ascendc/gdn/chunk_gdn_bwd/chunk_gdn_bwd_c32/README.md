# ChunkGdnBwdC32

## 支持范围

A2/A3 的 C16、C32 定长 FP32 反向共用此内部算子。名称中的 32 表示计算面板宽度，实际分块长度取自前向缓存 A 的最后一维。请通过 [GDN 组合反向](../chunk_gated_delta_rule_bwd/docs/api.md) 调用。

- [内部输入输出及约束](docs/api.md)
- [核间分工与工作空间](docs/design.md)

在仓库根目录使用已安装对应 OPP 和适配层的环境运行训练及长序列回归。

```bash
GDN_TEST_DEVICE=npu:0 python -m pytest -q tests/atk/chunk_gated_delta_rule_bwd/test_gdn_c64_backward_kv.py -k backward_c32
```
