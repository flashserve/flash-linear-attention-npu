# FlashGdnFwd 验证记录

## 版本与范围

- 算子：`flashgdn_fwd`
- 代码提交：以 PR head 或后续修复提交为准，运行前记录 `git rev-parse HEAD`
- 支持平台：`ascend910b`、`ascend910_93`
- 公开入口：`fla_npu.ops.ascendc.npu_flashgdn_fwd`

## 本地回归

在仓库根目录运行：

```bash
python -m unittest tests/operators/flashgdn_fwd/test_flashgdn_stable_bridge.py -v
```

覆盖默认 scale、四种 layout 的 view 适配、offset/stride、非法 metadata 透传、layout/rank 错误透传和输出 shape helper。没有 g++ 时，C++ shape helper 用例会跳过，不能作为设备验收结论。

## 设备验收矩阵

| 平台 | 输入 | 精度 | 性能 | workspace | 确定性 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| ascend910b | BSND、BNSD、TND、NTD | O/HT 与 CPU 标杆逐元素或阈值对比 | 固定输入多轮 Task Duration | 记录 GetWorkspaceSize | 重复调用输出哈希 | 待实机回填 |
| ascend910_93 | BSND、BNSD、TND、NTD | O/HT 与 CPU 标杆逐元素或阈值对比 | 固定输入多轮 Task Duration | 记录 GetWorkspaceSize | 重复调用输出哈希 | 待实机回填 |

每条设备回执需保留源码 commit、构建产物、输入 shape/layout、返回码、误差阈值、workspace 和原始计时。非法 shape、dtype、layout、cu_seqlens 组合需同时断言参数错误码和结构化错误文本。
