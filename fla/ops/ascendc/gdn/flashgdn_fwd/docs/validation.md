# FlashGdnFwd 验证记录

## 原生特性整改基线

`c7f27428` 的扩展模式实际转发给了对标算子，旧包装层对照、设备冒烟及旧默认路径回放都不计入本次扩展验证。该版本本地桥接测试共 14 项：13 通过，1 项缺 g++ 跳过。整改保留原有 Stream32 状态链，采用仓内 `CHUNK_DEPENDENT` V1 的跨块状态所有权约束，不沿用其分核数。验证分三层：禁转发与输出规划测试、单独只打包 `flashgdn_fwd` 后检查公开调用的全部设备任务、独立 CPU 数学标杆逐槽对照和重复调用检查。主要风险为 packed 重复边界、初态触发、VK 转置、跨 32 行的尾块和被关闭的输出。A3 的编译结果不得当作真机结果。

## 版本与范围

- 算子：`flashgdn_fwd`
- 代码提交：以 PR head 或后续修复提交为准，运行前记录 `git rev-parse HEAD`
- 支持平台：`ascend910b`、`ascend910_93`
- 公开入口：`fla_npu.ops.ascendc.npu_flashgdn_fwd`

## 验收口径

- 功能以公开接口为主，并补充直接 ACLNN 入口的正、负例。公开调用要覆盖尾轴非连续的 Q/K/V、两种初态、无末态、非对称 VK、空段、无偏置和带偏置门控。CPU 独立公式对照与重复逐字节比较仅为开发验证，正式 L1 仍需 Ascend 小算子拼接版本及测试规范。
- 典型性能对照：A2 910B3，H20 FLA `chunk_gated_delta_rule` 的 `bt=32,mode=L0B0G0,gpu`；显式 `disable_recompute=False, output_final_state=True`，无初态、取十元组前两项 O/HT，定长 BSND，变长按 `[769,1279]` 重复八次。Q/K/V/O 为 BF16，g/beta 为 FP32。预热 2 次，正式 10 次，同次调用设备任务求和后取算术平均；逐例 H20/A2 至少 0.8。若只有 `FlashGdnFwd` 主核计时则单列，不能替代完整调用。

|用例|B / T / Hk / Hv|布局|H20 μs|A2 对应耗时上限 μs|
|---|---|---|---:|---:|
|perf1|1 / 8192 / 16 / 32|BSND|859.9|1074.875|
|perf2|2 / 16384 / 8 / 16|BSND|1678.0|2097.5|
|perf3|4 / 32768 / 4 / 8|BSND|3377.8|4222.25|
|perf4|1 / 16384 / 16 / 32|TND|1514.8|1893.5|
|perf5|1 / 16384 / 16 / 48|TND|2259.8|2824.75|
|perf6|1 / 16384 / 16 / 128|TND|5707.4|7134.25|

## 本地回归

在仓库根目录运行：

```bash
python -m unittest tests/operators/flashgdn_fwd/test_flashgdn_stable_bridge.py -v
```

覆盖 BNSD 默认值、固定十元组、显式和自动块索引、拒绝非 32 块长、四种 layout 的 view 适配、offset/stride、非法 metadata 透传、layout/rank 错误透传和输出 shape helper。没有 g++ 时，C++ shape helper 用例会跳过，不能作为设备验收结论。

## 布局与长序列工作区回归

对照单一 ACLNN 版本 `a613acd2e`，固定输入生成器、开关、CPU 标杆和误差标准。分别检查四种布局的未过滤任务表、偏移与步长 2 的视图、输出别名和十槽精度。连续布局不得因为轴序不同而新增 Transpose 或 Contiguous。对比同一输入的全部公开结果，另测超出单个临时区容量的定长和变长序列、空段、跨界状态和门控。工作区分别记录 Host 规划和 ACLNN 实际查询值，区别于调用方持有的公开输出。性能用上表相同六组配置与预热、采样口径复核。

## 设备验收矩阵

| 平台 | 输入 | 精度 | 性能 | workspace | 确定性 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| ascend910b | BSND、BNSD、TND、NTD | O/HT 与 CPU 标杆逐元素或阈值对比 | 固定输入多轮 Task Duration | 记录 GetWorkspaceSize | 重复调用输出哈希 | 待实机回填 |
| ascend910_93 | BSND、BNSD、TND、NTD | O/HT 与 CPU 标杆逐元素或阈值对比 | 固定输入多轮 Task Duration | 记录 GetWorkspaceSize | 重复调用输出哈希 | 待实机回填 |

每条设备回执需保留源码 commit、构建产物、输入 shape/layout、返回码、误差阈值、workspace 和原始计时。非法 shape、dtype、layout、cu_seqlens 组合需同时断言参数错误码和结构化错误文本。
