# FlashGdnFwd 测试说明

本目录放置 FlashGdnFwd 的 Python Stable 桥接回归。测试覆盖默认 scale、layout view 适配、offset/stride 保留、非法 metadata 传递和后端结构化错误路径。

## 当前覆盖

- CPU mock：288 组开关组合、固定十元组、两种变长维数和可选块索引、原生单路调用、可选槽位、输入别名、布局和错误透传。调用对标算子会直接导致失败。
- C++ shape helper：块长 32 的 dense/packed 输出、拒绝 64/128、空段、非法 `cu_seqlens`，有 g++ 或 clang++ 时执行。
- 独立 CPU 标杆：手算、状态递推、块内逆矩阵和逐次重复检查。运行 `python -B -m unittest discover -s tests/operators/flashgdn_fwd -v`。
- 公开契约：核对签名、默认值、可选输出数；C++ 规划测试额外覆盖同总数错段、越界局部块号和历史基址。
- A2/A3 专项：在已安装配套 Stable 与 OPP 的环境执行 `python -B tests/operators/flashgdn_fwd/test_flashgdn_device.py -v`。验证非零 offset、尾裁剪和跨步的边界视图，正门控增量、极小 softplus 放大后的结果，以及真实设备错误码和参数名。没有 NPU 时跳过。

## 设备验收矩阵

参见[单算子验证](../../atk/flashgdn_fwd/README.md)。设备矩阵需覆盖 AIV 多任务复用，尤其是 NTD、Hk=1、Hv=9、T=257、`cu_seqlens=[0,0,3,257]`、32 行逻辑块同时开启归一化、门控、sigmoid 和保存中间量，逐次比较 A 的有效行和尾列。不能只测试每核一个逻辑块的短输入。
