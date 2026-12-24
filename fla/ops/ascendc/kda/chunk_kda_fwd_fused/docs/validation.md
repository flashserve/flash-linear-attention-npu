# H2U1 移植验证

基线为 `b93d175`。在 NPU3 的 CANN 9.2.0 环境中，使用
`bisheng -xasc --npu-arch=dav-3510 -O2 --cce-auto-sync=off` 交叉编译
`chunk_kda_fwd_fused.cpp`，通过独立 ACL 启动器向 Ascend950 npusim 传入 tiling。
主机 tiling 通过 g++ C++17 语法检查。另将主机与设备端的分流条件提取出来，
检查了 7,680 组参数组合，覆盖头数、批次、长度、门控精度、变长及状态选项。

## 设备内核结果

输入 Q/K/V 为 BF16，G/Beta 为 FP32。随机种子 20261214，包含全零 Q、全零 K 和极小 Q。
CPU 对照使用 FP32 逐 token 状态递推，L2 归一化 epsilon 为 1e-6，
scale 使用 tiling 中的 BF16 值，lower bound 为 -5。数值为 attention 输出的最大绝对误差。

| H | T | block 数 | 测试路径 | 相对 CPU 参考的最大绝对误差 | 和原版比较 |
| --- | --- | --- | --- | --- | --- |
| 64 | 128 | 32 | H2U1，BSND 写回 | 2.85e-5 | 原版 64 block 仿真 900 秒超时 |
| 2 | 384 | 1 | 手动指定双头 block，BSND 写回 | 2.34e-5 | 转为相同布局后最大绝对差 3.05e-5 |
| 2 | 129 | 2 | 通用路径，尾块 | 2.52e-5 | 逐字节一致 |

三组输出均无 NaN 或 Inf。64 头的 Cube 日志出现两条浮点下溢警告。
两头 384 token 用例仅隔离验证单个 block 的跨轮行为，正式分流条件只选 64 头。
模拟器数据取自任务完成后的输出文件，未使用自动生成的性能报告。

## 待真机验证

在安装当前构建产物的 Ascend950 上执行
`python3 tests/atk/chunk_kda_fwd/check_h2u1.py`。脚本通过 V2 调用，
以请求 final state 的通用路径作为对照。随后跑 chunk32 ATK 回归及同输入、同布局的长序列性能对照。
本次未运行完整 wheel、ATK 或真机性能测试。
