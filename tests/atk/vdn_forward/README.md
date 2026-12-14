# VDN 大融合前向测试

测试从帧均值、α 投影权重和可选的已投影文本 K/V、beta 调用 `vdn_forward_from_features`。CPU 标杆计算 α，独立求解文本和视频线性方程组，并复现 K/V 空间与时间卷积的 BF16 舍入。设备用例通过同一动态入口覆盖每帧 405、810、1620 个 token 及邻近网格，还包括尾帧、长文本、非连续文本视图和 PyTorch 的两种确定性设置。

在仓库根目录运行以下命令。第一条仅检查 CPU 标杆，第二条在安装了 910B wheel 的环境中执行完整测试。

```sh
python -m unittest discover -s tests/atk/vdn_forward -p test_reference.py
VDN_TEST_DEVICE=0 python -m unittest discover -s tests/atk/vdn_forward
```

下面三组命令固定 85 帧、7 头和 3797 个文本 token，测量包含 K/V 卷积、帧均值投影和文本初态的完整入口。`--short-conv` 的参数顺序为高、宽。每组计时前都与 CPU 标杆比较。

```sh
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 27 15 --text-length 3797
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 27 30 --text-length 3797
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 54 30 --text-length 3797
```

添加 `--deterministic` 可测 PyTorch 确定性模式。脚本关闭 matmul 和卷积的 HF32，预热八次，输出同步墙钟耗时分位数和所选卡的显存分配峰值。该耗时包含 Python 调用和同步开销。要查看纯设备耗时和发射次数，可用 profiler 检查 `VdnUnified` 记录。
