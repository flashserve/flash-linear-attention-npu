# VDN 大融合前向测试

测试从帧均值、α 投影权重和可选的已投影文本 K/V、beta 调用 `vdn_forward_from_features`。CPU 标杆计算 α，独立求解文本和视频线性方程组，并复现 K/V 空间与时间卷积的 BF16 舍入。设备用例覆盖 同一动态入口的 405、810、1620 token 和邻近网格、动态帧数和网格、长文本、非连续文本，以及 PyTorch 的两种确定性设置。

在仓库根目录运行 CPU 标杆自检或已安装 910B wheel 的设备测试：

```sh
python -m unittest discover -s tests/atk/vdn_forward -p test_reference.py
VDN_TEST_DEVICE=0 python -m unittest discover -s tests/atk/vdn_forward
```

下面的命令测量含 K/V 卷积、帧均值投影及文本初态的完整入口，计时前与 CPU 标杆比较：

```sh
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 27 15 --text-length 3797
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 27 30 --text-length 3797
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 54 30 --text-length 3797
```

添加 `--deterministic` 可测 PyTorch 确定性模式。脚本关闭 matmul 和卷积的 HF32，预热八次，输出同步墙钟耗时的分位数和所选卡的分配峰值。
