# VDN 视频线性注意力大融合

`fla_npu.ops.vdn.vdn_forward_from_features` 面向 Ascend 910B 和 910C，一次发射 `VdnForward`，由多个 AIC 和 AIV 协同计算。调用方提供投影后的视频 Q/K/V、视频 beta、窗口边界、逐帧均值和衰减投影参数，可选提供已投影的文本 K/V 和 sigmoid 后的文本 beta。

算子内部计算逐帧衰减 α 和文本初态，完成可选的 K/V 短卷积、SiLU、Q/K L2 归一化、FP32 Newton–Schulz 求逆、双向扫描，以及窗口外状态的合并与读出。返回单个 BF16 张量 `[F,H,S,128]`。模型侧负责局部窗口注意力、后续 RMSNorm、门控和输出投影。

- [接口文档](docs/api.md)说明模型入口、输入布局、可选参数及调用示例。
- [设计文档](docs/design.md)说明任务划分、核间同步、工作区和精度策略。

## 构建

构建需要 Ascend C 编译器、PTO 头文件和 CATLASS。在仓库根目录按目标设备选择一条命令。

```sh
# Ascend 910B
FLA_NPU_SOC=ascend910b FLA_NPU_OPS=vdn_forward python scripts/build_wheel.py
# Ascend 910C
FLA_NPU_SOC=ascend910_93 FLA_NPU_OPS=vdn_forward python scripts/build_wheel.py
```

## 精度验证与性能测试

测试从帧均值、α 投影权重和可选的已投影文本 K/V、beta 调用 `vdn_forward_from_features`。CPU 标杆计算 α，独立求解文本和视频线性方程组，并复现 K/V 空间与时间卷积的 BF16 舍入。设备用例通过同一动态入口覆盖每帧 405、810、1620 个 token 及邻近网格，还包括尾帧、长文本、非连续文本视图和 PyTorch 的两种确定性设置。

在仓库根目录运行以下命令。第一条仅检查 CPU 标杆，第二条在安装了对应设备 wheel 的环境中执行完整测试。

```sh
python -m unittest discover -s tests/vdn_forward -p test_reference.py
VDN_TEST_DEVICE=0 python -m unittest discover -s tests/vdn_forward
```

下面三组命令固定 85 帧、7 头和 3797 个文本 token，测量包含 K/V 卷积、帧均值投影和文本初态的完整入口。`--short-conv` 的参数顺序为高、宽。每组计时前都与 CPU 标杆比较。

```sh
python tests/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 27 15 --text-length 3797
python tests/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 27 30 --text-length 3797
python tests/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 54 30 --text-length 3797
```

添加 `--deterministic` 可测 PyTorch 确定性模式。脚本关闭 matmul 和卷积的 HF32，预热八次，输出同步墙钟耗时分位数和所选卡的显存分配峰值。该耗时包含 Python 调用和同步开销。要查看纯设备耗时和发射次数，可用 profiler 检查 `VdnForward` 记录。
