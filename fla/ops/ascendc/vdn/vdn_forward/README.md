# VDN 视频线性注意力大融合

`fla_npu.ops.vdn.vdn_forward_from_features` 在 Ascend 910B 上一次发射 `VdnForward`，由多个 AIC 和 AIV 协同计算。调用方提供投影后的视频 Q/K/V、视频 beta、窗口边界、逐帧均值和衰减投影参数，可选提供已投影的文本 K/V 和 sigmoid 后的文本 beta。

算子内部计算逐帧衰减 α 和文本初态，完成可选的 K/V 短卷积、SiLU、Q/K L2 归一化、FP32 Newton–Schulz 求逆、双向扫描，以及窗口外状态的合并与读出。返回单个 BF16 张量 `[F,H,S,128]`。模型侧负责局部窗口注意力、后续 RMSNorm、门控和输出投影。

## 调用

```python
import torch
import torch_npu
from fla_npu.ops.vdn import vdn_forward_from_features

torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
with torch.inference_mode():
    # q_packed、k_packed、v_packed 各为连续的 BF16 [F,S,H,128]。
    q = q_packed.transpose(1, 2)
    k = k_packed.transpose(1, 2)
    v = v_packed.transpose(1, 2)
    output = vdn_forward_from_features(
        q, k, v, beta, bounds,
        frame_mean=frame_mean, down_weight=down_weight, up_weight=up_weight,
        dt_bias=dt_bias, a_log=a_log,
        text_k=text_k, text_v=text_v, text_beta=text_beta,
        short_conv={"k": (k_spatial, k_temporal), "v": (v_spatial, v_temporal)},
        frame_size=(height, width),
    )
```

前五项之后的参数均为关键字参数。省略 `text_k`、`text_v` 和 `text_beta` 即可使用零初态。省略 `short_conv` 和 `frame_size` 即可关闭短卷积。

## 输入约束

F 为帧数，H 为本卡头数，S 为每帧 token 数，W 为帧均值宽度，L 为文本长度。支持 1 ≤ F ≤ 1024、1 ≤ H ≤ 64、S ≥ 1、1 ≤ W ≤ 65536、0 ≤ L ≤ 65536。每头 128 维。视频分块及卷积的相邻帧必须满足 32 位索引范围，整次调用还受可用设备内存限制。

| 输入 | 要求 |
| --- | --- |
| q、k、v | BF16 [F,H,S,128]，物理连续布局为 [F,S,H,128]，用 `transpose(1, 2)` 取得视图 |
| beta | 连续 BF16 [F,H,S] |
| bounds | CPU int64 [F,2]，每行是读出时排除的闭区间，满足 0 ≤ lo ≤ 当前帧 ≤ hi < F |
| frame_mean、down_weight、up_weight、dt_bias、a_log | 连续 FP32 或 BF16，依次为 [F,W]、[128,W]、[H×128,128]、H×128 个元素、[H] |
| text_k、text_v、text_beta | 三项一起传入或一起省略。BF16 K/V 为 [L,H,128]，最后一维连续。经过 sigmoid 的 beta 为 [L,H] 或 [L,H,1]。省略或 L=0 时使用零初态 |
| short_conv、frame_size | 可一起省略。启用时同时给出 K/V 的连续 BF16 空间权重 [H×128,1,5,5] 和时间权重 [H×128,5]，按 (高,宽) 传入帧尺寸。只要传入 frame_size，就要求两维均为正整数且高×宽=S |
| `frame_tile=None` | 每个帧块的帧数上限，手动指定时为正的 2 次幂。默认自动选择，支持非整块尾帧 |
| `value_first=False` | 兼容参数，取值不影响计算和输出布局 |

除 bounds 外，输入位于同一张 NPU 卡，使用基础格式。视频张量、卷积权重、帧均值、投影权重、dt_bias 和文本 K/V 的起始地址须 32 字节对齐。文本视图的有效跨度须能用有符号 32 位元素索引表示。需要推理或 no_grad 模式，关闭矩阵乘与卷积的 HF32，支持 PyTorch 确定性开关的两种状态。接受 20 AIC / 40 AIV 和 24 AIC / 48 AIV 两种配置，暂不支持流捕获。输入超出支持范围时显式报错。

## 单次发射与多核调度

- 所有规格共用 `op_kernel/vdn_forward.cpp` 中的动态实现。帧块大小按单个 BF16 特征缓冲区 512 MiB 和单个 FP32 矩阵缓冲区 128 MiB 的目标预算、索引上限及可选的 frame_tile 上限共同决定。分块后均分帧，卷积按需向两侧各多读两帧，递推状态和输出按完整视频保存。
- 启用短卷积时，S ≤ 7792 使用 Cube 空间卷积。每组处理 16 个通道，按 4 组分配通道，其余并行度用于帧，20 核和 24 核分别形成 5×4 和 6×4 的划分。更大的网格由 AIV 按行分块处理。两条路径都在同一个 kernel 内完成。
- 帧均值投影和 Gram 矩阵乘按数据类型、矩阵形状和核数划分任务。一个输出块的 K 维由同一个核完成 FP32 累加。长文本按工作区容量分组处理各个头。
- 视频 Newton 缩放使用 S × 33/32 的谱界。S 大于 1024 时保留 FP32 残差修正。分块和累加顺序可能影响 BF16 输出末位。两种 PyTorch 确定性设置使用相同的计算路径。

## 设备实现与构建

Python 入口整理窗口边界和可选参数，调用 `fla_npu.ops.ascendc.npu_vdn_forward`。Stable ABI 通过 [aclnnVdnForward](docs/aclnnVdnForward.md) 查询工作区大小并提交计算。Q/K/V 和投影文本保留输入视图的步长和存储偏移。

`op_host/vdn_forward_tiling.cpp` 读取实际核数和输入布局，计算帧块、读出分块、Newton 迭代参数和工作区偏移。`op_kernel/vdn_forward_tiling_data.h` 定义两侧共享的参数。各段工作区按 512 字节对齐，使 128 列 FP32 矩阵的每行都对齐到 512 字节。使用 64 位字节偏移定位各段，块内元素偏移须能用有符号 32 位表示。

`op_kernel/vdn_forward.cpp` 是唯一的设备入口。启用 Cube 空间卷积时，AIV 分工生成 gather 索引，复用首个特征块前的核间同步。五个衰减投影输入各自可以是 BF16 或 FP32。OPP 为 32 种类型组合注册二进制，所有组合共用同一份动态实现。

| 头文件 | 职责 |
| --- | --- |
| `vdn_forward_prelude.h` | 计算逐帧衰减 α 和可选的文本初态 |
| `vdn_forward_features.h` | 调度视频分块、卷积及 Q/K/V 预处理 |
| `vdn_forward_cube_conv.h` | 在 Cube 上做 5×5 空间卷积。每核复用滤波器，输入平面、感受野分块和累加结果均使用双缓冲 |
| `vdn_forward_vector_conv.h` | 在 AIV 上分块处理大网格空间卷积 |
| `vdn_forward_vector.h` | 完成五点时间卷积、SiLU、Q/K 归一化及 V 加权，时间卷积各次乘加保留 BF16 舍入 |
| `vdn_forward_math.h` | 使用 CATLASS 的数据搬运和矩阵乘原语实现投影、Gram 及状态矩阵运算 |
| `vdn_forward_newton.h` | 对 Gram 矩阵做对称化、加单位阵、初始化及 Newton–Schulz 迭代 |
| `vdn_forward_scan.h` | 构造帧间转移并双向扫描状态 |
| `vdn_forward_readout.h` | 根据窗口边界合并状态并写出 BF16 结果 |

构建需要 Ascend C 编译器、PTO 头文件和 CATLASS。按仓库的算子筛选方式将 VDN 编入 OPP 和 wheel。

```sh
FLA_NPU_SOC=ascend910b FLA_NPU_OPS=vdn_forward python scripts/build_wheel.py
```

设备验证环境为 Ascend 910B3（20 AIC / 40 AIV）和 CANN 9.2.1。24 AIC / 48 AIV 仅做了主机侧分块验证。

## 精度验证与性能测试

测试从帧均值、α 投影权重和可选的已投影文本 K/V、beta 调用 `vdn_forward_from_features`。CPU 标杆计算 α，独立求解文本和视频线性方程组，并复现 K/V 空间与时间卷积的 BF16 舍入。设备用例通过同一动态入口覆盖每帧 405、810、1620 个 token 及邻近网格，还包括尾帧、长文本、非连续文本视图和 PyTorch 的两种确定性设置。

在仓库根目录运行以下命令。第一条仅检查 CPU 标杆，第二条在安装了 910B wheel 的环境中执行完整测试。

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
