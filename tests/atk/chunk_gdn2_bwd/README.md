# GDN2 Chunk 反向验收

公开入口为 `fla_npu.ops.ascendc.npu_chunk_gdn2_bwd`。[接口和梯度顺序](../../../fla/ops/ascendc/gdn2/chunk_gdn2_bwd/docs/api.md)。以下命令在仓库根目录执行，设备号按实际环境填写。

## ATK 精度和确定性

A3 使用 `ascend910_93`。在 Ascend 950 上构建并安装对应包后，以下命令的 `-soc` 参数使用 `ascend950`。两种平台共用 CPU 标杆、训练缓存格式和容差。

```sh
bash tests/atk/run_test_cpu.sh -op chunk_gdn2_bwd -scope accuracy -soc ascend910_93 --npu_device_id 0
bash tests/atk/run_test_cpu.sh -op chunk_gdn2_bwd -scope determinism -soc ascend910_93 --npu_device_id 0
bash tests/atk/run_test_cpu.sh -op chunk_gdn2_bwd -scope mssanitizer -soc ascend910_93 --npu_device_id 0
```

精度集有 120 例。ID 0–59 的 chunk_size 为 32，ID 60–119 为 64。每种大小下每组 20 例使用一个种子，依次为 43919、71633、97327。对每个 case ID，`(id // 2) % 10` 索引下表，偶数 ID 重算，奇数 ID 读取保存的 W、残差和状态。确定性和内存检测集覆盖 TilingKey 0 的两种分块大小。32 使用 ID 0、3、4、7、8、11、12、15、16、19，64 使用相同 ID 加 60。

| 索引 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K/V | 32/32 | 64/64 | 128/128 | 256/256 | 48/32 | 32/48 | 128/64 | 64/128 | 64/32 | 128/256 |

ATK 通过公开 API 执行反向，按仓库的 `mixed_tolerance_bm` 对比各梯度。重算路径的 CPU 参考对逐 token 的 FP64 递推求导。保存路径的 CPU 参考在求导时使用与设备相同存储精度的前向缓存，包括舍入后的 BF16 值。

## 前向训练缓存互操作

第一条命令在装有 [#1540](https://github.com/flashserve/flash-linear-attention-npu/pull/1540) 前向 wheel 和对应 OPP 的环境中运行。后两条在装有本 PR 反向 wheel 和对应 OPP 的环境中运行。两个环境共享缓存目录。

```sh
python tests/atk/chunk_gdn2_bwd/scripts/check_training_caches.py export /tmp/gdn2-training-caches --device 0
python tests/atk/chunk_gdn2_bwd/scripts/check_training_caches.py check /tmp/gdn2-training-caches --device 0
python tests/atk/chunk_gdn2_bwd/scripts/check_public_edges.py /tmp/gdn2-training-caches --device 0
```

此处的前向缓存宽度为 64，导出和反向均显式传入 `chunk_size=64`。12 组输入分别执行保存与重算，共 24 例。两种路径均与独立的逐 token FP64 autograd 结果对比，并检查返回形状、dtype 和可选梯度。测试包括 FP16、BF16、FP32、混合 gate、Q/K 归一化、KV/VK 状态、空段和 NaN 存储尾部。成对的因果用例修改后半段输入，验证前缀输出和前缀 loss 的梯度。

`check_public_edges.py` 使用 CPU 生成的前向缓存，验证默认 32 与显式 64 的 dense、packed 跨块梯度以及保存和重算两条路径，并拒绝宽度不匹配的矩阵或块数错误的状态。另测单 token 下 dO 与 dht 同时回传（dense 及前 32 段为空的 packed 输入）、全空 packed 输入、非法参数、V=321/513 的非对齐尾块，以及真实前向输出在 PyTorch autograd 中同时接收 dO、dht 的情况。

## A3 真机验证

在 Ascend910_9382、CANN 9.0.0-beta.1、PyTorch 2.7.1、torch_npu 2.7.1.post6 环境下，从安装后的反向 wheel 调用公开入口。ATK 精度共通过 120/120 个不同用例。首次有 119 例通过，ID 45 在 ATK 初始化显存时遇到并行检测任务，分配失败。隔离运行后，原配置与种子的 ID 44–46 全部通过。确定性通过 20/20（每例循环 50 次）。默认 32 和显式 64 的跨块对照、33 项非法输入检查、全空与稀疏 packed、宽 V、autograd 以及 #1540 生成的 24 个 C=64 训练缓存用例均通过。

## A3 的 128 通道分块回归

```sh
python tests/atk/chunk_gdn2_bwd/scripts/check_tiled.py --device 0
python tests/atk/chunk_gdn2_bwd/scripts/check_native.py --device 0
```

独立随机生成擦除和写入门，在 3 种 dtype 和两种缓存模式下对照 CPU FP64 梯度。分别覆盖 32 和 64 行的整块、上三角 NaN、变长序列中的空段与尾块、饱和门值、直接 log 门和带归一化的 softplus 门。

`check_native.py` 另测 A3 的 BF16 专用路径，覆盖独立向量门、尾块、保存缓存、初末状态、跨窗口递推及重复执行的一致性。

两种缓存模式共通过 36 项通用分块对照、14 项 BF16 专用路径 FP64 对照和 24 项布局对照。布局用例额外重复三次并逐元素检查一致性。

## A3 同规格反向性能

在 Ascend910_9382 上测试 BF16、BSND、K=V=128、C=64，使用有界原始门、lower_bound=-5，不做 Q/K 归一化，不传初始状态及终态梯度。对照为仓库 `1358c20a` 的 `npu_chunk_kda_bwd`。同一进程共享 Q、K、V、dO、Akk、Aqk、原始门和门参数。将 KDA 的标量 beta 扩展到两路 GDN2 门，比较时将两路门梯度沿通道求和，七项可比梯度的最大相对 L2 误差为 0.004391。独立向量门另用 FP64 标杆验证。

目标是每项完整反向调用的中位耗时低于同轮 KDA。两轮各预热 5 次，再交替同步测量各 15 次。表中给出合并 30 次的中位数，单位为 ms。原 PR 列是同机 `3084e659` 的历史测量，仅用于观察优化幅度。编号按本表的 12 组输入和两种缓存模式排列，与 ATK 精度用例独立。

| 编号 | B×T×H | 模式 | 原 PR | GDN2 | KDA | GDN2 / KDA | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 00 | 1×128×8 | 重算 | 4.409 | 0.385 | 0.439 | 0.877 | 达标 |
| 01 | 1×128×8 | 保存 | 4.334 | 0.363 | 0.427 | 0.849 | 达标 |
| 02 | 1×1024×4 | 重算 | 29.400 | 0.545 | 0.696 | 0.782 | 达标 |
| 03 | 1×1024×4 | 保存 | 27.644 | 0.478 | 0.594 | 0.804 | 达标 |
| 04 | 1×1024×8 | 重算 | 30.106 | 0.684 | 0.834 | 0.820 | 达标 |
| 05 | 1×1024×8 | 保存 | 27.777 | 0.610 | 0.733 | 0.832 | 达标 |
| 06 | 1×4096×8 | 重算 | 119.243 | 1.451 | 1.890 | 0.768 | 达标 |
| 07 | 1×4096×8 | 保存 | 110.244 | 1.130 | 1.380 | 0.819 | 达标 |
| 08 | 1×8192×8 | 重算 | 239.883 | 2.622 | 3.376 | 0.777 | 达标 |
| 09 | 1×8192×8 | 保存 | 219.151 | 1.899 | 2.342 | 0.811 | 达标 |
| 10 | 1×4096×32 | 重算 | 242.864 | 3.408 | 3.665 | 0.930 | 达标 |
| 11 | 1×4096×32 | 保存 | 219.390 | 2.600 | 2.829 | 0.919 | 达标 |
| 12 | 8×4096×2 | 重算 | 125.238 | 2.121 | 2.572 | 0.825 | 达标 |
| 13 | 8×4096×2 | 保存 | 114.244 | 1.651 | 1.958 | 0.843 | 达标 |
| 14 | 1×5000×8 | 重算 | 145.880 | 1.743 | 2.251 | 0.774 | 达标 |
| 15 | 1×5000×8 | 保存 | 134.290 | 1.367 | 1.619 | 0.845 | 达标 |
| 16 | 21×195×32 | 重算 | 178.408 | 3.566 | 3.873 | 0.921 | 达标 |
| 17 | 21×195×32 | 保存 | 159.047 | 3.003 | 3.202 | 0.938 | 达标 |
| 18 | 64×1024×8 | 重算 | 682.277 | 10.978 | 12.564 | 0.874 | 达标 |
| 19 | 64×1024×8 | 保存 | 621.422 | 8.849 | 9.963 | 0.888 | 达标 |
| 20 | 32×2048×16 | 重算 | 1371.199 | 21.695 | 24.759 | 0.876 | 达标 |
| 21 | 32×2048×16 | 保存 | 1243.574 | 17.320 | 19.628 | 0.882 | 达标 |
| 22 | 1×32768×32 | 重算 | 1925.315 | 24.440 | 26.427 | 0.925 | 达标 |
| 23 | 1×32768×32 | 保存 | 1754.566 | 18.863 | 19.767 | 0.954 | 达标 |

本轮 24/24。逐项耗时比取几何平均，重算为 0.844，保存为 0.864，全部为 0.854。此次候选通过保存路径保留 FP32 反向历史，重算路径继续使用 BF16 原生布局，整体性能更接近 KDA。另用 msprof 独立采样，每项取 5 次中位数。此前候选的设备任务总时长和主计算核时长分别为 KDA 的 0.785 和 0.837，论文候选尚未重新采样 msprof。

主要改动包括在 L0C 中累加状态梯度乘积，按核组展开保存的残差和初态，以及让先完成状态反传的核组提前计算局部梯度。本轮按论文的 checkpoint 和 precision trade-off，在保存反向路径保留 FP32 历史，重算路径继续使用 BF16 原生布局，避免保存模式明显领先 KDA。这些性能数据只覆盖上表的 A3 配置。默认 C=32、其他类型和 950 的功能验证另列。

## A3 原生内核对照

`scripts/check_backward.py` 生成 38 组原生输入和 FP64 autograd 梯度。构建 [A3 直调程序](../../../experimental/gdn2_bwd_prototype/README.md) 后，将 `GDN2_DIRECT` 设为其可执行文件路径。两种调度使用同一份输入。

```sh
python tests/atk/chunk_gdn2_bwd/scripts/check_backward.py /tmp/gdn2-native-inputs
for strategy in phase seq; do
  for input in /tmp/gdn2-native-inputs/case*/; do
    "$GDN2_DIRECT" "$input" "/tmp/gdn2-$strategy/$(basename "$input")" --device 0 --clusters 2 --strategy "$strategy" || exit 1
  done
  python tests/atk/chunk_gdn2_bwd/scripts/check_backward.py /tmp/gdn2-native-inputs --results "/tmp/gdn2-$strategy" || exit 1
done
```

全部原生梯度逐元素比较。绝对容差为 3e-4，相对容差对 FP32、FP16、BF16 分别为 0.012、0.015、0.025。用例覆盖单 token、chunk 前后一位、跨 chunk、零衰减、饱和以及 -1000 reset。

上述独立直调程序沿用 C=64 的原生输入格式。两种分块的验收使用注册算子和 ATK 用例。

## Ascend 950 验证

在 CANN 9.0.0 环境构建注册算子并安装 .run 包。使用独立安装的 A5 wheel 验证公开入口。

```sh
bash build.sh --pkg --ops=chunk_gdn2_bwd --soc=ascend950 --vendor_name=fla_npu -p "$ASCEND_HOME_PATH" -j4
bash tests/atk/run_test_cpu.sh -op chunk_gdn2_bwd -scope accuracy -soc ascend950 --npu_device_id 0
```

在已安装 wheel 和匹配 OPP 的环境中，以下命令可单独复现公开接口的单 token 和参数校验回归。

```sh
cd tests/atk/chunk_gdn2_bwd/scripts
python - <<'PY'
import torch
import torch_npu
from check_public_edges import check_chunk_boundaries, check_rejections, check_single_token
from fla_npu.ops.ascendc import npu_chunk_gdn2_bwd

torch.npu.set_device(0)
check_single_token(npu_chunk_gdn2_bwd)
check_single_token(npu_chunk_gdn2_bwd, packed=True)
check_chunk_boundaries(npu_chunk_gdn2_bwd)
assert check_rejections(npu_chunk_gdn2_bwd) == 33
torch.npu.synchronize()
PY
```

CANN 9.0.0 的 Ascend 950 功能仿真中，ACLNN 通过 8/8 例，共 60/60 个梯度张量。覆盖 FP32 dense、BF16 packed、C=32/64、保存与重算。C=32 的 dense 用例包含 33 个 token，分别验证第一个完整块和第二个尾块。已安装的 wheel 通过默认 32、显式 32、显式 64 及 33 项非法输入检查。真机在设备初始化阶段报错，尚未完成新接口的真机精度、确定性和内存检测。

### 固定 C=64 时的历史结果

以下结果来自引入分块参数之前的版本。CANN 950 功能仿真共对照 40 个 ACLNN 用例，306 个有效梯度张量全部通过。以 FP64 标杆舍入到输出 dtype 后的值为参考，绝对容差为 4e-4，BF16 输入的相对容差为 0.03，其余为 0.012。

- 通过 ACLNN 对照 FP64 逐 token 递推梯度。10 组 K/V 各测保存与重算，20/20 通过。按上表索引从 `inputs(i)` 取第一批、第一头，T=3，reset 用例 T=5。Packed 边界为 `[0, 0, 1, T, T]`，覆盖空段与非空段共存时的核间同步。
- 重复执行每组 K/V 的一个用例，10 组共 79 个有效梯度张量逐字节一致。
- 使用 #1540 在 A3 上导出的前向缓存验证 FP32 dense 和 BF16 packed 的前三个有效 token。ACLNN 和已安装 wheel 的公开入口均通过保存与重算共 4 例。另用完整的 FP32 缓存（B=2、T=70、H=1、K=V=32）验证跨 chunk 反传，保存与重算 2/2 通过。
- 在 K=32、V=48 下补测 6 例 raw gate 饱和（±80），包括三头、FP16、BF16、FP32、仅终态 loss 和有界门。另测 34 段与 38 段 packed，分别只有两个有效 token，覆盖核组复用与空段传递。两种缓存模式共 10/10 通过。
- 使用 `inputs(10)` 与 `inputs(11)` 及对应前向缓存验证因果性。两组输入均为 T=70、H=2，后 35 个位置的 dO 为零。改变后半段输入，保存与重算共 4/4 通过。六个主梯度的前缀和 dh0 的最大差值均为零，后缀梯度全零。
- 从已安装的 wheel 执行 dense 和 34 段 packed 的单 token 测试，各自对照七个梯度，另有 29 项非法输入检查通过。

Ascend950PR 真机已完成 24 个训练用例的 ACLNN 工作区查询。设备报告 AIV 故障，系统乘法和本算子的流同步均超时（507046）。真机精度、确定性和内存检测待健康设备复验。
