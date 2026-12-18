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

在 Ascend910_9382、CANN 9.0.0-beta.1、PyTorch 2.7.1、torch_npu 2.7.1.post6 环境下，从安装后的反向 wheel 调用公开入口。ATK 精度通过 120/120，确定性通过 20/20（每例循环 50 次）。默认 32 和显式 64 的跨块对照、33 项非法输入检查、全空与稀疏 packed、宽 V、autograd 以及 #1540 生成的 24 个 C=64 训练缓存用例均通过。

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
