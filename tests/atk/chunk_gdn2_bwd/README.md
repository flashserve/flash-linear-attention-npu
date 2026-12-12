# GDN2 Chunk 反向验收

公开入口为 `fla_npu.ops.ascendc.npu_chunk_gdn2_bwd`。[接口和梯度顺序](../../../fla/ops/ascendc/gdn2/chunk_gdn2_bwd/docs/api.md)。以下命令在仓库根目录执行，设备号按实际环境填写。

## ATK 精度和确定性

```sh
bash tests/atk/run_test_cpu.sh -op chunk_gdn2_bwd -scope accuracy -soc ascend910_93 --npu_device_id 0
bash tests/atk/run_test_cpu.sh -op chunk_gdn2_bwd -scope determinism -soc ascend910_93 --npu_device_id 0
bash tests/atk/run_test_cpu.sh -op chunk_gdn2_bwd -scope mssanitizer -soc ascend910_93 --npu_device_id 0
```

精度集有 60 例。每组 20 例使用一个种子，依次为 43919、71633、97327。对每个 case ID，`(id // 2) % 10` 索引下表，偶数 ID 重算，奇数 ID 读取保存的 W、残差和状态。确定性和内存检测集使用 ID 0、3、4、7、8、11、12、15、16、19。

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

12 组输入分别执行保存与重算，共 24 例。两种路径均与独立的逐 token FP64 autograd 结果对比，并检查返回形状、dtype 和可选梯度。测试包括 FP16、BF16、FP32、混合 gate、Q/K 归一化、KV/VK 状态、空段和 NaN 存储尾部。成对的因果用例修改后半段输入，验证前缀输出和前缀 loss 的梯度。

`check_public_edges.py` 另测全空 packed 输入、非法参数、V=321/513 的非对齐尾块，以及真实前向输出在 PyTorch autograd 中同时接收 dO、dht 的情况。

## 原生内核对照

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

在 Ascend A3（ascend910_9382，CANN 9.0.0-beta.1，PyTorch 2.7.1，torch_npu 2.7.1.post6）实测，ATK 精度 60/60，确定性 10/10。前向训练缓存互操作 24/24，公开入口的 29 项非法输入检查和上述边界检查均通过。
