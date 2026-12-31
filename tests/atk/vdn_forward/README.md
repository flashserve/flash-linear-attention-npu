# VdnForward ATK 测试说明

本目录覆盖 Ascend 910B 和 910C 的视频线性注意力前向。[接口文档](../../../fla/ops/ascendc/vdn/vdn_forward/docs/api.md)说明输入布局和支持范围。

## CPU 标杆

`scripts/vdn_forward_cpu.py` 中的 `vdn_forward_golden` 与
`fla_npu.ops.ascendc.npu_vdn_forward` 使用相同的参数顺序和张量布局。CPU 标杆用帧均值投影计算衰减，
独立求解文本和视频线性方程组，按时间顺序递推前后向状态。短卷积保留空间输出及时间卷积各次乘加的 BF16 舍入。

ATK 直接生成张量。用例将窗口边界按 `non_param` 保存，executor 在初始化时将其解码为
INT64 [F,2]，并将 Q/K/V 整理成物理布局 [F,S,H,128] 对应的逻辑视图 [F,H,S,128]。
CPU 侧先将输入恢复至用例声明的 dtype。精度检查使用 `mixed_tolerance_bm`，视频更新权重和
文本门控权重的范围均为 [0.05,0.95]，其余各张量的取值范围见 JSON。

## 用例矩阵

`atk_vdn_forward.json` 含 8 组逻辑场景，每组依次使用种子 431、714、1593。

| 精度 ID | 场景 |
| --- | --- |
| 0–2 | 单 token，无文本和卷积 |
| 3–5 | 非整块尾帧，带文本，无卷积 |
| 6–8 | 跨块时间卷积，无文本 |
| 9–11、12–14、15–17 | 空间和时间卷积，S 分别为 405、810、1620 |
| 18–20 | 1×7793 多头大网格，向量空间卷积 |
| 21–23 | 文本长度 4097，长文本求逆修正 |

`atk_vdn_forward_perf.json` 采用帧均值宽度 5376，同时开启文本和短卷积。
ID 0–2、3–5、6–8、9–11 的 (F,H,L) 分别为 (85,7,3797)、(87,7,3799)、
(85,14,257)、(87,14,257)。各组依次使用 27×15、27×30、54×30 网格。

`atk_vdn_forward_mss.json` 的 0–3 覆盖唯一的头维度模板 `HEAD_DIM=128`，
依次检查无卷积、跨块卷积、带文本卷积、向量空间卷积。确定性检查也使用这组输入。

## 执行

按 [ATK 运行前准备](../README.md#运行前准备) 配置环境后，从仓库根目录执行。
精度测试需要 ATK 提供 `mixed_tolerance_bm` 比较器，本算子已在 ATK 26.9.8 验证。

```bash
bash tests/atk/run_test_cpu.sh -op=vdn_forward -scope=gen_cases
bash tests/atk/run_test_cpu.sh -op=vdn_forward -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=vdn_forward -npu_device_id=0 -scope=performance
bash tests/atk/run_test_cpu.sh -op=vdn_forward -npu_device_id=0 -scope=determinism
bash tests/atk/run_test_cpu.sh -op=vdn_forward -npu_device_id=0 -scope=mssanitizer
```

模型入口的回归额外检查投影输入的 32 种类型组合、非连续文本、偏移视图、可选参数缺项和输入边界。

```bash
python -m unittest discover -s tests/atk/vdn_forward -p test_reference.py
VDN_TEST_DEVICE=0 python -m unittest discover -s tests/atk/vdn_forward
```
