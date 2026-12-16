# MegaRecurrentKda ATK 验收指南（模型白名单交付版）

本目录提供面向 Ascend 950DT（`arch35`）锁定的模型支持白名单的 ATK 精度、边界、并发、越界拦截与性能验收用例。

## 锁定覆盖规格

- **几何维度**：`H = 7168`、`N ∈ {6, 12, 96}`、`D = 128`、`conv_kernel_width = 4`、`1 <= T <= 384`
- **数据类型与布局**：`BF16` 与 `MXFP8`（`qkv_scale_alg ∈ {0, 1}`），覆盖 `BSH`、`TH`、`INT32/INT64` `cu_seqlens`、跨 64 行 DCP 分块及含 `L_i = 0` 空序列槽位（含 `B > T`）
- **双层拦截**：越界形状（`N ∉ {6,12,96}`、`T > 384`、`H ≠ 7168`、`D ≠ 128`、`W_conv ≠ 4`）在 Python 与 Host C++ 层直接报错拦截（0 次非法 AICore launch）

## 快速运行命令

在安装目标 `fla_npu` 运行包后，于仓库根目录执行：

```bash
# ATK 精度与多流验收（Ascend 950）
bash tests/atk/run_test_cpu.sh -op=mega_recurrent_kda -soc=ascend950 -npu_device_id=6 -scope=accuracy

# Pytest 全量模型交付验收（MXFP8 / 元数据 / 多流 / 边界 / 非法输入拦截）
python -m pytest -v tests/atk/mega_recurrent_kda/test_mxfp8.py \
    tests/atk/mega_recurrent_kda/test_device_metadata.py \
    tests/atk/mega_recurrent_kda/test_multistream.py \
    tests/atk/mega_recurrent_kda/test_precision_boundaries.py \
    tests/atk/mega_recurrent_kda/test_invalid_inputs.py
```

## ATK 用例文件清单

| 文件 | 覆盖范围 |
| :--- | :--- |
| `atk_mega_recurrent_kda.json` | 9 组 `BF16` 模型用例：`N ∈ {6, 12, 96}`、`BSH/TH`、`shared/per_head/flat` 卷积布局、物理槽间隙（`slot_gaps`）、跨 64 行 DCP 及 `L_i = 0` 空槽（`B > T`） |
| `atk_mega_recurrent_kda_mxfp8.json` | 4 组 `MXFP8` 模型用例：`N = 6` (`BSH`、`DCP [32,64,32]`)、`N = 12` (`TH` `qkv_scale_alg=1`)、`N = 96` (`TH` `T=32`) |
| `atk_mega_recurrent_kda_mss.json` | 3 组多流/跨块模型用例（`N = 6 / 12 / 96`） |
| `atk_mega_recurrent_kda_perf.json` | 6 组模型性能基准：`n6_t32_s4`、`n12_t32_s4`、`n96_t32_s4`、`n96_t32_s1`、`dcp_n6_32_64_32`、`dcp_n96_192_192` |
| `test_mxfp8.py` | MXFP8 投影/五项输出标杆对照、`T=384` 跨分块确定性、subnormal/`scale=0` 及非法 MX 输入校验 |
| `test_device_metadata.py` | 设备 `metadata` 生成与 `T01/T02` 消费者等价性校验（`N ∈ {6, 12, 96}`） |
| `test_multistream.py` | 双独立 NPU Stream 与 `NPUGraph` 重放并发回归（`BF16` & `MXFP8`，`H=7168, N=6`） |
| `test_precision_boundaries.py` | 跨行 decay、跨块历史交接、变长长短序列共存与 `L_i = 0` 空槽零污染校验 |
| `test_invalid_inputs.py` | 状态索引/前缀/标量非法参数保护及模型白名单越界硬拦截校验 |
