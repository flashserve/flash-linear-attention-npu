# KDA RecoverSSM TensorList ATK

用例通过公开 Python 接口和 Stable-ABI 调用内部 Inner ACLNN。五组逐层缓存为 `conv`、`state`、`correction`、`normalized_key` 和 `decay`。所有输入均采用 ND 存储，卷积逻辑形状 `[P, C, W]` 同时支持 PCW（`W` 轴 `stride == 1`）与零拷贝 PWC（`C` 轴 `stride == 1`，例如物理 `[P, W, C]` 经 `transpose(1, 2)` 传入）。状态支持 FP32/BF16，卷积支持 FP16/BF16，校正量为 FP32，归一化 key 和 decay 为 BF16。K=V=128，HV 为 HK 的正整数倍。完整限制见[算子 API](../../../fla/ops/ascendc/kda/kda_recoverssm_commit_compact_fused/docs/api.md)。

[ATK executor](executor_kda_recoverssm_commit_compact_fused.py) 中的 `golden` 提供独立的 CPU 标杆。executor 根据用例名用固定 seed 构造请求计划和连续 PCW / 零拷贝 PWC 页池。确定性重复执行前恢复可写页。卷积按整数位模式返回，保留 NaN payload 和有符号零。

## 正式用例

| 清单 | 用例数 | 用途 |
| --- | ---: | --- |
| `atk_kda_recoverssm_commit_compact_fused.json` | 312 | 精度和 ACLNN 异常检查（252 条正向 + 60 条异常） |
| `atk_kda_recoverssm_commit_compact_fused_perf.json` | 8 | PCW 模型用例，覆盖普通提交和边界快照 |
| `atk_kda_recoverssm_commit_compact_fused_mss.json` | 12 | 确定性和 mssanitizer，覆盖两个 TilingKey |

### 精度用例 ID

252 条正向用例由 21 个场景、4 个 dtype 组合和 3 个固定 seed 组成。ID 为 `84 × seed序号 + 4 × 场景序号 + dtype序号`。seed 顺序为 1729、2718、8191。dtype 顺序为 (FP32, FP16)、(FP32, BF16)、(BF16, FP16)、(BF16, BF16)，分别表示 state 和 conv。

| 场景序号 | 首个 seed 的 ID | 覆盖 |
| ---: | --- | --- |
| 0 | 0–3 | 连续 PCW 普通提交、分组 head |
| 1 | 4–7 | 连续 PCW 的 17 token 双快照、跨槽重放、边界写回源块及 L=T 共享目标 |
| 2 | 8–11 | 连续 PCW 的 S=0，原位页逐位保持 |
| 3 | 12–15 | 连续页、单 head、单 token，覆盖独立边界、同址快照和普通提交 |
| 4–7 | 16–31 | 连续 PCW 的 8/9/16/17 token，覆盖 A5 和 A2 的输入槽边界 |
| 8 | 32–35 | 35 通道、长历史窗口的 PCW 分片和尾片 |
| 9 | 36–39 | 三个 value head，交替复用状态和系数槽 |
| 10 | 40–43 | 65 层，覆盖跨工作项调度与槽复用 |
| 11 | 44–47 | 单通道（C=1）连续 PCW 双快照，覆盖 2-AIV 卷积空分片保护 |
| 12 | 48–51 | 单层多 head + 64 通道短历史 PCW 双快照，覆盖 Bulk1D Gather 与小工作集按 head 切分 |
| 13 | 52–55 | `history_extra=0`（`F=1`）边界历史长度 PCW 双快照 |
| 14 | 56–59 | 35 通道长历史窗口普通提交（`T=12`，非对齐模式） |
| 15 | 60–63 | 高 GVA 比例（`HV=8, HK=1`）连续 PCW 双快照 |
| 16 | 64–67 | 长窗口多槽（`S=24`，3 槽跨批重放）连续 PCW 双快照 |
| 17 | 68–71 | 普通零拷贝 PWC（`C=32`，`transpose(1, 2)`），含原地 `dst==src` |
| 18 | 72–75 | 带通道/时间 padding 的零拷贝 PWC 对齐双快照，覆盖 `bnd==src` + `L=1`（`shift=0`）、原地多步 `dst==src` 与 padding 逐位保护 |
| 19 | 76–79 | 奇数通道（`C=35`）+ 通道 padding + 长历史（`F=65`）零拷贝 PWC 双快照，覆盖 2-AIV 非对齐分片 `DataCopyPad` 与 `DrainConv` ping-pong |
| 20 | 80–83 | 宽通道（`C=512`）零拷贝 PWC 对齐双快照，覆盖 32B 对齐 2D `DataCopy` 满带宽搬运路径 |

ID 252–311 检查生成的 ACLNN 接口及 host tiling 拒绝的输入。每类使用相同的三个 seed，在工作区查询阶段核对预期状态码。调用方需保证同组各层的 shape 和各维 stride 一致、存储格式为 ND、`conv` 满足 `stride[-1] == 1` 或 `stride[1] == 1`（其余输入尾轴 `stride[-1] == 1`）、可写视图内的元素互不重叠。

| ID | 场景 | ACLNN 状态 |
| --- | --- | ---: |
| 252–254 | 空 state 列表 | 161001 |
| 255–257 | conv 层数不一致 | 561002 |
| 258–260 | state 的 K 为 127 | 561002 |
| 261–263 | state_commit_lens 比 state_indices 短 1 | 561002 |
| 264–266 | state 跨层 dtype 不一致 | 561002 |
| 267–269 | normalized_key 使用 FP32 | 161002 |
| 270–272 | correction 使用 BF16 | 161002 |
| 273–275 | conv 使用 FP32 | 161002 |
| 276–278 | state 的秩为 3 | 561002 |
| 279–281 | HV 不是 HK 的整数倍 | 561002 |
| 282–284 | 对齐模式缺少边界向量 | 161001 |
| 285–287 | state_indices 的秩非法 | 561002 |
| 288–290 | state_commit_lens 使用 INT64 | 161002 |
| 291–293 | Verify 记录数 R 小于 B | 561002 |
| 294–296 | 卷积时间槽 W 小于 S | 561002 |
| 297–299 | state 尾轴 stride 为 2 | 561002 |
| 300–302 | correction 尾轴 stride 为 2 | 561002 |
| 303–305 | normalized_key 尾轴 stride 为 0 | 561002 |
| 306–308 | decay 尾轴 stride 为 0 | 561002 |
| 309–311 | conv 通道轴与时间轴 stride 均非 1 | 561002 |

### 性能用例 ID

模型维度为 D=128、B=16、HK=HV=6、S=8、K=V=128。普通提交和边界快照均以连续 PCW 进入算子，状态池分别有 16 和 32 个物理块，卷积 C=4、W=80。ID 0–3 是普通提交，ID 4–7 是边界快照；各组使用上面的四种 dtype 顺序。executor 使用 NumPy 固定种子 129 在 CPU 上生成输入，原始输入中有一个 decay 在不同 CPU 的 exp 实现下落在 BF16 舍入中点两侧，构造时保留原始 FP32 中点值。8 组 128 层输入均已与原文件逐位核对。

### TilingKey 与确定性、内存检测

MSS 清单的 ID 0–11 均为连续 PCW，依次为普通提交、边界快照、空缓存，每组 4 个 dtype 组合。S=0 时工作区为 0 字节，生成的 ACLNN 接口下发的内核在读取请求向量前返回。以下精度 ID 以首个 seed 为例。

| TilingKey | 选择条件 | 普通精度 ID | 边界精度 ID | MSS 非空用例 ID | 空缓存 MSS 用例 ID |
| --- | --- | --- | --- | --- | --- |
| 0 | FP32 state，A2/A3 或 A5 | 0、1 | 4、5 | 0、1、4、5 | 8、9 |
| 1 | BF16 state，A2/A3 或 A5 | 2、3 | 6、7 | 2、3、6、7 | 10、11 |

两种 TilingKey 都覆盖普通和边界重放。非空精度场景包含空请求和非负 sentinel。L1 核对已写状态快照，卷积位模式、未写状态块和存储填充逐位核对。异常用例通过公开入口触发 ACLNN 校验。

## 执行方法

加载对应目标的 CANN、OPP、Python 和 ATK 环境后，从仓库根目录运行。910B3 使用 `SOC=ascend910b`，950DT 使用 `SOC=ascend950`，`DEVICE` 为可见设备编号。

```bash
op=kda_recoverssm_commit_compact_fused
ATK_GM_INIT_MODE=on bash tests/atk/run_test_cpu.sh -op="$op" -soc="$SOC" -npu_device_id="$DEVICE" -scope=accuracy
for scope in performance determinism; do
    bash tests/atk/run_test_cpu.sh -op="$op" -soc="$SOC" -npu_device_id="$DEVICE" -scope="$scope"
done
```

mssanitizer 正式检查同时记录 ATK 用例结果和实际 kernel launch。可在算子测试目录执行：

```bash
cd "tests/atk/$op"
out="$(mktemp -d)"
mssanitizer --tool=memcheck --log-file "$out/scanner.log" -- \
    atk node --name npu_dut --backend npu --devices "$DEVICE" --output_path "$out" \
    task -c "atk_${op}_mss.json" -p "executor_$op.py" --task run -sp --mssanitizer -msl "$out/scanner.log"
```

从仓库根目录重建精度清单时，先让 ATK 用本算子的 YAML 和固定 seed 生成候选，再按场景冻结正式清单。冻结结果为 252 条正向和 60 条异常用例。

```bash
GEN_CASES_DTYPE_NUMBERS=126 GEN_CASES_EXTRA_NUMBERS=0 GEN_CASES_SEED=1729 \
    bash tests/atk/run_test_cpu.sh -op="$op" -scope=gen_cases
python3 "tests/atk/$op/gen_$op.py" \
    --freeze "tests/atk/$op/result/$op/json/all_$op.json"
```

## 自动生成 ACLNN 接口的验证记录

2026-12-14 在 910B3（CANN 9.3.0）和 950DT（CANN 9.2.1）使用相同的冻结输入，通过 Python 和 Stable-ABI 执行 8 组 PCW 模型用例。每台设备与 CPU 标杆比较 23,552 个状态快照，逐快照检查 MARE ≤ 5、MERE ≤ 1.5、RMSE ≤ 1.5。两台设备的卷积缓存和未更新页均逐位一致。

| 设备 | PCW 模型精度 | 最大 MARE | 最大 MERE | 最大 RMSE | 异常用例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 910B3 | 8/8 | 0 | 0 | 0 | 57/57 |
| 950DT | 8/8 | 0.009109 | 2.952e-7 | 3.115e-6 | 57/57 |

精度与异常清单的 SHA-256 为 `dd9c2df410bf8749efc4fc12f99a7e9ea71ea78885f5ca886f6d4b16ca61711b`。完整 memcheck 应核对 12 次融合内核的启动和完成记录，包括 4 条 S=0 用例，并检查扫描日志中的内存错误。

另外，ATK 的 252 个正向用例（含 204 个连续 PCW 与 48 个零拷贝 PWC 用例）与 60 个异常用例分别覆盖精度检查（`cv_fused_double_benchmark`）和 ACLNN 工作区查询错误码核对；msSanitizer 可直接扫描全部 12 次融合内核启动。

### PCW 性能

仅统计 ATK 生成的 `op_summary` 中每组 20 次融合 kernel 耗时，排除恢复输入的拷贝。表内依次为中位数（µs）、最大值（µs）和加速比。加速比按 GPU 基线除以 NPU 中位数计算。910B3 目标为 0.6×，950DT 目标为 1.2×。

| ID | GPU 基线（µs） | 910B3 中位数 / 最大值 / 加速比 | 950DT 中位数 / 最大值 / 加速比 |
| ---: | ---: | ---: | ---: |
| 0 | 815 | 1188.628 / 1202.356 / 0.686× | 481.535 / 490.881 / 1.692× |
| 1 | 812 | 1189.317 / 1196.436 / 0.683× | 482.336 / 485.315 / 1.683× |
| 2 | 703 | 971.543 / 976.323 / 0.724× | 348.290 / 350.763 / 2.018× |
| 3 | 702 | 977.163 / 978.603 / 0.718× | 348.135 / 349.864 / 2.016× |
| 4 | 1022 | 1555.413 / 1573.371 / 0.657× | 680.540 / 689.101 / 1.502× |
| 5 | 1022 | 1558.862 / 1567.432 / 0.656× | 679.031 / 691.572 / 1.505× |
| 6 | 989 | 1080.740 / 1083.930 / 0.915× | 429.240 / 432.872 / 2.304× |
| 7 | 990 | 1077.191 / 1080.650 / 0.919× | 429.004 / 433.722 / 2.308× |
