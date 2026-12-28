# KDA RecoverSSM TensorList ATK

用例通过公开 Python 接口和 Stable-ABI 调用 ACLNN。五组逐层缓存为 `conv`、`state`、`correction`、`normalized_key` 和 `decay`。各组内的 shape、dtype 和元素 stride 跨层一致。state、correction、normalized_key、decay 的尾轴 stride 必须为 1，外层可带行间填充。所有缓存以 ND 存储，卷积的 PCW/PWC 通过 stride 表达。状态支持 FP32/BF16，卷积支持 FP16/BF16，校正量为 FP32，归一化 key 和 decay 为 BF16。K=V=128，HV 为 HK 的正整数倍。完整限制见[算子 API](../../../fla/ops/ascendc/kda/kda_recoverssm_commit_compact_fused/docs/api.md)。

[ATK executor](executor_kda_recoverssm_commit_compact_fused.py) 中的 `golden` 提供独立的 CPU 标杆。executor 根据用例名用固定 seed 构造请求计划、页池和带 stride 的视图。确定性重复执行前恢复可写页。卷积按整数位模式返回，保留 NaN payload 和有符号零。

## 正式用例

| 清单 | 用例数 | 用途 |
| --- | ---: | --- |
| `atk_kda_recoverssm_commit_compact_fused.json` | 249 | 精度和 ACLNN 异常检查 |
| `atk_kda_recoverssm_commit_compact_fused_perf.json` | 8 | PCW 模型用例，覆盖普通提交和边界快照 |
| `atk_kda_recoverssm_commit_compact_fused_mss.json` | 24 | 确定性和 mssanitizer，覆盖两个 TilingKey |

### 精度用例 ID

192 条正向用例由 16 个场景、4 个 dtype 组合和 3 个固定 seed 组成。ID 为 `64 × seed序号 + 4 × 场景序号 + dtype序号`。seed 顺序为 1729、2718、8191。dtype 顺序为 (FP32, FP16)、(FP32, BF16)、(BF16, FP16)、(BF16, BF16)，分别表示 state 和 conv。

| 场景序号 | 首个 seed 的 ID | 覆盖 |
| ---: | --- | --- |
| 0–1 | 0–7 | PCW/PWC 普通提交、分组 head、非连续页和请求向量 |
| 2–3 | 8–15 | PCW/PWC 的 17 token 双快照、跨槽重放、边界写回源块及 L=T 共享目标 |
| 4–5 | 16–23 | PCW/PWC 的 S=0，原位页逐位保持 |
| 6 | 24–27 | 连续页、单 head、单 token，覆盖独立边界、同址快照和普通提交 |
| 7–10 | 28–43 | 连续 PCW 的 8/9/16/17 token，覆盖 A5 和 A2 的输入槽边界 |
| 11 | 44–47 | 紧密 PWC 双快照 |
| 12–13 | 48–55 | 35 通道、长历史窗口的 PCW/PWC 分片和尾片 |
| 14 | 56–59 | 三个 value head，交替复用状态和系数槽 |
| 15 | 60–63 | 65 层，覆盖跨工作项调度与槽复用 |

ID 192–248 检查生成的 ACLNN 接口及 host tiling 拒绝的输入。每类使用相同的三个 seed，在工作区查询阶段核对预期状态码。调用方需保证同组各层的 shape 和 stride 一致、存储格式为 ND、可写视图内的元素互不重叠。

| ID | 场景 | ACLNN 状态 |
| --- | --- | ---: |
| 192–194 | 空 state 列表 | 161001 |
| 195–197 | conv 层数不一致 | 561002 |
| 198–200 | state 的 K 为 127 | 561002 |
| 201–203 | state_commit_lens 比 state_indices 短 1 | 561002 |
| 204–206 | state 跨层 dtype 不一致 | 561002 |
| 207–209 | normalized_key 使用 FP32 | 161002 |
| 210–212 | correction 使用 BF16 | 161002 |
| 213–215 | conv 使用 FP32 | 161002 |
| 216–218 | state 的秩为 3 | 561002 |
| 219–221 | HV 不是 HK 的整数倍 | 561002 |
| 222–224 | 对齐模式缺少边界向量 | 161001 |
| 225–227 | state_indices 的秩非法 | 561002 |
| 228–230 | state_commit_lens 使用 INT64 | 161002 |
| 231–233 | Verify 记录数 R 小于 B | 561002 |
| 234–236 | 卷积时间槽 W 小于 S | 561002 |
| 237–239 | state 尾轴 stride 为 2 | 561002 |
| 240–242 | correction 尾轴 stride 为 2 | 561002 |
| 243–245 | normalized_key 尾轴 stride 为 0 | 561002 |
| 246–248 | decay 尾轴 stride 为 0 | 561002 |

### 性能用例 ID

模型维度为 D=128、B=16、HK=HV=6、S=8、K=V=128。普通提交和边界快照均以 PCW 进入算子，状态池分别有 16 和 32 个物理块，卷积 C=4、W=80。ID 0–3 是普通提交，ID 4–7 是边界快照；各组使用上面的四种 dtype 顺序。executor 使用 NumPy 固定种子 129 在 CPU 上生成输入，边界用例在构造时将 PWC 卷积池转为 PCW。原始输入中有一个 decay 在不同 CPU 的 exp 实现下落在 BF16 舍入中点两侧，构造时保留原始 FP32 中点值。8 组 128 层输入均已与原文件逐位核对。

### TilingKey 与确定性、内存检测

MSS 清单的 ID 0–11 使用 PCW，12–23 使用 PWC。每种布局依次为普通提交、边界快照、空缓存，每组 4 个 dtype 组合。S=0 时工作区为 0 字节，生成的 ACLNN 接口下发的内核在读取请求向量前返回。以下精度 ID 以首个 seed 为例。

| TilingKey | 选择条件 | 普通精度 ID | 边界精度 ID | MSS 非空用例 ID | 空缓存 MSS 用例 ID |
| --- | --- | --- | --- | --- | --- |
| 0 | FP32 state，A2/A3 或 A5 | 0、1、4、5 | 8、9、12、13 | 0、1、4、5、12、13、16、17 | 8、9、20、21 |
| 1 | BF16 state，A2/A3 或 A5 | 2、3、6、7 | 10、11、14、15 | 2、3、6、7、14、15、18、19 | 10、11、22、23 |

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

从仓库根目录重建精度清单时，先让 ATK 用本算子的 YAML 和固定 seed 生成候选，再按场景冻结正式清单。冻结结果为 192 条正向和 57 条异常用例。

```bash
GEN_CASES_DTYPE_NUMBERS=100 GEN_CASES_EXTRA_NUMBERS=0 GEN_CASES_SEED=1729 \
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

精度与异常清单的 SHA-256 为 `9a44394621b3482aa3144ce9782ffe326763ecdc31eaf9770fe927039fe888f0`。完整 memcheck 应核对 24 次融合内核的启动和完成记录，包括 8 条 S=0 用例，并检查扫描日志中的内存错误。

另外，ATK 的 192 个正向用例在两台设备上都通过了 CPU 精度检查。57 个异常用例通过相同的 executor 调用实际算子并检查查询错误码，950DT 另通过了这 57 个用例的 ATK 运行。

910B3（CANN 9.3.0）与 950DT 分别完成 24 次融合内核内存扫描，均无内存错误。910B3 在登记非连续视图时按逻辑元素数计算字节数，部分有效行超出这个范围。ATK 仅在 910B 内存扫描期间同步输入拷贝，并通过 msSanitizer 的手动上报接口补登记超出原范围的有效字节段。登记时跳过行间填充，内核执行完成后释放登记。生产调用和性能测试均不执行这段逻辑。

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
