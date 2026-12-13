# KDA RecoverSSM TensorList ATK

用例通过公开 Python 接口和 Stable-ABI 调用 ACLNN。五组逐层缓存为 `conv`、`state`、`correction`、`normalized_key` 和 `decay`。各组内的 shape、dtype 和元素 stride 跨层一致。state、correction、normalized_key、decay 的尾轴 stride 必须为 1，外层可带行间填充。所有缓存以 ND 存储，卷积的 PCW/PWC 通过 stride 表达。状态支持 FP32/BF16，卷积支持 FP16/BF16，校正量为 FP32，归一化 key 和 decay 为 BF16。K=V=128，HV 为 HK 的正整数倍。完整限制见[算子 API](../../../fla/ops/ascendc/kda/kda_recoverssm_commit_compact_fused/docs/api.md)。

[reference.py](reference.py) 是与 CANNBot 直调验证共用的 CPU 标杆。executor 根据用例名用固定 seed 构造请求计划、页池和带 stride 的视图。确定性重复执行前恢复可写页。卷积按整数位模式返回，保留 NaN payload 和有符号零。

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

ID 192–248 覆盖下列 ACLNN 异常。每类使用相同的三个 seed，并核对预期状态码。

| ID | 场景 | ACLNN 状态 |
| --- | --- | ---: |
| 192–194 | 空 state 列表 | 161001 |
| 195–197 | conv 层数不一致 | 161002 |
| 198–200 | state 跨层 shape 不一致 | 161002 |
| 201–203 | state 跨层 stride 不一致 | 161002 |
| 204–206 | state 跨层 dtype 不一致 | 161002 |
| 207–209 | normalized_key 使用 FP32 | 161002 |
| 210–212 | correction 使用 BF16 | 161002 |
| 213–215 | state 使用 NCHW 存储格式 | 161002 |
| 216–218 | state 可写元素重叠 | 161002 |
| 219–221 | HV 不是 HK 的整数倍 | 161002 |
| 222–224 | 对齐模式缺少边界向量 | 161001 |
| 225–227 | state_indices 的秩非法 | 161002 |
| 228–230 | commit_lens 使用 INT64 | 161002 |
| 231–233 | Verify 记录数 R 小于 B | 161002 |
| 234–236 | 卷积时间槽 W 小于 S | 161002 |
| 237–239 | state 尾轴 stride 为 2 | 161002 |
| 240–242 | correction 尾轴 stride 为 2 | 161002 |
| 243–245 | normalized_key 尾轴 stride 为 0 | 161002 |
| 246–248 | decay 尾轴 stride 为 0 | 161002 |

### 性能用例 ID

模型维度为 D=128、B=16、HK=HV=6、S=8、K=V=128。普通提交和边界快照均以 PCW 进入算子，状态池分别有 16 和 32 个物理块，卷积 C=4、W=80。ID 0–3 是普通提交，ID 4–7 是边界快照；各组使用上面的四种 dtype 顺序。executor 从 `benchmark_inputs/` 读取两份固定输入和两份预计算 decay，并核对 SHA-256。边界用例在构造时将冻结的 PWC 卷积池转为 PCW。

### TilingKey 与确定性、内存检测

MSS 清单的 ID 0–11 使用 PCW，12–23 使用 PWC。每种布局依次为普通提交、边界快照、空缓存，每组 4 个 dtype 组合。S=0 由 ACLNN 返回空执行器。以下精度 ID 以首个 seed 为例。

| TilingKey | 选择条件 | 普通精度 ID | 边界精度 ID | MSS 非空用例 ID | 实际选择证据 |
| --- | --- | --- | --- | --- | --- |
| 0 | FP32 state，A2/A3 或 A5 | 0、1、4、5 | 8、9、12、13 | 0、1、4、5、12、13、16、17 | 910B3 和 950DT 的 ND 版本 memcheck 各确认 8 次此模板 launch |
| 1 | BF16 state，A2/A3 或 A5 | 2、3、6、7 | 10、11、14、15 | 2、3、6、7、14、15、18、19 | 910B3 和 950DT 的 ND 版本 memcheck 各确认 8 次此模板 launch |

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

## 验收记录

2026-12-13 在 910B3 和 950DT 上通过 Stable-ABI 调用本次构建的 ACLNN 算子。两台设备使用同一份精度清单，SHA-256 为 `a8e68f7b38db9918bb83ed967ee38bd86cf9b976cb2bb44ba4690026346440ef`。ATK 26.9.8 使用已修补的 GM 初始化，按当前设备的 HBM 字节预算换算 FP32 元素数并填充 NaN。

| 设备 | CANN | 精度与异常 | GM 初始化 | 性能 | 确定性（50 次） | memcheck |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 910B3 | 9.3.0 | 249/249 | 249/249 | 8/8 | 24/24 | 24/24 |
| 950DT | 9.2.1 | 249/249 | 249/249 | 8/8 | 24/24 | 24/24 |

每台设备的 memcheck 日志均确认 16 次融合 kernel 启动和完成，未检测到错误。其余 8 条 S=0 用例使用 ACLNN 空执行器。

### PCW 性能

每组取 ATK 生成的 op_summary 中 20 次融合 kernel 耗时的中位数，排除恢复输入的拷贝。950DT 的 ID 7 首次采集缺少 op_summary，下表使用同一构建和输入的单项补测结果。加速比为 GPU 耗时除以 NPU 耗时，目标为 910B3 ≥0.6×、950DT ≥1.2×。

| ID | GPU 基线（µs） | 910B3（µs / 加速比） | 950DT（µs / 加速比） |
| ---: | ---: | ---: | ---: |
| 0 | 815 | 1194.667 / 0.682× | 521.536 / 1.563× |
| 1 | 812 | 1189.778 / 0.682× | 522.091 / 1.555× |
| 2 | 703 | 973.193 / 0.722× | 336.534 / 2.089× |
| 3 | 702 | 975.013 / 0.720× | 336.447 / 2.087× |
| 4 | 1022 | 1556.253 / 0.657× | 675.955 / 1.512× |
| 5 | 1022 | 1559.083 / 0.655× | 677.596 / 1.508× |
| 6 | 989 | 1082.150 / 0.914× | 420.231 / 2.353× |
| 7 | 990 | 1081.430 / 0.915× | 420.171 / 2.356× |
