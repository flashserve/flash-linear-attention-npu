# GDN2 在 A5 上的 27 个指定模型 case 测试

本说明中的测试范围固定为用户提供的 `sow_01`–`sow_27`，清单以
[`model_cases.json`](model_cases.json) 为准。A5 后续正确性和性能复测都使用这 27 个 case；
不使用其他代表性 case 矩阵替代。

## 当前证据边界

- A2/A3 使用 `arch22` 实现族，A5 使用 `arch35`；A5 的设备执行结论必须来自 A5 实机。
- A3 的既有 27 例双标杆记录见
  [模型用例精度与性能汇总](MODEL_CASES_27_SUMMARY.md)。其中 22 例通过 CT L1，4 例因固定 FLA
  参考产生 NaN 而无法判定，1 例因 GDN2 workspace OOM 未完成；这只是 A3 记录，不预设 A5 结论。
- A5 于 2026-11-25 完成了本清单 27/27 正确性/CT L1 复测：`attn_out` 和 `final_state` 均为
  PASS，输入哈希匹配。完整摘要在
  [`runs/model_cases_a5_boundary_fix_20261125/summary.json`](runs/model_cases_a5_boundary_fix_20261125/summary.json)。
- A5 于 2026-11-25 完成了 27/27 KDA/GDN2 性能 pairs（54/54 method-runs）。CANNBot
  `ops-profiling` 在初次采集时不可用，故使用 CANN `msprof --task-time=l2 --ai-core=on`，保留
  原始 profile、逐例日志和汇总。数据是同形状 workload 时延比较：KDA scalar `beta` 与 GDN2
  `b_gate/w_gate` 语义不同，不代表数学等价实现的严格 A/B。逐例结果见
  [`runs/a5_gdn2_kda_27_perf_20261125/performance_report.md`](runs/a5_gdn2_kda_27_perf_20261125/performance_report.md)。
- 后续已使用 `cann/cannbot` 的 `ops-profiling-report` 复核初次采集的全部 54 份原件，并在 A5
  对逐 head 调度候选完成 27/27 次 GDN2 采集和 KDA 同形状比较。候选正确性抽查 4/4，
  其余 23 例待性能达到阶段目标后验证。逐例见
  [CANNBot 全量性能报告](runs/a5_prepare_optimization_20261125/round10_per_head/cannbot_full27/performance_report.md)。
- 早期 A3 `sow_27` 单例数字不代表 27 例，也不是 A5 基线；门控 dtype 错误的旧 A3 记录仍然作废。
- `runs/` 被 Git 忽略。此前保存在 A3 主机 `runs/` 下的 `.run` 包和张量不会随 checkout
  自动出现在 A5；A5 可使用本分支源码在本机重新构建。

## 在 A5 获取代码并构建

```bash
git fetch origin
git switch --track origin/gdn2-forward-a3-opt
git pull --ff-only

source /home/liufujiang/miniconda3/etc/profile.d/conda.sh
conda activate myenv
source /usr/local/Ascend/cann/set_env.sh

FLA_NPU_SOC=ascend950 \
FLA_NPU_OPS=chunk_gdn2_fwd,chunk_gdn2_fwd_prepare,chunk_fwd_h,chunk_kda_fwd_finalize \
python -m pip wheel --no-build-isolation --no-deps . -w dist
```

安装新 wheel 后，若本轮只改了 AscendC Host/kernel，则按仓库构建流程编译并安装这四个工程：

```bash
bash build.sh --soc=ascend950 --pkg --vendor_name=fla_npu \
  --ops=chunk_gdn2_fwd,chunk_gdn2_fwd_prepare,chunk_fwd_h,chunk_kda_fwd_finalize
# 再按仓库流程安装 build.sh 生成的 run 包，并 source 安装目录的 set_env.bash。
```

上面的命令用于既有 A5 27-case 测试环境。最新扩展代码的 A5 测试顺序、CT 覆盖状态和优化约束
以 [`A5_HANDOFF.md`](../../../fla/ops/ascendc/gdn2/docs/A5_HANDOFF.md) 为准；旧 A5 性能数据只作历史基线。

运行前确认 Stable/opapi/kernel 来自同一版构建，并使用空闲 NPU。完整 wheel、OPP 安装和 MD5
核对步骤遵循[开发者指南](../../../docs/开发者指南.md)。

## 27 例双标杆正确性与 CT L1

脚本按 `model_cases.json` 的顺序运行全部 27 例，使用确定性输入、独立 CPU FP64 chunk/WY
标杆、固定版 FLA Ascend 参考和已安装的 GDN2 Stable DUT；最后用 CT 0.6.1 L1 分别比较
`attn_out` 与 `final_state`。本脚本是正确性检查，执行报告里的 wall time 不作为性能结果。

先准备与 A3 相同的固定 FLA 源码 checkout 和参考依赖目录：FLA commit 必须是
`b0de6fc886300ef99b019591cd67abca3f77527b`。路径可通过环境变量或命令行传入，示例：

```bash
export GDN2_FLA_ROOT=/path/to/flash-linear-attention-b0de6fc886300ef99b019591cd67abca3f77527b
export GDN2_REFERENCE_DEPS=/path/to/gdn2-reference-deps

mkdir -p tests/atk/chunk_gdn2_fwd/runs/model_cases_a5_correctness_20261124
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/dev/run_model_case_correctness.py \
  --output-dir tests/atk/chunk_gdn2_fwd/runs/model_cases_a5_correctness_20261124 \
  --device 0
```

若不使用环境变量，可显式添加 `--fla-root <路径> --reference-deps <路径>`。输出目录必须是
新的空目录；默认在一张卡上顺序执行 27 例。脚本会验证 case ID 刚好为 `sow_01`–`sow_27`，
并在每例 manifest 中记录输入哈希、设备、固定 FLA commit、CPU 线程数和调用配置。每个 case
保存 CPU/FLA/DUT 输出及两项 CT 报告，顶层 `summary.json` 给出逐例和汇总结果。

若 A5 上 CT 报错，按 case 检查 `execution.log`、`execution_report.json` 和两份
`*_ct_l1.json`：区分设备执行失败、workspace 不足、FLA 输出含 NaN 导致标杆无效，以及 DUT
相对两个有效标杆的精度失败。A3 上已知的五个未决 case 不能直接记为 A5 失败或通过；必须以
A5 本轮输出重新判定。保留失败目录，不要放宽 CT 阈值。

## 27 例性能对比

性能 case 也从同一个 `model_cases.json` 生成。使用 CANNBot 的 `ops-profiling` 流程时，先在
A5 准备一个独立任务目录：

```bash
python tests/atk/chunk_gdn2_fwd/dev/cannbot_perf/prepare_cannbot_perf_cases.py \
  --output-dir /path/to/a5_gdn2_kda_27_perf
```

该脚本校验并生成恰好 27 条输入配置，同时复制 KDA 基线和 GDN2 候选适配器、原始清单及
`case_map.json`。将该目录作为 CANNBot `ops-profiling` 的任务目录，在 A5 顺序跑完全部 case，
并确认报告覆盖 `case_map.json` 中的 `sow_01`–`sow_27` 后再汇总。不能沿用仓库中仅有 3 条记录
的旧 `perf_report.md`，也不能把 A3 `sow_27` 单例数据当成 27 例结果。

正确性与性能必须使用各自独立的全新输出目录。性能计时前完成编译与预热，固定设备、CANN、
输入生成和计时配置；性能报告记录逐 case 的 KDA/GDN2 时延、比值、失败/跳过原因。GDN2 的
`b_gate/w_gate` 与 KDA 的标量 `beta` 数学语义不同，因此该表表示同形状 workload 的耗时比较，
不是相同数学输入下的等价实现 A/B。
