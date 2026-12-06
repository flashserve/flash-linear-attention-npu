# KDA RecoverSSM 组提交测试

以 `--require-report` 独立执行公共检查器时，检查器默认读取仓内该阶段的用例 JSON，逐项核对选中编号与结果。检查自定义子集可传 `--case-file` 及半开区间 `--case-start/--case-end`。

公开入口为 `kda_recoverssm_commit_compact_fused`，支持 A2/A3 和 A5、K=V=128。跨设备精度检查以 CUDA 两个 kernel 的实际写回为标杆。ATK 的独立 CPU 数学参考位于 [reference.py](reference.py)。状态池和卷积池原位更新，测试同时核对逻辑元素、未写块和 backing storage 中的填充。

| 资产 | 覆盖 |
| --- | --- |
| 精度 JSON | 两种布局，各自轮换状态、correction、K/G、卷积及五个请求数组的非连续视图；全部 16 个 dtype 模式、S=0。 |
| MSS JSON | 两种布局 × 16 个模式。TilingKey 低四位依次表示 state、correction、K/G、conv 的 BF16 标志。 |
| 性能 JSON | 两种布局，使用原始 A2 FP32 模型输入，D=128、B=16、H=6、S=8。两份冻结 npz 须位于算子的 benchmark_inputs 目录。 |
| scripts/run_strides.py | 在指定 NPU 上与 CPU 使用同一输入，逐位对照含空洞的完整底层存储。 |
| scripts/run_rounding.py | 复现检视报告中 seed 23、17-token 的混合 dtype 写回用例，对照 GPU 同一 dtype 组合写回的快照。 |
| scripts/run_typical_fp32.py、scripts/run_typical_bf16.py | 按写回 dtype 和标杆绝对值的[分段容差](../../../fla/ops/ascendc/kda/recoverssm/docs/api.md#7-标杆与精度)检查 128 层 NPU 与 CUDA 的状态，再逐位检查卷积和未写块。 |

在仓库根目录运行，可用 `-scope=accuracy`、`performance`、`determinism` 或 `mssanitizer` 单独运行对应项目。

```bash
bash tests/atk/run_test_cpu.sh -op=kda_recoverssm_commit_compact_fused -soc=ascend950 -npu_device_id=0
python tests/atk/kda_recoverssm_commit_compact_fused/scripts/run_strides.py --device 0
```

## 从公开参数生成用例

[YAML](kda_recoverssm_commit_compact_fused.yaml) 与 Python 入口使用相同的参数名和顺序。前三项 `initial_state`、`conv_state`、`correction` 是逐层张量列表，随后是共享存储的 `k`、`g` 和五个长度为 B 的 INT32 请求向量。最后一项是必传关键字属性 `conv_state_layout`。算子返回 `None`，执行器收集两组原位更新的存储供 ATK 比较。

ATK CPU 标杆通过环境变量 `FLA_ATK_SOC` 选择目标芯片的 FP32 舍入顺序。runner 根据 `-soc` 或自动探测结果为本次进程设置该变量，覆盖继承值。它只影响 RecoverSSM 的 CPU 标杆，不改变设备 kernel、输入或容差。

| 运行场景 | CPU 标杆行为 |
| --- | --- |
| `ascend910b`、`ascend910_93` | A2/A3 的修正项乘法和加法分别舍入。独立启动 CPU 节点且未设置变量时，默认值是 `ascend910b`。 |
| `ascend950` | A5 的 FP32 状态使用融合乘加。BF16 状态沿用分别舍入。独立启动 A5 验证时显式设置此值。 |
| 其他值 | CPU executor 上报含实际值和允许值的配置错误，停止该用例。 |

直接使用 CPU 函数可用 `replay_layer(..., fused_fp32=True)` 复核 A5 口径。恢复独立执行的默认设置用 `unset FLA_ATK_SOC`。

从仓库根目录执行以下命令。第一步用 ATK 生成 200 个候选，第二步按用例名中的固定序号筛选，同时从 `benchmark_inputs/pcw.npz` 和 `pwc.npz` 生成模型参数描述。相同种子和冻结输入可重建三份正式 JSON。

```bash
op=kda_recoverssm_commit_compact_fused
GEN_CASES_SEED=20260813 bash tests/atk/run_test_cpu.sh -op="$op" -scope=gen_cases
cd "tests/atk/$op"
python "gen_${op}.py" --freeze "result/$op/json/all_${op}.json" --summary
```

| 场景 | PCW 用例 ID | PWC 用例 ID |
| --- | --- | --- |
| 精度，依次单独设置 initial_state、conv_state、correction、K/G、state_indices、commit_lens、final_state_indices、boundary_state_indices、boundary_recovery_lens 的非连续视图 | 0–8 | 9–17 |
| 精度，所有输入同时使用非连续视图，dtype 模式 m 取 0–15 | 18+m | 34+m |
| 精度，空缓存 S=0 | 50 | 51 |
| 确定性与内存检测，dtype 模式 m 取 0–15 | m | 16+m |
| 性能，原始 A2 FP32 模型 | 0 | 1 |

功能用例按请求序号分配块号，保证并发写入的目标互斥。模型用例则复用原始请求计划，执行前校验全部 128 层输入的 SHA256。各维度的实际分布、边界和未覆盖范围见[八项用例设计覆盖评估](test_case_design_report.md)。

### 检视回归

`scripts/run_strides.py --device N` 覆盖两种布局、非连续输入与存储间隙、混合合法和非法请求、逐层报错、原位版本号及旧 ACLNN 调用。`host/tiling_budget_test.cpp` 使用 host tiling 的同一资源判据，覆盖 A2/A5 各自 UB 准入门槛的前一字节和门槛值。公共 runner 的旧报告及截断日志回归可在仓库根执行 `python3 tests/atk/common/test_check_atk_result.py -v`。

## A2 与 A5 内存诊断及复测

双平台使用 CANN 9.3.0、ATK 26.9.8 和同一套冻结用例。运行前核对三份 JSON、PCW 和 PWC 两份模型输入的 SHA256。性能用例还会在设备上校验实际传入算子的 128 层数据。

2026-12-06 重新构建两个平台的 OPP，按 `atk-quality-guard` 使用仓库的全量验收入口实测。精度使用 ATK 的 `mixed_tolerance_bm` 和独立 CPU 标杆，确定性每例运行 50 次。下表耗时取融合 kernel 的中位数。

| 设备 | 精度 | 确定性 | 内存检测 | 性能采样 | PCW | PWC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 910B3，设备 6 | 52/52 | 32/32 | 32/32 | 2/2 | 1.2951 ms | 1.7786 ms |
| A5 950PR，设备 4 | 52/52 | 32/32 | 32/32 | 2/2 | 1.0098 ms | 1.4923 ms |

两台设备的 mssanitizer 日志均有 32 次启动和 32 条 `No error detected`，各为 0 错误、0 告警。A2 两种布局的直调验证也已通过，原位写回和存储空洞逐位一致。原始资料保存在算子目录的 `msprof_raw/atk_memcheck_fix_20261206/{910B3,950PR}/`，每个平台均含四份 Excel、扫描器日志 `scanner.log`、两份 `op_summary_*.csv`、输入 SHA256、修复前的逐例地址核对结果和压缩扫描日志。

### 双层间接寻址

第一层的 state、conv、correction 有 ACLNN 张量描述符，后续层由 kernel 从 GM 地址表取指针。旧执行器没有向 mssanitizer 登记后续层的独立 PyTorch 分配。在两台设备上分别重跑修复前的 32 个用例，并记录每一层的实际地址、形状、步长和元素大小。两端各报 1,913,796 次访问，逐条对应到第二层的有效元素，写入均落在 state 或 conv，超出逻辑视图的访问数均为 0。

执行器现在仅在内存检测时登记额外层的底层分配，按实际起始地址去重，使用实际字节数。在当前 NPU stream 完成后撤销登记。独立 CPU 标杆继续核对原位写回和底层存储的填充。A2 的 64 通道 FP32 向量指令还会清空向量掩码的高 64 位，commit 在退出前使用 `ResetMask()` 恢复掩码。

### 复现

在各自设备上从仓库根目录运行。每次使用新的结果目录，以便逐例核对本次报告。

```bash
op=kda_recoverssm_commit_compact_fused
# A2 910B3
ATK_OUTPUT_ROOT="$(mktemp -d)" bash tests/atk/run_test_cpu.sh -op="$op" -soc=ascend910b -npu_device_id=6 -scope=all
# A5 950PR
ATK_OUTPUT_ROOT="$(mktemp -d)" bash tests/atk/run_test_cpu.sh -op="$op" -soc=ascend950 -npu_device_id=4 -scope=all
```

内存检测使用单进程，扫描器与 ATK 读取同一份原始日志。四个阶段分别检查 Excel，缺少已执行阶段的报告会返回失败。内存检测逐个核对扫描器启动和正常结束记录，并将本次选择的用例 ID 与 Excel 核对；每例必须完成一次融合 kernel 扫描。复核时逐一匹配 32 次融合 kernel 启动与结束记录，并从两份 msprof `op_summary` 中各提取 20 条融合 kernel 的 `Task Duration(us)`。该时间包含 commit 和 compact。

## 950PR 基线（2026-12-05）

2026-12-05 使用 Ascend 950PR 的设备 4、CANN 9.3.0、ATK 26.9.8 执行 `-scope=all`。结果按各任务的 Excel 报告逐项核对。

| 项目 | 结果 | 核对内容 |
| --- | --- | --- |
| 精度 | 52/52 通过 | 独立 CPU 标杆，`mixed_tolerance_bm` |
| 确定性 | 32/32 通过 | 每例运行 50 次 |
| 内存检测 | 旧版 ATK 报表记录 32/32 通过 | 扫描器日志与 ATK 分离，后续已用同一套用例重新核验。 |
| 性能采样 | 2/2 成功 | PCW、PWC 各采集到 20 条融合 kernel 记录 |

从每例的 `mindstudio_profiler_output/op_summary_*.csv` 筛选 `OP Type=KdaRecoverssmCommitCompactFused` 且 `Task Type=AI_VECTOR_CORE` 的记录，对 `Task Duration(us)` 取中位数。该时间包含 commit 与 compact，输入准备、两次调用之间的状态恢复和 host 开销均在计时范围之外。

| 模型 | 融合 kernel 中位数 | 最小值–最大值 |
| --- | ---: | ---: |
| PCW | 1.008473 ms | 0.996391–1.023134 ms |
| PWC | 1.496123 ms | 1.488617–1.507558 ms |

两种布局的中位耗时均高于项目目标 `0.88 / 1.2 ≈ 0.733333 ms`。

## A2 910B3 基线（修复前）

2026-12-06 在 910B3 设备 6、CANN 9.3.0、ATK 26.9.8 上构建当前算子并执行 `-soc=ascend910b -scope=all`。使用与 950PR 相同的两份冻结模型输入。在 A2 以同一种子重新生成的三份 JSON 与仓内文件逐字节一致。

| 项目 | 结果 | 核对依据 |
| --- | --- | --- |
| 精度 | 52/52 通过 | 独立 CPU 标杆，`mixed_tolerance_bm` |
| 确定性 | 32/32 通过 | 每例 50 次 |
| 性能 | 2/2 完成 | 各 20 条融合 kernel 记录，沿用上节的 `Task Duration(us)` 筛选口径 |
| 内存检测 | **16/32 通过，16/32 报错** | 以单进程、显式记录扫描器日志的复测为准。32 例全部执行，扫描器返回指定错误码 42。 |

| FP32 模型 | 融合 kernel 中位数 | 最小值–最大值 |
| --- | ---: | ---: |
| PCW | 1.297005 ms | 1.293285–1.302004 ms |
| PWC | 1.775127 ms | 1.769108–1.780107 ms |

首轮仓库脚本把 `-msl` 传给 ATK，扫描器却把诊断写到了标准输出。ATK 读取的文件为空，首轮 Excel 因而把 32 例全部标为通过。显式指定同一个日志文件并使用单进程后，Excel 的 16 个失败 ID 与逐例诊断归档完全一致。

| 布局 | 内存检测失败 ID（`_mss.json`） |
| --- | --- |
| PCW | 2、3、4、6、8、10、11、13、14 |
| PWC | 17、18、21、24、27、28、30 |

扫描器当时报出 2 字节和 4 字节的 GM 非法读写。上表是旧 Excel 的归档 ID。重新记录各次 kernel 的输入地址后，发现异步诊断进入了下一例的日志。按 kernel 启动顺序还原，对应的实际 ID 为 PCW 1、2、3、5、7、9、10、12、13 和 PWC 16、17、20、23、26、27、29。以下是原诊断命令，适用于这版 A2 扫描器。

```bash
op=kda_recoverssm_commit_compact_fused
cd "tests/atk/$op"
out=$(mktemp -d "${TMPDIR:-/tmp}/recoverssm-a2-mss.XXXXXX")
log="$out/memcheck.log"
touch "$log"
mssanitizer --tool=memcheck --log-file "$log" --error-exitcode 42 -- \
  "$(command -v atk)" node --name npu_dut --backend npu --devices 6 --output_path "$out" \
  task -c "atk_${op}_mss.json" -p "executor_${op}.py" --task run -sp --mssanitizer -msl "$log"
```

## 使用 GPU 输出对照 Ascend C

在 CUDA 环境的仓库根目录，用同一份冻结输入生成全层标杆。脚本直接调用算子目录下 `recoverssm.py2` 的 commit 和 compact 两个 Triton kernel，需要与该文件兼容的 CUDA PyTorch、Triton 和 vLLM。

```bash
scripts=tests/atk/kda_recoverssm_commit_compact_fused/scripts
python "$scripts/run_typical_fp32.py" --backend cuda --gpu-dir gpu_reference
python "$scripts/run_typical_bf16.py" --backend cuda --gpu-dir gpu_reference
python "$scripts/run_rounding.py" --backend cuda --gpu-dir gpu_reference
```

将 `gpu_reference/` 复制到 NPU 机器，在仓库根目录执行以下命令。新转储按输入字节摘要、dtype 和层号匹配，缺失层或摘要不同会报错。FP32 与 BF16 分别生成标杆。整个卷积池及未写状态块按位检查。

```bash
scripts=tests/atk/kda_recoverssm_commit_compact_fused/scripts
python "$scripts/run_typical_fp32.py" --backend npu --device 0 --gpu-dir gpu_reference
python "$scripts/run_typical_bf16.py" --backend npu --device 0 --gpu-dir gpu_reference
python "$scripts/run_rounding.py" --backend npu --device 0 --gpu-dir gpu_reference
```

旧版 `pcw_state.npy`、`pwc_state.npy` 和对应 `*_conv_storage.npy` 包含全 128 层 FP32 输出，但没有内嵌输入摘要。仅对这组文件，FP32 命令增加 `--allow-legacy-gpu` 并把 `--gpu-dir` 指向这些 NPY 的目录。
