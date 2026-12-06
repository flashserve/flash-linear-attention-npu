# KDA RecoverSSM 组提交测试

以 `--require-report` 独立执行公共检查器时，检查器默认读取仓内该阶段的用例 JSON，逐项核对选中编号与结果。检查自定义子集可传 `--case-file` 及半开区间 `--case-start/--case-end`。

公开入口为 `kda_recoverssm_commit_compact_fused`，支持 A2/A3 和 A5、K=V=128。跨设备精度检查以 CUDA 两个 kernel 的实际写回为标杆。ATK 的独立 CPU 数学参考位于 [reference.py](reference.py)。状态池和卷积池原位更新，测试同时核对逻辑元素、未写块和 backing storage 中的填充。

| 资产 | 覆盖 |
| --- | --- |
| 精度 JSON | 两种布局，各自轮换状态、correction、K/G、卷积及五个请求数组的非连续视图；全部 16 个 dtype 模式、S=0。 |
| MSS JSON | 两种布局 × 16 个模式。TilingKey 低四位依次表示 state、correction、K/G、conv 的 BF16 标志。 |
| 性能 JSON | 两种布局，使用原始 A2 FP32 模型输入，D=128、B=16、H=6、S=8。两份冻结 npz 须位于当前 ATK 用例的 benchmark_inputs 目录。 |
| scripts/run_strides.py | 在指定 NPU 上与 CPU 使用同一输入，逐位对照含空洞的完整底层存储。 |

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

功能用例按请求序号分配块号，保证并发写入的目标互斥。模型用例则复用原始请求计划，执行前校验全部 128 层输入的 SHA256。

### 检视回归

`scripts/run_strides.py --device N` 覆盖两种布局、非连续输入与存储间隙、混合合法和非法请求、逐层报错、原位版本号及旧 ACLNN 调用。`host/tiling_budget_test.cpp` 使用 host tiling 的同一资源判据，覆盖 A2/A5 各自 UB 准入门槛的前一字节和门槛值。公共 runner 的旧报告及截断日志回归可在仓库根执行 `python3 tests/atk/common/test_check_atk_result.py -v`。
