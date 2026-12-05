# A2 / A5 算子 ATK 冒烟

常规 NPU CI 在 Example/ST 后运行变更命中的算子。模型用例由[分支模型回归任务](../../../ci/model_cases/README.md)手动执行。注册表为空时，两个平台均可执行现有的 Example/ST。显式指定 `ops=...` 的编译任务沿用原流程。

## 接入算子

在 `cases/<算子>/` 下放置 CPU 标杆、所需辅助文件和 `suite.json`。同一个算子可为 arch22、arch35 分别登记用例。下面是登记格式，其中 `source_root` 指向算子的独立源码目录。

```json
{"source_root":"fla/ops/ascendc/<分类>/<算子>","platforms":{"arch22":true,"arch35":false}}
```

A2 用例放在 `arch22/cases.json`，A5 用例放在 `arch35/cases.json`。命令行参数 `--platform` 使用与用例目录相同的架构名 `arch22`、`arch35`；`matrix` 输出相同的架构名。`suite.json` 支持按架构名登记，已有的产品平台键也能读取。文件包含一个组列表。每组的 `group` 为组名，`count` 等于 `cases` 条数，`reference` 指定本算子目录下的 `executor_*.py`。组可通过 `require_fp64_golden` 要求高精度标杆输出 FP64。平台设为 `false` 时仍可本地复测。用以下命令校验完整清单、预览变更命中范围、或在已安装 FLA 和 ATK 的对应 NPU 容器中运行指定组。

```bash
python3 tests/atk/smoke/run.py validate
python3 tests/atk/smoke/run.py matrix --git-range BASE MERGED_HEAD
python3 tests/atk/smoke/run.py run --op OP --platform arch35 --group GROUP --device 0
```

修改源码、算子登记或平台用例会触发对应的平台。私有 Python 标杆或共享 helper 变更选择其消费者，公共执行框架变更覆盖全部已启用的算子。组合算子同时跟踪 op_host CMake 声明的依赖源码目录。选择器忽略 Markdown。

`merge_fwd_bwd_kernel` 在 `suite.json` 用 `native_accuracy_count` 登记原生精度清单的条数。两个平台直接运行[算子目录](cases/merge_fwd_bwd_kernel/)的 `scripts/run_accuracy.sh` 和 `scripts/compare_saved_outputs.py`。CI 检查 CPU 报告以及全部 DUT 输出文件，逐条误差写入 `atk.log`。该入口按选中的 case ID 运行 DUT，分别复用同精度和高精度 CPU 张量。使用 `--case-id` 可复测单条。

## 判定、报告与缓存

A2 和 A5 镜像按架构安装并校验 ATK 26.11.11。每个组由 NPU DUT、CPU 同精度和 CPU 高精度标杆三路执行，核对用例标识、输出数量、形状和 `cv_fused_double_benchmark` 结果。实跑报告和复用证据随平台任务上传。

ATK 优先使用用例登记的 `default_seed`。字段缺失或为 `null` 时，执行器根据算子名、用例 ID 和名称生成固定种子，写入 ATK 实际读取的 `pending.json`，并用同一份输入计算缓存键。手动复跑和 CI 使用相同种子。KDA 模型用例的张量种子按用例 ID 固定。三条指定用例沿用各自的 `lower_bound`，其余 36 条以固定种子 `20261118` 分层抽样，跨天也使用同一取值。

PR 按实际合并差异选择平台和算子。若只编辑某个平台的 cases.json，按组、ID、名称对比展开后的条目，只执行新增或改动的用例。组配置变化会重新验证该组。每条选中用例都会执行 NPU DUT，并使用原有比较器重新判定。

同精度和高精度 CPU 张量分别写入内容寻址的缓存。键覆盖有效 case 配置、固定种子、实际输入、标杆代码与执行模式。修改 kernel 或阈值可以复用 CPU 输出。声明跨算子依赖时，请将直接和间接标杆目录填入套件的 cache_reference_dirs。组日志和报告记录 CPU 命中、实算和 NPU 执行数量。

主分支工作流在标杆改动后填充 runner 的共享目录，也支持手动全量预热。PR 只读主分支标杆，新记录写入该 PR 的可写目录；多个 runner 挂载同一缓存卷时可共享。缓存文件原子发布，缺失或校验失败会单条补算。调试时用 CI_CPU_REFERENCE_DIR 指定本地可写缓存，可选 CI_CPU_REFERENCE_BASE 指定已有的共享缓存；通过 --group 和可重复的 --case-id 缩小实跑范围。
