# A2 / A5 算子 ATK 冒烟

常规 NPU CI 在 Example/ST 后运行变更命中的算子，再运行已登记的模型用例。注册表为空时，两个平台均可执行现有的 Example/ST。显式指定 `ops=...` 的编译任务沿用原流程。

## 接入算子

在 `cases/<算子>/` 下放置 CPU 标杆、所需辅助文件和 `suite.json`。同一个算子可为 A2、A5 分别登记用例。下面是登记格式，其中 `source_root` 指向算子的独立源码目录。

```json
{"source_root":"fla/ops/ascendc/<分类>/<算子>","platforms":{"A2":true,"A5":false}}
```

A2 用例放在 `arch22/cases.json`，A5 用例放在 `arch35/cases.json`。命令行参数 `--platform` 使用与用例目录相同的架构名 `arch22`、`arch35`；`matrix` 输出相同的架构名。`suite.json` 按产品平台登记。文件包含一个组列表。每组的 `group` 为组名，`count` 等于 `cases` 条数，`reference` 指定本算子目录下的 `executor_*.py`。组可通过 `require_fp64_golden` 要求高精度标杆输出 FP64。平台设为 `false` 时仍可本地复测。用以下命令校验完整清单、预览变更命中范围、或在已安装 FLA 和 ATK 的对应 NPU 容器中运行指定组。

```bash
python3 tests/atk/smoke/run.py validate
python3 tests/atk/smoke/run.py matrix --git-range BASE MERGED_HEAD
python3 tests/atk/smoke/run.py run --op OP --platform arch35 --group GROUP --device 0
```

修改源码、算子登记或平台用例会触发对应的平台。修改冒烟 Python 标杆或执行框架会重新选择所有已启用的算子，以覆盖跨算子依赖。选择器忽略 Markdown。

## 判定、报告与缓存

A2 和 A5 镜像按架构安装并校验 ATK 26.11.11。每个组由 NPU DUT、CPU 同精度和 CPU 高精度标杆三路执行，核对用例标识、输出数量、形状和 `cv_fused_double_benchmark` 结果。实跑报告和复用证据随平台任务上传。

ATK 优先使用用例登记的 `default_seed`。字段缺失或为 `null` 时，执行器根据算子名、用例 ID 和名称生成固定种子，写入 ATK 实际读取的 `pending.json`，并用同一份输入计算缓存键。手动复跑和 CI 使用相同种子。KDA 模型用例的张量种子按用例 ID 固定。三条指定用例沿用各自的 `lower_bound`，其余 36 条以固定种子 `20261118` 分层抽样，跨天也使用同一取值。

每个算子在当前平台的全部组、全部用例通过三路校验后，立即原子写入一份包含每条精度证据的压缩记录。稍后的算子失败或任务被取消，已经写完的记录仍在。某组失败、报告不完整或手动指定 `--group` 时不会发布整算子结果。用例清单、参数、seed、标杆、实现或运行环境变化后重跑；命中时将每条证据及来源写入报告。

受保护目标分支的 workflow 将记录保存在 runner 的 `$CI_CACHE_ROOT/npu-smoke/` 下，按平台、架构及可执行源码分目录，常规作业清理只处理临时文件。作业收尾时用 GitHub Actions Cache 共享已落盘的快照。另一台 runner 可以恢复快照，只有镜像 ID、安装产物、硬件和运行时指纹也匹配时才复用。断电或强制取消可能中断远端上传；同一机器的下次作业仍可复用本地记录并尝试上传。模型用例继续按单条缓存。
