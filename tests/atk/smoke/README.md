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

`merge_fwd_bwd_kernel` 在 `suite.json` 用 `native_accuracy_count` 登记原生精度清单的条数。两个平台直接运行[算子目录](cases/merge_fwd_bwd_kernel/)的 `scripts/run_accuracy.sh` 和 `scripts/compare_saved_outputs.py`。CI 检查 CPU 报告以及全部 DUT 输出文件，逐条误差写入 `atk.log`。此入口按完整清单缓存通过的比较结果，指定 `--group` 可强制实跑。

## 判定、报告与缓存

A2 和 A5 镜像按架构安装并校验 ATK 26.11.11。每个组由 NPU DUT、CPU 同精度和 CPU 高精度标杆三路执行，核对用例标识、输出数量、形状和 `cv_fused_double_benchmark` 结果。实跑报告和复用证据随平台任务上传。

ATK 优先使用用例登记的 `default_seed`。字段缺失或为 `null` 时，执行器根据算子名、用例 ID 和名称生成固定种子，写入 ATK 实际读取的 `pending.json`，并用同一份输入计算缓存键。手动复跑和 CI 使用相同种子。KDA 模型用例的张量种子按用例 ID 固定。三条指定用例沿用各自的 `lower_bound`，其余 36 条以固定种子 `20261118` 分层抽样，跨天也使用同一取值。

在当前平台按算子读取已通过的历史记录，再按组配置、用例完整参数和实际 seed 逐条匹配。命中的原始精度数据和执行来源写入该组的 `cache/report/reused.json`。`pending.json` 只包含需要实跑的用例。所有组均通过后才原子发布整份算子记录，保留以前的记录。某组失败、取消或报告不完整时，下一次仍可从上次完整通过的记录续跑。指定 `--group` 会实跑该组，供本地复测。

每个算子的缓存范围覆盖算子源码、冒烟执行框架、本算子标杆、共享的 `cases/common` 和实际安装的 FLA/OPP、镜像、硬件及驱动。标杆还会读取其他算子目录时，在 `suite.json` 的 `cache_reference_dirs` 中列出这些目录，包括间接依赖。`[]` 表示仅依赖本算子和公共目录。旧登记省略该字段时，保守地核对所有算子标杆。

Runner 在 `$CI_CACHE_ROOT/npu-smoke/` 持久保存通过记录，作业收尾用 GitHub Actions Cache 共享快照。同平台、同 runner 架构且运行环境匹配的机器可以复用。受保护的 workflow 按公共 CI 脚本以及本次 PR 相对实际目标版本的可执行改动隔离可写目录。目标分支上无关的旧 ATK 文件更新不会单独改变目录。缓存版本升级后的首次运行会重新建立记录。模型用例继续按条保存。
