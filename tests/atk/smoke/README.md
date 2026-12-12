# A2 / A5 算子 ATK 冒烟

常规 NPU CI 在 Example/ST 后只运行变更命中的单算子 ATK，不执行 GDN/KDA 模型用例。完整模型清单通过[独立模型回归任务](../../../ci/model_cases/README.md)手动执行。显式指定 `ops=...` 的编译任务沿用原流程。

## 守护范围与复测（2026-12-12）

GDN 本轮只复核 A5；A2 的 GDN 入口不计入缺口，也不新增其平台套件。
共享算子用于 KDA 的既有 A2 守护及其它已登记 A2 用例继续保留。
12 月 9 日接入 GDN fwd 的 3 条和 KDA fused gate200 的 200 条。GDN Prepare 和 SolveTri 的移植资产另行打包复核。
两个接入入口的来源、CPU 双标杆差异及验证记录见
[本轮移植说明](MIGRATION-20261209.md)。
`chunk_kda_bwd_recompute` 的 A5 711 条保持遗留、禁用状态。

12 月 12 日验证六个入口的 129 条新增输入。113 条进入默认清单，16 条供单独复测。
[增量验证、失败 ID 和复测命令](VALIDATION-20261212.md)包含构建提交、标杆和平台信息。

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

`suite.json` 的 `stable_adapters` 列出本套件实际调用的独立 Stable 适配文件名（省略 `stable_` 和 `.cpp`）。同一文件可有多个消费者。未登记这个字段的套件保守参与适配文件变更的验证。修改公共注册文件或未识别的适配路径会验证全部套件。`kernel_arch_dirs` 只登记本算子确认按架构独立编译的 `op_kernel` 子目录，如 `arch35`。共用源码和间接编译依赖仍覆盖全部已启用的平台。根 CMake 构建参数变更会验证全部套件，普通注释单独变化会跳过。

`merge_fwd_bwd_kernel` 的两种架构共用 84 条精度用例，条数登记在 `suite.json` 的 `shared_accuracy_count`。A2 全部执行，A5 按 `excluded_case_ids` 跳过 ID 32、37。通用冒烟入口按所选 ID 运行 NPU，分别缓存普通和高精度 CPU 输出。`verify_saved_outputs` 开启三路张量复核，按每条用例的阈值检查 DUT，并将误差比写入运行日志。可用 `--case-id` 复测单条。

## 判定、报告与缓存

A2 和 A5 镜像按架构安装并校验 ATK 26.11.11。每个组由 NPU DUT、CPU 同精度和 CPU 高精度标杆三路执行，核对用例标识、输出数量、形状和 `cv_fused_double_benchmark` 结果。实跑报告和复用证据随平台任务上传。

ATK 优先使用用例登记的 `default_seed`。字段缺失或为 `null` 时，执行器根据算子名、用例 ID 和名称生成固定种子，写入 ATK 实际读取的 `pending.json`，并用同一份输入计算缓存键。手动复跑和 CI 使用相同种子。KDA 模型用例的张量种子按用例 ID 固定。三条指定用例沿用各自的 `lower_bound`，其余 36 条以固定种子 `20261118` 分层抽样，跨天也使用同一取值。

PR 按实际合并差异选择平台和算子。若只编辑某个平台的 cases.json，按组、ID、名称对比展开后的条目，只执行新增或改动的用例。组配置变化会重新验证该组。每条选中用例都会执行 NPU DUT，并使用原有比较器重新判定。

同精度和高精度 CPU 张量分别写入内容寻址的缓存。键覆盖有效 case 配置、固定种子、实际输入、标杆代码与执行模式。修改 kernel 或阈值可以复用 CPU 输出。声明跨算子依赖时，请将直接和间接标杆目录填入套件的 cache_reference_dirs。组日志和报告记录 CPU 命中、实算和 NPU 执行数量。

主分支工作流在标杆改动后填充 runner 的共享目录，也支持手动全量预热。PR 只读主分支标杆，未命中的结果仅在内存中用于本次比较，不创建 PR 缓存目录。缓存文件原子发布，缺失或校验失败会单条补算。调试时用 CI_CPU_REFERENCE_DIR 指定本地可写缓存，可选 CI_CPU_REFERENCE_BASE 指定已有的共享缓存；通过 --group 和可重复的 --case-id 缩小实跑范围。

公共 CPU 计算分发在 `cpu_dispatch.py`。变更输入准备或标杆数值逻辑时，应将实现放在这个模块或已纳入摘要的算子标杆文件中。仅修改公共 DUT 日志或同步代码可继续命中已有 CPU 张量。

标杆依赖扫描识别 Python import、以字符串常量指定模块名的 `importlib.import_module` 以及以 `.py` 文件名加载的辅助模块。CPU 标杆在运行时选择实现时，应显式导入候选模块再进行分发；跨算子目录的模块还需在 `cache_reference_dirs` 登记。

| 环境变量 | 默认值与作用 |
| --- | --- |
| `CI_ATK_BASE_SHA` | CI 使用被测合并提交的基线；本地不设时运行手动选中的用例。无效的 Git 对象会报错。 |
| `CI_CPU_REFERENCE_HOST_DIR`、`CI_CPU_REFERENCE_HOST_BASE` | 宿主机上的可写目录和只读目录。PR 作业仅只读挂载 `atk-reference/main`，即使旧 workflow 仍传入 PR 可写路径也忽略。主分支预热及独立模型任务只写入 `main`，其他持久可写路径会被拒绝。部署时应给 PR 作业身份授予共享存储的读权限，并将发布权限授予预热任务。 |
| `CI_CPU_REFERENCE_BASE`、`CI_CPU_REFERENCE_DIR` | 容器内先查共享目录，再查可写目录。两者都不设时直接计算 CPU；只设共享目录时，未命中的结果仅用于本次比较。 |
| `FLA_ATK_CPU_KEYS` | 由 runner 按组传给 ATK 的内部键文件路径，手动复现时由 runner 自动生成。 |
