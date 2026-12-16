# A2 / A5 算子 ATK 冒烟

常规 NPU CI 在 Example/ST 后只运行变更命中的单算子 ATK，不执行 GDN/KDA 模型用例。完整模型清单通过[独立模型回归任务](../../../ci/model_cases/README.md)手动执行。显式指定 `ops=...` 的编译任务沿用原流程。

## 守护范围

GDN 前向、Prepare 在 A5 上守护，SolveTri 在 A2 和 A5 上守护。
A5 的 `chunk_gated_delta_rule_fwd` 登记 30 条，`chunk_kda_fwd_fused` 登记 212 条。
原始输入来源、种子和 CPU 双标杆适配见[标杆与用例来源](BASELINES.md)。
GDN Prepare 在 A5 登记 72 条。SolveTri 在 A2 登记 58 条，在 A5 登记 200 条。
`chunk_kda_bwd_recompute` 在 A2 和 A5 均启用。A5 的 [6 组用例](cases/chunk_kda_bwd_recompute/arch35/cases.json) 共 709 条，含前向重建的 198 条和其他 5 组的 511 条。输入生成和未纳入的 ID 见[复测记录](BASELINES.md#a5-recompute-守护输入)。

### A5 与 26.11.0 的兼容范围

下列五组按 26.11.0（`cf3db2b`）对应入口的规格登记。要求 HK、HV 为正，HV 能被 HK 整除且比值在 1 到 4 之间。其他版本或其他执行路径按各自的接口约束选例。

| 用例组 | 保留条数 | 移出条数 |
|---|---:|---:|
| `chunk_fwd_o-A5-prior-200-bf16` | 64 | 101 |
| `chunk_gated_delta_rule_bwd-A5-upstream` | 32 | 96 |
| `chunk_gated_delta_rule_bwd_finalize-A5-upstream` | 16 | 48 |
| `chunk_gated_delta_rule_fwd_prepare-arch35-upstream` | 72 | 10 |
| `chunk_gdn_bwd_intra-A5-upstream` | 32 | 96 |

`chunk_fwd_o` 的另外五组保持原样，A5 共保留 410 条。移出的用例在 26.11.0 上触发参数校验，没有精度结果。主线支持的更大头数比可在相应版本单独回放，不能据此推断其他入口的上限。

## GDN Prepare 和 SolveTri 手动复测

各组用例均保留原始 ID、形状、开关和种子。生成器复用独立 ATK 目录的精度用例，独立目录仍采用混合容差。冒烟清单使用 `cv_fused_double_benchmark`，三个比值阈值依次为 5、1.5、1.5。各自的 `executor_<op>.py` 包含输入生成、NPU 调用和 CPU 双标杆。高精度分支在输入量化后使用 FP64 计算并直接返回 FP64。

### A2 SolveTri

从 [A2 独立生成器](../solve_tri/gen_solve_tri_a2.py) 重建 [58 条双标杆用例](cases/solve_tri/arch22/cases.json)。A2 的 26.11.0 双标杆守护只选择 `chunk_size=64` 的输入，沿用独立清单的原始 ID 和种子。A5 的 200 条保持不变。ID 200–205 包含混合空序列，ID 206–207 覆盖 8193 个 token 的长序列。验证记录见 [A2 测试说明](../solve_tri/README_A2.md)。

```bash
dir=tests/atk/smoke/cases/solve_tri
python3 "$dir/gen_solve_tri.py" --smoke-arch arch22 --output /tmp/solve_tri_a2.json
cmp "$dir/arch22/cases.json" /tmp/solve_tri_a2.json
python3 tests/atk/smoke/run.py run --op solve_tri --platform arch22 --device 0
```

### A5 GDN Prepare 和 SolveTri

| 算子 | CPU 普通精度对照 | 12 月 9 日 A5 通过 / 执行 | 超差 |
|---|---|---:|---:|
| `chunk_gated_delta_rule_fwd_prepare` | FP32 逐步累加，按 BF16 保存归一化结果、A 和 W/U 的乘法输入 | 2300 / 2608 | 308 |
| `solve_tri` | 分块用 FP32 计算逆矩阵，按输入 FP16/BF16 返回，屏蔽每个序列尾块的无效列 | 61 / 200 | 139 |

12 月 9 日归档使用 FLA `79a52793`、测试代码 `a010bc87` 和 ATK 26.11.11。Prepare 的 308 个超差 ID 中，302 个涉及 A，7 个涉及 `g_cumsum`，ID 891 同时涉及两者。SolveTri 的 139 个超差 ID 均涉及逆矩阵输出。

**12 月 13 日 A5 复测**使用 CANN 9.2.0、ATK 26.11.11 和此前安装的 FLA wheel（源码基线 `79a52793`）。下表按当次清单的 ID 统计，五轮合计包含重复执行。两组均未复用 CPU 缓存。

| 算子 | 每轮通过 / 执行 | 五轮合计 | 历史超差 ID 复测 |
|---|---:|---:|---|
| [GDN Prepare](cases/chunk_gated_delta_rule_fwd_prepare/suite.json) | 82 / 82 | 410 / 410 | 按当前输入规则全量通过 2608 / 2608，另行复测历史 ID 通过 308 / 308 |
| [SolveTri](cases/solve_tri/suite.json) | 200 / 200 | 1000 / 1000 | 每轮均覆盖 139 个历史超差 ID，累计通过 695 / 695 |

Prepare 将核外 Q/K 归一化统一放在 CPU 上完成，核外 gate 使用非正的 log-gate。历史 ID 和种子保留，核外 gate 张量已改变，不能据此认定旧输入的超差已修复。SolveTri 使用 PR #1579 的 `54258c3a` 测试代码，五轮逐例误差指标一致。以上为已有 wheel 的定向复测，最新构建的结果以对应提交的 NPU CI 为准。

两个 `suite.json` 均设置 `"A5": true`，命中变更时执行 Prepare 72 条、SolveTri 200 条。下列命令可在仓库根目录重建清单、核对内容并复测单条用例。去掉 `--case-id 0` 可运行整组。

```bash
for op in chunk_gated_delta_rule_fwd_prepare solve_tri; do
    dir="tests/atk/smoke/cases/$op"
    python3 "$dir/gen_$op.py" --smoke-arch arch35 --output "/tmp/$op.json"
    cmp "$dir/arch35/cases.json" "/tmp/$op.json"
    python3 tests/atk/smoke/run.py run --op "$op" --platform arch35 --case-id 0
done
```

### GDN Prepare 的 72 条冒烟用例

按 [ATK PR 63](https://gitcode.com/Ascend/ATK/pull/63) 的 `atk-quality-guard` 流程，先把组中的用例展开成 ATK 列表，用 `smart`、seed 42 选出 ID 1456。两个形状为 `[1]` 的张量仅用于标记精度。再按 [case_spec 覆盖规则](test_prepare_smoke.py) 从原始 2608 条中筛选规格内用例，并只统计这些用例可覆盖的目标。

核内 gate 开启时，算子接收原始 logits。关闭时，接口接收 log-gate，按[模型示例](../../../examples/flash_gated_delta_rule.py)约束为非正。两路均用 `seed + 4` 生成标准差为 0.2 的正态样本 x，量化到 g 的声明类型。核外只调整符号，保留幅值。DUT 和两路 CPU 标杆使用同样的规则。

| 核内 gate | case_spec.g_distribution | 传入 g | FP32 | BF16 |
|---|---|---|---:|---:|
| 关闭 | `negative_half_normal` | `-abs(x)` | 28 | 9 |
| 开启 | `normal` | `x` | 28 | 7 |

| 选取范围 | 条数 | 覆盖要求 |
|---|---:|---|
| FP32 门控，HV/HK ≤ 4 | 56 | 覆盖 50 种形状、48 组开关和下表的 8 个联合场景 |
| BF16 门控 | 16 | 保留已有的 16 种混合输入组合 |

历史 A 超差集中在 `output_a=True` 且 `use_qk_l2norm_in_kernel=False`。要求同一条用例同时满足这两个条件、指定的形状特征和核内 gate 开关。尾块按每段实际长度判定。

| 形状特征 | gate 关闭 ID | gate 开启 ID |
|---|---:|---:|
| B=2 | 1143 | 1137 |
| B=4 | 591 | 586 |
| HK 为奇数 | 627 | 705 |
| 变长序列含尾块 | 1035 | 1041 |

当前 72 条命中规格内的全部 352 个目标，每条至少独立覆盖一个目标。原清单中 10 条 HV/HK 大于 4 的用例只在支持该规格的版本上回放。历史回归与全量清单保留原有 ID。

[CPU 数值覆盖测试](test_gdn_double_benchmark.py) 逐条核对量化后 g 的符号、幅值和可选门控参数。对 1035 和 1041，逐段检查 FP64 A 的有效严格下三角同时含有 `0 < |A| ≤ 1e-5` 和 `|A| ≥ 1e-2` 的元素。以上阈值只用于确认样本分布，ATK 精度判据保持不变。

2026-12-13 在 A5 上用同一 FLA wheel 和 ATK 26.11.11 复测。调整前核外 g 正负混合，891、1683、1838、1945、1961、2213、2501 的 `g_cumsum` 超差。按符号约束更新后，全量 2608 条和独立回归 308 条均通过，重叠 ID 的逐输出精度指标一致。当时的 82 条冒烟用例在 4 张卡上累计执行 5 轮，每轮 631 个输出全部通过，各轮精度指标一致。

以下两个扩展集包含 HV/HK 大于 4 的输入，执行前须确认被测版本支持。`regression` 按 12 月 9 日的 308 个失败 ID 选例，`full` 保留全部 2608 个 ID。两者均使用当前符号规则，核外 g 与历史张量不同。需要原始输入时使用当时的执行器与清单。以下命令输出到临时目录，保留已登记的 72 条清单。清单生成和参数覆盖检查只依赖 Python 标准库。

```bash
op=chunk_gated_delta_rule_fwd_prepare
gen="tests/atk/smoke/cases/$op/gen_$op.py"
python3 "$gen" --smoke-arch arch35 --subset regression --output "/tmp/$op-regression.json"
python3 "$gen" --smoke-arch arch35 --subset full --output "/tmp/$op-full.json"
python3 tests/atk/smoke/test_prepare_smoke.py
```

安装 ATK 和 PyTorch 后可用 `python3 tests/atk/smoke/test_gdn_double_benchmark.py` 在 CPU 上检查清单重建、可选输出、分段累加、逆矩阵残差和尾块补零。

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
