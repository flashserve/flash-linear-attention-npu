# KDA/GDN 模型回归

PR CI 只执行 Example/ST 和单算子 ATK；模型回归独立运行，不参与 PR 必需状态。进入 **Actions → NPU 模型回归 → Run workflow**，工作流分支选择默认分支。

## 按版本验证 wheel

- `source=package`（默认），填写 `channel=nightly/release` 和完整 `package_version`。
- Daily 必须包含日期及提交号，如 `0.dev20261208+main.da487f9`；Release 如 `26.11.0`。示例不保证始终在镜像保留。
- `platforms=both/a2/a5`，默认双平台。每个平台完整执行当前清单的 39 条 KDA 和 5 条 GDN。
- `cache_mode=auto` 默认复用并补齐；`require` 仅复用，缺失或损坏时报 cache_miss，不能通过。该模式由用户选择，不会自动切换。
- 留空 `local_build` 时，任务从镜像下载精确 wheel。两种模式都检查内部版本及实际导入和 OPP 路径。来源规则见[发布与安装说明](../../docs/Daily和Release包发布与安装说明.md)。

```bash
gh workflow run model-regression.yml --ref main \
  -f source=package -f channel=nightly -f package_version=0.dev20261208+main.da487f9 \
  -f platforms=both -f cache_mode=auto
```

两平台独立执行，一方失败不取消另一方。平台内逐例串行，单例默认超时 3600 秒，平台任务超时 960 分钟；单例失败或超时后继续收集其余结果。逐例 JSON、包来源/SHA256、运行环境和日志随任务保存 30 天。汇总校验平台、run/attempt、测试代码 SHA、包版本与完整用例集合，缺失结果不能通过。

## 完整流程

以双平台为例。选择单平台时，模型、镜像核验和 Release 全量 ATK 均只检查所选平台。图中的编包、上传和镜像同步由发布流程负责，模型回归不会自行发布或触发第二次模型验证。

```mermaid
flowchart TD
    B["发布流程编包并完成安装验证"] --> L["在构建机保留 wheel 和验证清单"]
    B --> U["上传同一批 wheel，镜像站异步同步"]
    S["从默认分支手动启动模型回归"] --> R["校验权限、版本和服务器，固定测试提交"]
    R --> Q{"待测来源"}
    Q -->|"package，填写 local_build"| P["读取各机验证清单，检查版本、架构、大小和 SHA256"]
    L --> P
    Q -->|"package，留空 local_build"| M["从镜像解析并下载精确版本"]
    U --> M
    P --> W["隔离安装，核对实际导入路径和 OPP"]
    M --> W
    Q -->|"branch / pr"| C["固定分支或 PR 合并提交，构建并安装"]
    C --> N["所选平台并行执行模型用例"]
    W --> N
    N --> A2["A2 · 39 KDA + 5 GDN"]
    N --> A5["A5 · 39 KDA + 5 GDN"]
    A2 --> A["上传安装记录、逐例结果和日志"]
    A5 --> A
    A --> H{"模型任务及完整性汇总通过？"}
    A -->|"本地包"| V["托管节点核对构建提交及镜像文件，未同步时重试"]
    U -.-> V
    V -->|"相符"| G["检查所有适用任务"]
    V -->|"不一致或超时"| F["工作流失败"]
    H -->|"否"| F
    H -->|"是，非 Release 包或源码"| G
    H -->|"是，Release 包"| T["在原机器复用模型 wheel，按安装记录复核 SHA256"]
    T --> X["各平台执行全部启用的 ATK 守护用例，逐组留证"]
    X -->|"失败或缺失"| F
    X -->|"全部通过"| G
    G -->|"全部成功"| O["工作流通过"]
```

### 镜像同步期间先测本地包

若所选机器保留了同一批构建产物，填写 `local_build`。模型任务会直接安装各自架构的本地 wheel，跳过镜像预检。示例如下。

```bash
gh workflow run model-regression.yml --ref main \
  -f source=package -f channel=release -f package_version=26.11.0 \
  -f local_build=release-26.11.0-20261215 -f platforms=both
```

每台机器从 `$CI_ROOT/oneoffs/<local_build>/validated-release.json` 读取本机验证清单。只接受单个目录名。清单需记录成功状态、完整版本、构建提交、CPU 架构和 `wheels`，其中对应 SoC 和架构应有唯一的 wheel，包含文件路径、名称、字节数、SHA256 和安装验证记录。缺包、校验失败或文件越出构建目录时，任务直接失败。SSH 入口使用环境变量 `CI_MODEL_LOCAL_BUILD` 指定同一目录名。

模型任务结束后，GitHub 托管节点根据实际安装记录核对各平台构建提交，并从指定渠道下载对应版本和架构的 wheel 比较文件名、字节数及 SHA256。未同步或临时网络错误每分钟重试，等待窗口为一小时。哈希不一致、多个匹配或超时都会使工作流失败。核验与模型汇总独立执行，不占用 NPU。SSH 单独运行 `run_host.sh` 时仅执行模型回归。

### Release 全量 ATK

仅当 `source=package`、`channel=release` 且所有选中平台的模型任务及汇总均成功时，Actions 会在同一批 runner 上启动 `release-atk`。本地包和镜像包均适用。该任务不等待镜像核验，两者都成功才算工作流通过。Nightly、分支和 PR 源码回归跳过全量 ATK。

模型任务在原机器的本次报告目录保留 Release wheel。ATK 任务根据模型任务的 run 和 attempt 取回文件，依据该平台的安装 artifact 校验版本、平台、文件名、大小和 SHA256，再在独立容器安装。文件缺失、不唯一或内容变化时直接失败，不重新编译或回退到镜像。请将模型目录保留至 ATK 完成。

从同一测试提交的 [tests/atk/smoke](../../tests/atk/smoke) 动态读取所有启用的算子、组和用例，尊重各平台禁用项及排除的 ID，不按 Git 变更筛选或抽样。沿用原生精度、执行记录及保存输出校验。单组失败后继续其余组，任一组失败、缺少证据或清单为空均无法通过。各平台的任务摘要和 `release-atk-<平台>-<run>-<attempt>` 附件提供结果和逐组日志，保留 30 天，不上传 wheel。

## 服务器与本机入口

真实服务器地址、账号和工作目录保留在部署配置及本地 skill 中。仓库 Actions Variable `MODEL_REGRESSION_SERVERS` 保存默认服务器 JSON；`servers` 输入非空时完整覆盖默认配置，只需包含所选平台。每个平台提供 `host`（IP）、`arch`、`ci_root`（专用绝对目录）及 `labels`，匿名示例如下：

```json
{"a2":{"host":"192.0.2.10","arch":"aarch64","ci_root":"/srv/fla-ci","labels":["self-hosted","linux","ARM64","fla-model-a2"]},"a5":{"host":"192.0.2.20","arch":"x86_64","ci_root":"/srv/fla-ci","labels":["self-hosted","linux","X64","fla-model-a5"]}}
```

部署时只给选定 A2 runner 添加 `fla-model-a2`，只给选定 A5 runner 添加 `fla-model-a5`，保留原有 CI 标签。准备阶段通过 GitHub API 分页读取全部仓库 runner，按大小写不敏感的完整标签集合匹配：零匹配、多匹配（包括离线节点）、唯一节点离线、API 不可访问均在分派前失败；在线但繁忙的唯一节点正常排队。执行时仍核对宿主 IP 和 CPU 架构，以拦截预检后配置漂移。

准备 job 使用 `model-regression-control` Environment，该环境的部署分支规则应只允许默认分支。环境 Secret `MODEL_RUNNER_READ_TOKEN` 提供 runner 清单读取凭据；推荐仅授予目标仓库 `Administration: read` 的 fine-grained token，普通工作流 `GITHUB_TOKEN` 不具备此权限。该凭据只进入 GitHub-hosted 准备步骤，不进入 matrix、artifact、容器或 NPU job。账号、IP 和目录不是凭据，仍不应写入公开教程。

runner 需预置对应 CI 镜像；任务不修改服务或临时构建镜像。任务复用 CI 的物理 NPU 锁，避免抢同一卡。

在独立测试代码 checkout 中，SSH skill 和 Actions 共用以下入口：

```bash
CI_ROOT="$MODEL_CI_ROOT" CI_ACCURACY_PLATFORM=a2 CI_MODEL_CHANNEL=nightly \
CI_MODEL_PACKAGE_VERSION=0.dev20261208+main.da487f9 \
bash ci/model_cases/run_host.sh
```

先将示例中的 `MODEL_CI_ROOT` 设置为部署配置中的专用根目录；`CI_ROOT` 必填，无机器路径回退。`CI_IMAGE` 可覆盖平台默认镜像。源码归档调用还需传入归档对应的 `CI_MODEL_HARNESS_SHA`。报告位于 `<CI_ROOT>/results/model-regression/<run>-<attempt>/<platform>/`。

## 环境变量契约

下表中的新增开关只影响手动模型回归，不改变普通 PR 的模型执行策略。Actions 由显式输入覆盖默认值；SSH skill 将用户选择写入独立 launcher 的环境，不修改宿主登录环境。

| 环境变量 | 默认值与来源 | 消费方、优先级 | 缺失或非法值 |
|---|---|---|---|
| `CI_MODEL_CACHE_MODE` | `auto`，Actions `cache_mode` / skill 参数 | host 入口选择缓存挂载，`cpu_refs.py` 执行策略；PR 始终只读 main，auto 缺失仅在本次任务内存中计算；包/分支 auto 可补写 | 仅 `auto`、`require`；其他值失败，不能自动降级 |
| `CI_MODEL_CASE_TIMEOUT` | 3600 秒；Actions 固定为 3600 | `run.py`；直接调用时 `--case-timeout` 高于环境变量 | 必须是正整数，否则参数解析失败 |
| `CI_MODEL_PACKAGE_VERSION` | 包模式无默认值；分支模式为空 | `run_host.sh` / `package.py` / 报告汇总；Actions `package_version` 或 skill `--version` | 包模式必须完整版本号，缺失、范围和通配符均失败 |
| `CI_MODEL_CHANNEL` | `nightly` | `package.py` 选镜像目录；显式 `nightly/release` 优先 | 其他值失败；渠道内不存在精确 wheel 也失败 |
| `MODEL_PLATFORMS` | `both` | `workflow.py` 准备和汇总；来自 Actions `platforms` | 仅 `both`、`a2`、`a5`，非法值失败 |
| `MODEL_SERVERS` | 空串 | `workflow.py`；非空时整份覆盖 `MODEL_DEFAULT_SERVERS` | JSON、IP、架构、标签或专用目录非法均失败，不回退默认服务器 |
| `MODEL_DEFAULT_SERVERS` | Actions Variable `MODEL_REGRESSION_SERVERS`；无内置机器 | `workflow.py`；仅 `MODEL_SERVERS` 为空时使用 | 两者均为空、缺所选平台时失败 |
| `MODEL_RUNNER_READ_TOKEN` | 同名 Environment Secret；无默认值 | 仅 `workflow.py` 准备阶段调用 runner 只读 API | 缺失、权限不足、网络异常或清单不完整均失败，不跳过唯一性检查 |
| `MODEL_TARGET` | Actions 准备阶段解析的 JSON，含实际被测 `sha` | 设备记录 `source.json`；最终校验及 `workflow.py` 汇总使用同一 job output，不读取宿主覆盖值 | Actions 必填；非法 JSON、缺少快照 SHA 或父提交不符时失败；直接调用报告汇总时未设置则省略来源块 |
| `NPU_CI_PR_NUMBER` | 源码构建步骤在 PR 模式设为已校验的 `pr_number`，branch 模式清空 | 工作流先清除继承的 `CI_CPU_REFERENCE_HOST_DIR`，`run_ci_container.sh` 再强制 PR 只读 main；优先于缓存写配置 | PR 编号非正整数在准备阶段失败，不允许用非法值绕过只读策略 |

生命周期：workflow 输入只作用于当前 run，重跑使用本次输入；准备阶段凭据随该步骤结束释放。`MODEL_TARGET` 与 `NPU_CI_PR_NUMBER` 由当前步骤设置，步骤结束即释放；报告 artifact 保留 30 天。容器只接收四个 `CI_MODEL_*` 执行参数，不接收 `MODEL_RUNNER_READ_TOKEN`。skill 的 launcher 环境随远端任务退出结束，本地状态文件仅保存所选配置和报告身份，不保存密码或 token。回退到默认策略时删除可选覆盖，保留必需的版本号、服务器部署配置和读取凭据；禁用独立回归时停止手动分派，无需删除 main CPU 缓存。

沿用的内部变量按职责传递，未引入第二套配置来源：

| 变量 | 本入口中的职责 |
|---|---|
| `CI_ROOT`、`CI_CACHE_ROOT`、`CI_HOST_TMPDIR`、`CI_TMPDIR` | 根目录来自部署配置；host 入口派生缓存和本次报告目录，后两项分别为宿主/容器路径 |
| `CI_CPU_REFERENCE_HOST_DIR`、`CI_CPU_REFERENCE_HOST_BASE`、`CI_CPU_REFERENCE_DIR`、`CI_CPU_REFERENCE_BASE` | host 与容器两侧的 main 缓存路径；auto 可写，require 只读，PR 写参数被强制清空 |
| `CI_ACCURACY_HEAD_SHA`、`CI_ACCURACY_RUN_ID`、`CI_ACCURACY_RUN_ATTEMPT` | 固定代码和运行身份；Actions run/attempt 优先于 host 自定义值，SSH 使用状态文件中的标识 |
| `CI_CONTAINER_COMMAND`、`CI_CONTAINER_NAME`、`CI_REQUIRE_PRELOADED_IMAGE`、`CI_SOC` | host 固定包模式入口、独立容器名、要求已有镜像及平台；不允许通过前一任务残留参数改变运行内容 |
| `ASCEND_HOME_PATH`、`ATEN_CPU_CAPABILITY`、`ATK_TASK_OUTPUT_PATH` | CANN 初始化提供环境来源；模型入口固定 CPU 计算能力设置，并派生当前任务的 ATK 输出目录 |

验证矩阵覆盖 A2/A5、默认/自定义服务器、未设置与非法参数、分页读取、零/多/离线匹配和 API 权限失败；主机入口检查 auto/require 挂载、运行身份和 PR 环境隔离。A3 不在本任务支持范围。首次 NPU 全量回归独立触发，CPU 合约测试不代表模型精度验收。

## 唯一 main CPU 缓存

每台机器仅维护 `<CI_ROOT>/cache_root/atk-reference/main`，ATK 与模型记录通过内容键区分，不按 PR、包版本或 run 复制目录。常规 PR CI 和手动 PR 模型回归都只读 main；`auto` 未命中时仅在本次任务内存中计算，不补写、不预热，也不创建 PR 缓存目录；`require` 未命中时失败。可信主分支预热任务及手动包/分支模型任务可补齐。旧 PR 工作流的写目录参数会被容器入口覆盖为只读 main，避免迁移期间重新生成 pr-*。

每条 KDA 使用前向同精度/高精度和反向同精度/高精度 4 份记录，GDN 每条 1 份；当前模型清单每平台预期 161 份。逐例报告记录实际引用键、命中/补算、存储是否成功、字节数和读/计算耗时。summary 记录预期与实际覆盖、NPU/比较耗时保存在逐例结果中。首次启用用 auto 全量补齐，再检查覆盖；目录存在不代表缓存齐全。

CPU 键沿用实际输入、用例参数、torch 版本和标杆源代码。KDA 反向还匹配本次 NPU 前向中间张量，所以换包可能需要补算。缓存不包含历史 PASS，每次仍执行 NPU 和完整精度比较。并发写同一键使用文件锁，记录采用原子替换；报告与大张量分开，CPU 缓存不上传 GitHub。

```mermaid
flowchart TD
    A[固定输入与本次 NPU 执行] --> B{CPU 缓存匹配且有效}
    B -- 是 --> C[读取标杆]
    B -- 否 --> D{缓存模式}
    D -- auto --> E{待测来源}
    E -- PR --> H[仅在本次任务内存中计算]
    E -- 包或分支 --> I[计算并原子保存到 main]
    D -- require --> F[记录 cache_miss]
    H --> C
    I --> C
    C --> G[完整精度比较与报告]
```

## 源码分支与 PR 验证

使用 `source=branch` 和 `target_branch` 验证本仓库现有分支，支持 `main` 和 `v26.10.0` 及更高版本，例如 `v26.11.0`、`v26.12.0`、`v27.1.0`。版本按数字比较，分支须填写远端完整名称。

使用 `source=pr` 和 `pr_number` 验证本仓库开放且已就绪的 PR，目标分支适用同一版本范围，支持 fork 提交。准备阶段默认取目标分支当时最新 HEAD 作为 base，固定 PR head、GitHub 测试合并 SHA 和本次 main 测试代码 SHA。合并提交的两个父提交须分别匹配启动时的 base 和 head；冲突或 GitHub 合并结果尚未更新时，在 NPU 分派前报错，须等待更新后重新触发。

```bash
gh workflow run model-regression.yml --ref main \
  -f source=pr -f pr_number=1525 -f platforms=both -f cache_mode=auto
```

两平台按准备阶段固定的同一个合并 SHA 检出源码，构建 wheel 和 OPP，使用本次 main 工作流 SHA 的完整模型清单和 CPU 标杆。目标分支无需存放模型用例。base、PR head、合并快照与测试代码 SHA 保存到 `source.json` 和任务摘要；模型结果沿用 `head_sha` 字段记录实际被测合并 SHA。

运行期间 main 或目标版本分支有新合入，不会使本次回归失败，也不会切换测试代码或待测源码。汇总不再读取最新 base SHA，但仍检查 PR 开放/非草稿状态、PR head 和目标分支名称；PR 自身更新或改投其他分支时须重新触发。

源码模式在所选 A2/A5 镜像中构建，沿用 main CPU 缓存。旧版本若缺少模型所需接口或构建失败，会在日志和汇总中报告失败。包版本模式的输入和执行方式见上文。

## 数值标杆

- KDA 前向使用仓内 ATK 冒烟目录的 `PublicForwardApi` 同精度与 FP64 参考；反向使用 `executor_chunk_kda_bwd_arch22.py`，将真实前向保存的中间张量传给两份 CPU 参考。七个输出均由 ATK 的 `cv_fused_double_benchmark` 判定，阈值为最大误差比 5、平均和均方根误差比各 1.5。[前向原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_kda_fwd/executor_chunk_kda_fwd_v2.py) · [反向原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_kda_bwd/executor_chunk_kda_bwd_A2.py)
- GDN Prefill 复用仓内 executor 的 `run_cpu`。Decode 的 [recurrent_reference.py](recurrent_reference.py) 摘自同一 GitCode 提交的 recurrent executor，保留输入校验和 FP64 计算。逐元素使用 `atol=rtol=0.005`，余弦相似度至少 0.999。[Prefill 原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_gated_delta_rule_fwd/executor_chunk_gated_delta_rule_fwd.py) · [Decode 原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/recurrent_gated_delta_rule/executor_recurrent_gated_delta_rule.py)
