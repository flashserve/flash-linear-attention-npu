# 仓库规则

## Issue 分类与目标分支

Bug 反馈和需求建议必须分别选择 `bug`、`enhancement` 分类，并选择至少一个目标分支；分支可多选，标签与 `main` 或 `v<年份>.<月份>.<序号>` 分支同名。咨询和 Committer 晋升继续使用各自的专用模板与分类。

网页表单将“问题类型”“目标分支”设为必填，并关闭普通用户的空白 Issue 入口。分支选项维护在两份模板中，新增或删除版本分支时应同步更新；workflow 会再次检查分支真实存在，避免给拼错或已删除的分支打标签。

`Issue 分类与目标分支` workflow 在提交后读取表单选择，补齐分类和分支标签；修改相应表单字段会同步替换对应标签。维护者直接调整标签或使用 `/version` 后，普通正文编辑不会用旧表单覆盖标签；完全缺少分类或有效分支时，可从有效表单补齐。一个 Issue 只能有一个 `bug` / `enhancement` 分类，可保留其他辅助标签。

GitHub 的表单必填无法在创建前约束 API、CLI 或有权限创建空白 Issue 的维护者。这些入口必须提交合法分类与所需目标分支标签。Agent 另须遵守 [`Issue 提交规范`](agents/issue-submission.md)：创建请求显式携带标签，提交后读回远端实际标签；不能以正文填写了同名字段、请求返回成功或机器人会补标为由省略标签。

workflow 从表单补标是对遗漏情况的补救；信息缺失、冲突或无效时添加 `needs-issue-info` 并报告校验失败，同时由机器人评论 @Issue 提交人，列出具体缺项和补充方式。重复检查复用同一条机器人评论，内容不变时不重复写入；补齐后移除待补充标签，并把该评论更新为校验通过，不再 @ 提交人。正常 Issue 不新增通过评论。评论写入后读回确认，接口失败不会报告提醒成功。

此检查不会自动关闭 Issue，也不会阻止其先被创建。标签写入后，仅在需求汇总工作流启用时主动刷新；被维护者停用时跳过，不会自动重新启用。显式刷新是因为 `GITHUB_TOKEN` 的标签修改不会再次触发其他 `issues` workflow。

带 `requirements-index` 标签的总览不参与分类校验，不补分类或分支、不发缺项提醒；仅有 `committer-promotion` 的晋升说明也不要求分支。需求汇总工作流只更新带完整自动区块标记的唯一汇总，只有手工总览时跳过整个刷新，标记残缺或候选不唯一时停止写入，避免向手工 Roadmap 追加自动内容。

`/version main`、`/version v26.11.0` 可追加目标，`/version only <分支>` 可替换目标；不允许清空全部分支。新版本创建时仍仅为未解决的 Bug 自动追加该版本，需求目标由提交者或维护者明确选择。

## 分支创建

仅以下 GitHub 账号允许在主仓库创建分支：

- `juyangokok`
- `weinachuan`
- `weiwei-612`（Sun Weiwei）
- `woey`
- `zhangshuolei-hfut`
- `chen-linxin`
- `Ensley0304`

其他成员请 fork 本仓库到个人仓库，并从个人仓库向主仓库提交 Pull Request。

`.github/workflows/repository-rules.yml` 中的 `仓库规则 / 分支创建权限检查` 会在主仓库出现未授权新分支时自动删除该分支，并提示提交者走 fork + PR 流程。

## 合入检视

PR 合入前需要 2 个 approval。GitHub 分支保护和下述指定 Code Owner 检查共同执行审批要求。

仓库级 branch ruleset `Code Owners review` 以 `~ALL` 为目标，自动覆盖既有分支和后续新建分支，并启用 required Code Owners review。`.github/CODEOWNERS` 的全仓 Code Owner 池固定为 `@weinachuan`、`@weiwei-612`、`@chen-linxin`、`@Ensley0304`、`@zhangshuolei-hfut`。ABI 敏感路径按 `CODEOWNERS` 末尾的条目指定负责人。下文列出的六条 ABI 敏感路径均由 `@weinachuan`、`@zhangshuolei-hfut` 或 `@Ensley0304` 审批。从已更新分支新建的分支会继承该配置。

required Code Owners review 保证每个 PR 至少获得一名 Code Owner approval。`Code Owner Approval / 2 designated reviewers` status check 进一步要求两名不同指定 Code Owner 在当前 PR 上保持有效 approval；其他账号的 approval 保留在 PR 中但不计入这两名，因此一个指定 Code Owner 加一个名单外 approval 不能通过门禁。

该检查始终读取 PR 当前目标分支中的 `CODEOWNERS`，不使用可能过期的 `base.sha`。当 `CODEOWNERS`、检查脚本或 workflow 合入默认分支时，workflow 会自动重新计算所有面向默认分支的 open PR，因此已有 PR 无需等待新的 review 或 push 事件即可应用最新名单和检查逻辑。

`pull_request_review` 在 fork PR 上使用只读权限上下文，不能直接写审批状态。review 事件先由无写权限的 `codeowner-review-trigger.yml` 记录 PR 编号，再由默认分支上的受信任 `workflow_run` 读取该编号并写回状态。

### 算子检视行评

启用 `ENABLE_OPERATOR_REVIEW=true` 后，仅首次创建 PR 时自动运行一次 `operator-review`。后续推送提交、重新打开 PR 或重跑 CI 均不会自动检视。关闭自动检视后仍可用以下两种方式手动运行。

- **PR 评论**。与 `/run-npu-ci` 共用主仓默认分支的 [触发名单](../.github/npu-ci-users.json)。名单中的用户可在开放 PR 的 **Conversation** 页单独新发一条 `/code-review chuan` 评论。工作流自动取得当前 PR 编号，检视最新提交并发布意见。同一目标分支和提交已发布过的检视会跳过。编辑旧评论、回复代码行或在 Issue 中发命令均无效。
- **Actions**。进入 **Actions → FLA Operator Review → Run workflow**，选择 `main` 并填写 PR 编号。默认仅预览，勾选 `publish` 可发布行评。

面向 `main`、`v26.11.0`、`v26.12.0` 的 PR，`FLA Operator Review` 发布的每条行评都需由目标分支全仓 `CODEOWNERS` 中的一位负责人点击 **Resolve conversation（已解决）**。其他人误点后，先重新打开讨论，再请负责人确认。推送新提交和讨论变为 outdated 都不能替代确认。

这项要求只影响合入。发布行评前，工作流将 `Code Owner Approval / 2 designated reviewers` 置为 pending。全部确认后仍需满足原有的两人审批要求。预览、零行评报告和其他来源的讨论不新增限制。

解决或重新打开讨论后，可进入 **Actions → Code Owner Approval → Run workflow**，选择 `main`，填写 PR 编号立即复查。工作流也会每小时安排一次复查。刷新前可能仍显示上次检查结果。

#### 文件职责

`FLA Operator Review` 负责生成检视意见，`Code Owner Approval` 负责核对已有讨论和审批。两者通过 GitHub 上的 PR 检视记录和提交状态协作。只想刷新合入状态时，运行后者即可，无需再次调用 DeepSeek。

| 文件 | 何时使用 | 主要职责 |
| --- | --- | --- |
| [`.github/workflows/operator-review-trigger.yml`](../.github/workflows/operator-review-trigger.yml) | 首次创建目标分支为 `main`、`v26.11.0` 或 `v26.12.0` 的 PR | 监听 `pull_request.opened`。开启自动检视后发出触发信号，不检出 PR 代码，也不读取模型密钥。 |
| [`.github/workflows/operator-review.yml`](../.github/workflows/operator-review.yml) | 收到自动触发信号、PR 评论命令或 Actions 手动请求 | 在主仓 `main` 上核对触发条件和评论人权限，依次调度只读的 `scan` 任务和使用 `operator-review` 环境的 `review` 任务。 |
| [`.github/scripts/fla_review.py`](../.github/scripts/fla_review.py) | 上述两个任务分别执行 `scan` 和 `report` 子命令 | 确定 PR 版本，运行 Skill 静态检查，调用 DeepSeek，将模型返回的编号映射到新增代码行，生成摘要并按需发布。 |
| [`.github/workflows/codeowner-approval.yml`](../.github/workflows/codeowner-approval.yml) | PR 状态、审批或相关规则变化，手动复查，或每小时第 7 分钟 | 确定要复查的 PR，调用审批脚本。定时任务先筛选可能需要更新的开放 PR。 |
| [`.github/scripts/codeowner_approval_gate.js`](../.github/scripts/codeowner_approval_gate.js) | `Code Owner Approval` 调用 `run()` | 读取目标分支负责人名单，逐条核对行评解决人，统计有效审批，更新当前提交的必需检查状态。 |
| [`ci/tests/test_operator_review_publication.py`](../ci/tests/test_operator_review_publication.py) | [CI 契约测试](../.github/workflows/ci-contract-tests.yml) 或本地单元测试 | 用模拟数据验证触发条件、预览和发布、行评定位、解决人身份及重新打开讨论后的状态变化。测试不调用真实模型。 |
| `docs/repository-rules.md`（本文） | 开发者提交 PR、处理行评或排查合入状态时 | 说明操作入口、权限、调用流程和处理示例，不参与工作流执行。 |

#### 工作流调用关系

实线表示执行顺序，虚线表示读取已发布的检视记录。发布行评和复查解决状态分别由两个工作流执行。

```mermaid
flowchart TD
    A["首次创建 PR"] --> T["operator-review-trigger.yml"]
    T -->|首次运行成功| W["operator-review.yml"]
    C["PR 评论 /code-review chuan"] -->|核对触发名单| W
    D["Actions 手动输入 PR 编号"] --> W
    W --> S["scan 任务运行 fla_review.py scan"]
    S -->|PR 版本和静态候选| R["review 任务运行 fla_review.py report"]
    R -->|有可检视的新增行| M["DeepSeek 按 Skill 规则检视"]
    M --> H["生成 Actions 摘要"]
    H -->|开启发布| P["发布 PR 检视记录，有意见时附行评"]
    F["PR 或审批事件、手动或定时复查"] --> Y["codeowner-approval.yml"]
    Y --> G["codeowner_approval_gate.js"]
    P -.->|读取讨论和解决人| G
    G --> K["更新 Code Owner Approval 检查状态"]
```

1. **确定检视对象。** 自动入口按来源仓库、分支和提交 SHA 匹配唯一的开放 PR。评论入口先调用 [`npu_ci_authorization.js`](../.github/scripts/npu_ci_authorization.js) 的 `requireAuthorizedCiUser()`，从主仓默认分支读取 [`npu-ci-users.json`](../.github/npu-ci-users.json) 校验评论人，再取评论所在的 PR 编号。Actions 入口使用填写的 `pr`。三种入口均通过 `resolve_pr()` 获取 PR，记录目标分支、基线和当前提交 SHA。
2. **静态检查。** `scan()` 先运行 [`check_issue_coverage.py`](agents/skills/operator-review/scripts/check_issue_coverage.py) 校验规则覆盖情况，再用主线的 [`static_review.py`](agents/skills/operator-review/scripts/static_review.py) 检查临时目录中的 PR 代码。`review` 任务从 `needs.scan.outputs.info` 取得 PR 版本、候选数量和部分静态候选，通过 `REVIEW_INFO` 传入 `report()`。
3. **生成和发布。** `report()` 复核版本并在发布模式下去重。`annotated_diff()` 给可定位的新增行编号。没有可定位的新增行时跳过模型调用。`review` 任务从 `operator-review` 环境获取 `DEEPSEEK_API_KEY`。`ask()` 将 [`SKILL.md`](agents/skills/operator-review/SKILL.md)、[参考规则](agents/skills/operator-review/references)、选取的补丁和静态候选发送给 DeepSeek。`review_comments()` 将返回的编号还原为文件和行号。预览止于 Actions 摘要。正式发布且有行评时，脚本先将必需检查置为 `pending`，再通过 GitHub 发布检视。
4. **复查合入条件。** 审批事件由 [`codeowner-review-trigger.yml`](../.github/workflows/codeowner-review-trigger.yml) 传递 PR 编号。手动复查使用输入编号，定时复查由 `refreshDiscussions()` 筛选 PR。各入口最终调用 `evaluatePullRequest()`，读取目标分支的 [`CODEOWNERS`](../.github/CODEOWNERS)。`checkThreads()` 根据机器人身份和检视标记选出 Skill 行评，再用 GitHub GraphQL 分页核对讨论状态 `isResolved` 和解决人 `resolvedBy`，包括早期提交上的讨论。`computeActiveApprovals()` 单独统计有效审批。

| `Code Owner Approval / 2 designated reviewers` 状态 | 含义 |
| --- | --- |
| `pending` | 仍有行评未获负责人确认、PR 仍为草稿，或有效审批不足两人。 |
| `failure` | 读取规则或讨论时出错，或实际讨论数量与发布记录不符。检查日志并在修复后复查。 |
| `success` | 行评确认和两人审批要求均已满足。合入还需满足其他分支保护条件。 |

[CI 契约测试](../.github/workflows/ci-contract-tests.yml) 独立监听 PR 事件，首次创建、追加提交和重新打开 PR 时都会运行。它会执行上表的测试文件，不触发 DeepSeek 检视。

#### 如何处理同一个 PR 中的两条不同意见

假设小张提交了一个优化 GDN 算子分块计算的 PR。启用自动检视后，`FLA Operator Review` 使用 `operator-review` Skill 和 DeepSeek 发布了两条行评。小张在每条原始讨论下分别回复，并用 `@用户名` 通知目标分支全仓 `CODEOWNERS` 中的负责人（下称 Committer）。

**意见一合理，修改代码后请 Committer 复查。** 机器人指出，分块数按 `seqLen / blockSize` 向下取整会漏掉尾块。例如，序列长度为 130、块大小为 64 时，只会处理前 128 个元素。小张改用向上取整，为尾块增加越界保护，补充测试并推送新提交，然后在原行评下回复。

> `@用户名` 已修复尾块遗漏问题。长度为 130 的用例现在分成 3 块，最后一块只处理剩余的 2 个元素，测试已通过。请复查最新提交，确认后点击「已解决」。

**意见二不采纳，提供依据请 Committer 判断。** 机器人建议在算子内部增加输入类型校验。小张核对调用链，发现本例中所有入口都已经在调用算子前校验类型，于是在原行评下说明理由。

> `@用户名` 建议不重复校验。所有调用路径都经过上层类型检查，不支持的输入在进入算子前就会被拒绝。请查看所附的校验代码和异常输入测试，若认可这项说明，请点击「已解决」。

实际回复时，请把 `@用户名` 替换成负责人的 GitHub 账号，并附上对应的提交、代码行或测试结果链接。Committer 若不认可修复或解释，应在原讨论中说明还需补充什么。即使第一条已确认，只要第二条还没有 Committer 确认，PR 仍不能合入。

```mermaid
flowchart TD
    A["首次创建 PR，已开启自动检视"] --> B["运行 operator-review"]
    Q["名单内用户评论 /code-review chuan"] --> B
    P["手动运行 FLA Operator Review 并勾选 publish"] --> B
    B --> C{"有待确认的 Skill 行评吗？"}
    C -->|没有| K["检查两人审批及其他合入条件"]
    C -->|有| D{"这条意见合理吗？"}
    D -->|合理| E["修改代码、补充测试并推送提交"]
    D -->|不合理| F["说明不采纳原因并附上依据"]
    E --> G["在原行评下回复并通知 Committer"]
    F --> G
    G --> H{"Committer 认可修复或解释吗？"}
    H -->|否| I["按反馈修改代码或补充说明"]
    I --> G
    H -->|是| J["Committer 点击「已解决」"]
    J --> R["手动或每小时复查行评解决状态"]
    R --> L{"所有 Skill 行评都由 Committer 解决了吗？"}
    L -->|否| D
    L -->|是| K
    K --> M{"其余合入条件都满足了吗？"}
    M -->|否| N["等待审批或补齐其他条件"]
    N --> K
    M -->|是| O["允许合入 PR"]
```

**NPU CI 可以并行运行。** 行评只影响 PR 合入，不影响 NPU CI 的启动或重跑。

## ABI 兼容性

如果 PR 修改了算子 `def`、`aclnn` 接口入参类型、返回值、必选或可选属性，或修改了 `torch` 接口入参类型等可能导致 ABI 不一致的内容，必须由对应路径的 Code Owner 检视确认。GitHub 原生 Code Owners review 按变更文件路径执行这项要求。

需要重点关注的 ABI 风险区域：

- `fla/ops/**/op_host/*_def.cpp` 中的 `Input` / `Output` / `Attr` / dtype / format / required / optional 等定义
- `fla/ops/**/op_host/op_api/aclnn_*.h` 和 `aclnn_*.cpp` 中的 aclnn 接口签名、入参类型和返回相关声明
- `torch_custom/fla_npu/csrc/src/stable_*.cpp` 中的 dispatcher schema、适配函数及 ACLNN 调用
- `torch_custom/fla_npu/csrc/include/stable/**` 中的公共 ABI、boxed 参数与 tensor 描述符契约
- `torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py` 中的公共 Python 签名及参数转换

如果 PR push 了新 commit，相关 ABI 检视也应重新确认。

## NPU CI 门禁

常规 NPU 冒烟在第 05 项执行 Example/ST 和变更命中的单算子 ATK，不执行 GDN/KDA 模型用例或查询模型 CPU 标杆。ATK 只读本机 `atk-reference/main`，未命中时仅在内存计算，不创建 PR 缓存目录。[登记、缓存与复现](../tests/atk/smoke/README.md)。完整模型清单通过 Actions 的独立[模型回归任务](../ci/model_cases/README.md)手动执行，支持精确发布包版本、main 或 v26.10.0 及以上源码分支，以及面向这些分支的 PR 合并结果。

独立 PR 模型回归固定 GitHub 测试合并 SHA，并核对其父提交为启动时目标分支最新 HEAD 和 PR head，供 A2/A5 共用；运行期间 main 或目标版本分支继续合入，不会让本次快照结果失效。此入口始终只读 main CPU 标杆缓存，auto 未命中时仅在本次任务内存中计算，不回写共享缓存。它不改变下述常规 NPU CI 的门禁策略。

检查项的 context 名称、顺序和阶段映射统一维护在 `.github/scripts/npu_ci_checks.json`；触发、默认状态、结果发布、异常收敛和分支保护配置均读取这份定义。非默认目标分支按固定 base commit 读取其定义，尚未迁移的旧分支兼容读取原 workflow 中的 context。默认状态检查或写入异常时，workflow 失败，并尽力将当前及历史 NPU 状态写为 failure，使旧成功结果失效。

NPU 资源有限，`NPU CI` 不会由 PR 新建、重开或 push 新 commit 自动执行。发生这些事件时，默认状态 workflow 会给当前 head commit 写入以下 6 个 pending 状态，描述为“未执行”，并在 PR 评论区提示可请求 CI 触发名单中的账号触发：

1. `NPU CI / A2+A5 / 01 环境、wheel 与运行时契约`
2. `NPU CI / A2+A5 / 02 全量 OPP 构建`
3. `NPU CI / A2+A5 / 03 torch_custom wheel 与 OPP 布局`
4. `NPU CI / A2+A5 / 04 OPP 安装与 PyTorch 适配`
5. `NPU CI / A2+A5 / 05 GDR Example/ST`
6. `NPU CI / A2+A5 / 06 报告与 commit 校验`

一次触发固定并行验证 A2（`ascend910b`）和 A5（`ascend950`）。每个平台内部按顺序执行前 5 个分项；任一分项失败时，后续分项标记为未执行，不再继续运行。任一平台 job 失败后，Actions 会取消仍在排队或运行的另一平台 job，避免继续占用 NPU；汇总结果仍按失败收敛。可执行分项失败时，关键诊断会给出 `CI_STAGE=<分项>`、CI 模式和目标 SOC 对应的 `bash ci/run_ci_container.sh` 复现命令。两个 self-hosted job 只上传带平台、SOC、commit、Actions run 和 attempt 身份的分项及精度结果；GitHub-hosted 汇总 job 校验两平台结果后发布 6 个 aggregate context，其中第 6 项负责报告完整性和 PR commit 一致性。6 个 context 必须来自同一次 A2+A5 Actions run；任一平台缺席、任一已执行分项失败、后续分项未执行、精度未通过或报告身份不匹配，都不能满足门禁。

A5 job 使用 `self-hosted,linux,npu,ascend950,flash-linear-attention-npu-a5` 标签，不限制 CPU 架构，可由 x64 或 ARM64 原生 A5 runner 承接。一次触发仍只有 A2、A5 两个设备 job；A5 只选择一台匹配 runner，不增加第三项架构门禁。缺镜像时，首选 runner 的宿主机探测须找到至少一张健康、无进程且能取得 CI 锁的卡。两平台都复用本机镜像，镜像缺失时由正式任务按对应 Dockerfile 构建。A5 使用本机原生架构的 `fla-npu-ci:9.1.0-950` 镜像，配套 CANN 9.2.1、Python 3.12、PyTorch/torch_npu 2.12.0。

A2/A5 共用 Git 源码获取流程：首次 checkout 直连，失败后启用主机 `CI_PROXY_SCRIPT` 的 `proxyon` 并重试；fetch 目标分支和 PR head、补充浅克隆历史也有有限超时及代理重试。源码现场合并后、启动容器前，设备只读取本地 Git，核对 prepare 固定的 base/head SHA、已获取的分支 ref 及两个 commit 的合并祖先关系，不调用 GitHub API。运行中的远程 head 监控通过 Git ref 尽力查询，连接失败只告警并继续。PR 是否仍 open、非草稿、未合并及目标分支是否变化，由 GitHub-hosted prepare/finalize 检查；本地 Git 无法证明这些实时元数据，finalize 无法确认时不发布成功。

ATK 冒烟报告和平台结果 artifact 各自最多上传 4 次。上传失败后依次等待 10、30、60 秒，再用同名 artifact 重传已有文件。任意一次成功即继续，4 次均失败则该平台任务失败。ATK 冒烟报告的重试在清理临时文件前完成。保存冒烟缓存失败只记录告警，后续报告上传照常执行。

汇总端下载失败或双平台报告文件不齐全时采用相同重试策略，兼容仅重跑失败 job 时复用同一次 run 中另一平台的已有报告。汇总端仍校验报告内容、身份、精度和执行矩阵。

PR 合入前，当前 head commit 的 6 个 NPU 状态和自动执行的 `CI 契约测试` 必须全部成功；当 PR 更新 commit 后，旧 commit 上的 CI 成功状态自动失效，需要 CI 触发名单中的账号重新触发 NPU CI。

常规冒烟重新触发时会在运行时校验逐条结果缓存。CI 在复用已成功的定向编译诊断或等待已有任务前，还会读取该任务的运行信息，确认目标分支及 base commit 与本次请求一致；无法确认时启动新验证。最终发布结果前再次检查 PR 状态和 head/base，运行期间目标分支切换或 base commit 更新会使本次结果失效。

默认分支的 [`.github/npu-ci-users.json`](../.github/npu-ci-users.json) 独立维护可触发用户名；仓库读写权限不直接赋予触发权。默认评论分发和新版手动执行均校验初次触发人的名单，PR 自身修改名单不会授予权限。

Actions 重跑权限由 GitHub 平台控制。新版 CI 重跑仍检查 PR 状态及固定 head/base/workflow 版本。目标 workflow 支持完整四个 `expected_*` 输入时，评论触发自动携带快照，版本未变化时可使用 `Re-run all jobs`。新版 Actions 手动首次默认不填快照；此类运行重新执行 prepare（`Re-run all jobs` 或 prepare 失败后重跑）会被拒绝，应新建 `Run workflow`，避免取到新的 head。`Re-run failed jobs` 若复用已成功的 prepare，则可正常重试，设备仍离线检查原固定源码版本，finalize 再检查当前 PR 状态；旧 workflow 的重跑行为保持原样。

默认评论入口和新版 CI 会检查非 Markdown 的 `ci/` 或 `.github/` 变更：只有 PR 创建者（`pr.user.login`）具有该仓库 Admin 权限才允许执行，否则门禁直接失败。PR 作者无需位于 CI 触发名单，初次触发人仍须在名单中：名单内只读用户在新版 CI 中可以触发 Admin 作者的 PR，名单内 Admin 不能替非 Admin 作者放行 CI 修改。文件检测读取完整列表并检查重命名两侧；列表不完整、作者权限读取失败均拒绝。纯 CI 文件变更检测本身不新增编译规则。

新版 CI 设备上的 A2/A5 一律使用当前 PR 合并结果中的 `ci/`，不再检出或叠加可信 CI 目录。Actions 调度、鉴权与最终状态发布仍固定为所选 workflow commit，不执行 PR 的 Actions 控制脚本。

默认评论入口和新版手动执行的权限要求如下，CI 名单不会授予 GitHub 平台权限：

| 触发入口 | 所需权限 |
| --- | --- |
| PR 评论 `/run-npu-ci`、`/package` | 默认分支 `.github/npu-ci-users.json` 名单；不要求仓库 write/Admin 权限 |
| 新版 NPU CI / Package Build 的 Actions 页面、CLI 或 REST 手动分发 | 默认分支 CI 名单，并具备 GitHub 平台要求的仓库 write 权限 |

`/package` 与 `/run-npu-ci` 共用名单校验，名单始终从默认分支读取，PR 或出包分支中的名单不能自行授权。Package 执行门禁同时校验原评论请求人；手动分发只校验实际触发者，不接受冒用 `requested_by`。两个入口均保留独立的 CI 修改作者规则：涉及 `ci/` 或 `.github/` 非 Markdown 修改时，PR 作者必须是仓库 Admin，触发人仍只需在名单中。

GitHub 要求[手动运行 workflow 的用户具有仓库 write 权限](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)；REST 的 fine-grained token 还须具有 `Actions: write`，classic PAT 或 OAuth token 须具有 `repo` scope，见[分发 API 权限要求](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event)。涉及 CI 文件修改时，默认评论入口和新版 workflow 均要求 PR 作者具有仓库 Admin 权限。

1. 在 GitHub `Actions` 页面选择 `NPU CI`，将 `Branch` 设为 PR 当前目标分支，点击 `Run workflow`，填写 PR 编号和 `quick/full` 模式；正式门禁请求不填写 `ops`，仅在定向诊断时填写 `ops`。
2. 在 PR 评论区发送命令：

```text
/run-npu-ci
/run-npu-ci quick
/run-npu-ci full
/run-npu-ci quick debug
/run-npu-ci quick ops=causal_conv1d,chunk_bwd_dv_local
/run-npu-ci quick debug ops=causal_conv1d,chunk_bwd_dv_local
```

`debug` 是可选的日志调试参数，不改变 `quick/full` 或算子选择；省略模式时仍为 `quick`。
不设置时保持原有日志输出与保留方式。设置后仅在清理前将本次已有的原始 CI 日志
和 `dist/fla-npu-build.log` 保存为独立 artifact，保留 7 天；控制台输出和构建参数不变。
Actions 手动触发入口提供同名布尔输入，默认关闭。旧目标分支尚未声明该输入时，
显式 `debug` 请求会提示不支持，不会静默丢弃参数。
调试请求不复用已完成的成功结果，以便生成本次日志；已有同模式、同算子范围的调试运行
处于排队或执行中时仍避免重复启动。

默认评论入口和新版 CI 仅接受 open、未合并且非草稿的 PR，目标分支必须受 GitHub 分支保护。`NPU CI` 的 workflow 文件位于该目标分支的 `.github/workflows/ci.yml`。默认分支上的 `NPU CI 评论分发` workflow 校验请求人后，通过 `workflow_dispatch.ref` 启动 PR 当前目标分支（`pr.base.ref`）上的 `ci.yml`，不支持 `ci_ref` 或 `branch` 覆盖。新版 CI 的 Actions 页面、CLI 和 REST 手动分发也必须选择 PR 当前目标分支。

评论分发读取目标分支 workflow 声明的输入，仅发送其支持的参数；旧分支无需更新 CI 或声明新版契约即可触发。分发器按目标声明自动附带支持的 `expected_*` 版本快照，由目标 prepare 校验，用户无需手填。

名单及 CI 修改作者 Admin 规则在默认评论入口校验，旧分支仍执行自己的权限检查和 CI 流程。例如旧 workflow 仍要求 `requested_by` 为 Admin 时，默认入口通过后也须满足该要求；不会自动获得新版名单、快照或重跑行为。

带 `ops=` 的触发是编译定向诊断：只顺序执行第 01 项环境契约和第 02 项指定算子 OPP 构建，不执行 GDR 精度或后续安装分项；它只发布 `NPU CI / A2+A5 / 定向诊断`，不会写入或覆盖 01-06 正式门禁状态。用于合入门禁的运行必须省略 `ops`。

如果当前 commit 的 6 个 aggregate context 已由同一次 A2+A5 run 通过，重复触发会被跳过，不会再次占用 NPU。同一 PR 的触发通过 workflow concurrency 串行化；同一 commit 已有 A2+A5 NPU CI 处于排队或运行中时，重复评论只会更新机器人评论为“已在运行”，不会启动新的 runner job。runner 宿主机还会用 `/tmp/fla-npu-ci-npu-<id>.lock` 对物理 NPU 加锁，避免多个任务抢同一张卡。

仓库管理员应将上述 6 个 context 和 `CI 契约测试` 都配置为 `main` 分支必需状态检查。分项 context 使用带 `A2+A5` 的独立名称，避免旧版状态或 A2-only 历史成功状态被误认为已经覆盖当前门禁。`CI 契约测试` 在普通 GitHub-hosted runner 上自动执行 Python、Node 状态发布逻辑及分阶段调度测试，用于保护 CI 代码本身。

NPU CI 的 self-hosted runner、Docker 镜像、`--privileged`、触发方式和排障步骤见 [`Fla-npu仓CI部署教程.md`](Fla-npu仓CI部署教程.md)。

## 强行合入

`weinachuan` 的强行合入权限需要在 GitHub 分支保护中配置 PR bypass allowance。仓库管理员可使用以下脚本应用 `main` 分支保护：

```sh
GITHUB_TOKEN=<admin-token> scripts/github/apply_branch_protection.sh main
```

该 token 需要具备仓库 administration 写权限。脚本会要求上述 6 个 NPU CI 分项状态和 `CI 契约测试` 都通过，并配置 2 个 approval、Code Owners review、stale review dismiss、Admin 也必须遵守分支保护，以及仅 `weinachuan` 具备 bypass。
