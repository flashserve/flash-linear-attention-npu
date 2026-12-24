# Daily 和 Release 包发布与安装说明

Daily 用于日常验证，只发布到华为云内源镜像的 [nightly/](https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/)；Release 用于正式交付，同时发布到 GitHub Releases 和[镜像正式目录](https://mirrors.huaweicloud.com/ascend/repos/pypi/)。

## 1. 发布渠道与流程

| 包类型 | 调整前 | 调整后 | 触发方式 |
| --- | --- | --- | --- |
| Daily | GitHub Releases | 华为云镜像 `pypi/nightly/`，安排 ATK 的版本分支还写入 `latest/` | 每天北京时间 06:00 定时触发，也可手动触发 |
| Release | GitHub Releases | GitHub Releases、华为云镜像 `pypi/` | 设置版本号并开启发布开关后手动触发 |

Daily 按北京时间当天 05:45 的源码截点构建 `main` 和计划内尚未正式发布的版本分支。定时任务使用 UTC 前一天 22:00 的 Cron 表达式，手动触发沿用相同截点。Release 构建指定版本分支的最新提交。手动触发步骤和仓库变量见 [CI 发布说明](../ci/publish/README.md)。

Release 可以沿用版本号重新发布。OBS 中没有同名包时直接上传，已有同名包且大小和 ETag 与本地文件一致时跳过上传，否则覆盖同名对象。上传后再次核对大小和 ETag，校验失败时任务报错。重新下载同版本包时，建议核对 GitHub Release 附件中的 `SHA256SUMS`。

### 构建与回归流程

ARM 和 x86 各自处理发布计划中的分支。Daily 只选 `main` 和尚未正式发布的版本分支。Release 只选 `RELEASE_VERSION` 对应的版本分支，`main` 仅提供工作流和测试脚本。

Daily 和 Release 都在生成计划时锁定 CANN 9.3.0 的最新快照。各架构使用同一个镜像完成本次编包、CPU 安装验证和真机回归。快照未变化时可复用已验证的镜像，详见 [CANN 环境](../ci/publish/README.md#cann-环境)。

每台机器优先为各分支编译回归用包，ARM 先编 A2，x86 先编 A5。每个 wheel 通过版本、架构、CPU 安装和 SHA-256 校验后立即进入 OBS 上传队列。回归用包同时进入本机的回归队列，直接安装已校验的本地文件，无需等待其他包、另一台机器、OBS 上传或镜像同步。

同机的回归按分支依次用卡，期间继续编译和上传其余档位的包。Daily 按配置的星期执行模型回归，当前仅对入选的 `v26.12.0` 执行全量 ATK。Release 每次都执行模型回归和全量 ATK。模型回归跳过或失败时仍执行计划内的 ATK。

Daily 按分支汇总两台机器的结果。A2 ARM 负责 A2、A3 的 ARM 和 x86 共四个包，A5 x86 负责 A5 的 ARM 和 x86 两个包。两组独立处理。计划内的模型回归或 ATK 任一失败，都会回滚对应组的 `latest/`，并将工作流标记为失败。

```mermaid
flowchart TD
    D["Daily · 定时或手动<br/>main 和尚未正式发布的版本分支"] --> P["锁定分支、提交、CANN 快照和回归计划"]
    R["Release · 手动<br/>仅指定版本分支"] --> P
    P --> A["ARM · 各分支优先编译 A2<br/>再编译 A3、A5"]
    P --> X["x86 · 各分支优先编译 A5<br/>再编译 A2、A3"]
    A --> C["每个 wheel 在本机独立校验"]
    X --> C
    C -->|通过| U["上传构建产物，按计划写入 latest 并保留旧包"]
    C -->|需要回归的 A2 ARM 或 A5 x86| H["本机锁定设备并安装该 wheel"]
    H --> T["按计划执行模型和 ATK 回归"]
    C -->|失败| F["记录失败并继续其他包"]
    U --> S["汇总两台机器的构建、上传及回归报告"]
    T --> S
    F --> S
    S -->|Release 或 Daily 未安排 ATK| REPORT["报告结果，不更新 latest"]
    S -->|Daily 有 ATK 的版本分支| G{"该组的回归和上传校验是否通过？"}
    G -->|通过| KEEP["原构建机保留通过的包，清理旧版"]
    G -->|失败或缺少报告| ROLLBACK["仅回滚该组 latest<br/>删除新增包，从原构建机重新上传同名旧包<br/>保留父目录构建产物"]
```

此前安装 Daily 需要从 GitHub Release 选择附件、下载 wheel 再安装。现在可直接用 pip 从镜像选择包、分支和日期。

## 2. 先选择机型

| NPU 产品 | pip 包名 | 镜像项目目录名 |
| --- | --- | --- |
| A2 | `flash-linear-attention-npu-a2` | `flash-linear-attention-npu-a2/` |
| A3 | `flash-linear-attention-npu-a3` | `flash-linear-attention-npu-a3/` |
| A5 | `flash-linear-attention-npu-a5` | `flash-linear-attention-npu-a5/` |

以下命令以 A2 为例。A3 / A5 同时替换包名和 URL 中的 `a2`。pip 根据运行环境自动匹配 Linux ARM（`aarch64`）或 x86（`x86_64`）的 wheel；无需手动修改 CPU 后缀。当前 wheel 使用 `manylinux_2_34` 平台标签，需要兼容的 Linux 环境。

安装前准备与 CANN、Python 配套的 `torch`、`torch_npu`、`triton-ascend` 及其他运行时依赖，并加载 CANN 的 `set_env.sh`。下面使用 `--no-deps`，不会安装或调整依赖。每个环境选择与机器匹配的一个 NPU 包。

## 3. 安装命令

### 3.1 安装正式 Release

正式目录不带 `nightly`。以下以 `26.9.1` 为例，使用其他正式版本时替换版本号：

```sh
python -m pip install --upgrade --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/ \
  "flash-linear-attention-npu-a2==26.9.1"
```

固定正式版本也适用于从 Daily 切换回 Release。正式 wheel 同时可从 [GitHub Releases](https://github.com/flashserve/flash-linear-attention-npu/releases) 下载后本地安装。

### 3.2 按日期安装 Daily（无需知道 SHA）

`20261102` 只是日期示例；将 `DAILY_DATE` 改为镜像中实际存在的构建日期。日期按北京时间每天更新。

```sh
DAILY_DATE=20261102

# main
python -m pip install --upgrade --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
  "flash-linear-attention-npu-a2==0.dev${DAILY_DATE}"

# v26.10.0
python -m pip install --upgrade --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
  "flash-linear-attention-npu-a2==26.10.0.dev${DAILY_DATE}"
```

指定 `.dev日期` 时 pip 会接受开发版本，并匹配该日期下的本地版本（`+` 后的部分），无需写完整提交号。同一天有多次不同提交构建时，pip 按版本号排序，SHA 不代表构建时间先后。使用下一节的 `latest/` 前请核对工作流结果。

### 3.3 从 latest 安装 Daily 版本分支包

`main` 和未安排 ATK 的分支只上传到项目父目录，可按上一节指定版本安装。安装 `latest/` 中的版本分支包前，请先确认对应 Daily 工作流的冒烟和清理结果。以 A2 的 `v26.12.0` 为例：

```sh
python -m pip install --pre --force-reinstall --no-cache-dir --no-deps --no-index \
  --find-links https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/flash-linear-attention-npu-a2/latest/ \
  "flash-linear-attention-npu-a2==26.12.0.*"
```

这里使用 `--force-reinstall`，确保同日切换提交时也安装 `latest` 当前提供的包；`--no-index` 将候选包限定为该目录。

**为什么这里使用 `--find-links`？** `--extra-index-url` 需要索引根，pip 会在其后追加项目名；当前 `latest/` 已经是直接列出 wheel 的文件目录。因此常规镜像安装继续使用 `--extra-index-url .../nightly/`，只从 `latest/` 取包时使用 `--find-links`。不能把 `.../<项目名>/latest/` 直接作为 `--extra-index-url`。参见 [pip 包来源与索引选项](https://pip.pypa.io/en/stable/cli/pip_install/#finding-packages)。

### 3.4 继续使用 extra-index-url，自动选择最新日期

如果不要求限定在 `latest/`，以下命令从历史目录按版本号选择最新日期：

```sh
# main
python -m pip install --upgrade --pre --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
  "flash-linear-attention-npu-a2==0.*"

# v26.10.0：仅匹配开发版本，不选正式版或旧的 26.10.0+... 包
python -m pip install --upgrade --pre --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
  "flash-linear-attention-npu-a2>=26.10.0.dev0,<26.10.0a0"
```

`--pre` 允许选择 Daily 开发版本。上述命令不会进入 `latest/` 子目录；同日多提交的选择仍遵循版本排序。

### 3.5 固定到某次提交

需要复现环境时，写入完整版本。以下日期和 SHA 为格式示例，应替换为镜像中实际发布的版本：

```sh
# main
python -m pip install --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
  "flash-linear-attention-npu-a2==0.dev20261102+main.fb3d47d"

# v26.10.0
python -m pip install --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
  "flash-linear-attention-npu-a2==26.10.0.dev20261102+ea56c7a"
```

安装后可查看实际版本：

```sh
python -m pip show flash-linear-attention-npu-a2
python -c "import fla_npu; print('ok')"
```

## 4. 命名与目录

| 类型 / 分支 | 版本格式 | 示例 |
| --- | --- | --- |
| Release | 正式版本号 | `26.9.1` |
| main Daily | `0.dev日期+main.<SHA前7位>` | `0.dev20261102+main.fb3d47d` |
| v26.10.0 Daily | `26.10.0.dev日期+<SHA前7位>` | `26.10.0.dev20261102+ea56c7a` |

日期为北京时间 `YYYYMMDD`；SHA 严格取对应完整提交号的**前 7 位**，不额外增加 `g` 前缀。main 不借用版本分支的基础版本号。wheel 文件名中的项目名使用下划线，pip 包名和镜像目录使用连字符；文件名版本与 wheel 内部版本一致。

完整文件名示例：

```text
flash_linear_attention_npu_a5-0.dev20261102+main.fb3d47d-py3-none-manylinux_2_34_x86_64.whl
flash_linear_attention_npu_a5-26.10.0.dev20261102+ea56c7a-py3-none-manylinux_2_34_x86_64.whl
```

镜像根地址为 `https://mirrors.huaweicloud.com/ascend/repos/pypi/`。以下展开 A2；A3 / A5 结构相同，只替换平台名称。历史目录中的其他日期已省略：

```text
pypi/
├── flash-linear-attention-npu-a2/                 # 正式 Release
├── flash-linear-attention-npu-a3/
├── flash-linear-attention-npu-a5/
└── nightly/
    ├── flash-linear-attention-npu-a2/
    │   ├── flash_linear_attention_npu_a2-0.dev20261102+main.fb3d47d-py3-none-manylinux_2_34_aarch64.whl
    │   ├── flash_linear_attention_npu_a2-0.dev20261102+main.fb3d47d-py3-none-manylinux_2_34_x86_64.whl
    │   ├── flash_linear_attention_npu_a2-26.12.0.dev20261102+ea56c7a-py3-none-manylinux_2_34_aarch64.whl
    │   ├── flash_linear_attention_npu_a2-26.12.0.dev20261102+ea56c7a-py3-none-manylinux_2_34_x86_64.whl
    │   └── latest/
    │       ├── flash_linear_attention_npu_a2-26.12.0.dev20261102+ea56c7a-py3-none-manylinux_2_34_aarch64.whl
    │       └── flash_linear_attention_npu_a2-26.12.0.dev20261102+ea56c7a-py3-none-manylinux_2_34_x86_64.whl
    ├── flash-linear-attention-npu-a3/
    │   └── latest/
    └── flash-linear-attention-npu-a5/
        └── latest/
```

`nightly/<项目>/` 保留构建产物。对于安排 ATK 的版本分支，新包编译校验通过后同时写入 `latest/`，冒烟期间新旧包可能并存。不要将候选包已出现视为冒烟通过。

同组回归和上传校验通过后，ARM 和 x86 构建机分别保留本机通过的 wheel，再清理对应旧版。Daily 版本号不变。同名同内容的包直接复用。同名不同内容时，先确认本机保留的旧包与 `latest/` 的大小和 ETag 一致，再覆盖。缺少匹配副本时保留原包并报错。

回归失败、报告缺失或上传校验失败时，仅回滚受影响组的 `latest/`。原构建机删除本轮新增包，从本地重新上传被覆盖的同名旧包。父目录保留构建产物。回滚失败时自动重试 3 次，重跑全部任务可继续恢复。已标记通过的包即使状态记录清理失败，重跑时也只清理记录。镜像同步可能有延迟。

## 5. 调整后的优点

1. **渠道清楚**：Daily 集中到镜像，GitHub Releases 保留正式交付入口。
2. **安装方便**：支持 pip 按分支、日期或完整版本安装，适合脚本和容器部署。
3. **方便追溯**：Daily 名称同时包含日期和提交号；历史目录保留旧包，便于复现。
4. **便于回滚**　根据两个平台的冒烟结果分别保留或回滚本轮 `latest/`。
