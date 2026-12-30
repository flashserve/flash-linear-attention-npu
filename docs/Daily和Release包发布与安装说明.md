# Daily 和 Release 包发布与安装说明

Daily 将 A2、A3、A5 的 ARM 和 x86 包上传到 staging 桶。下游同步后，可从 [DevCloud 构建目录](https://ascend.devcloud.huaweicloud.com/artifactory/ascend-pypi/nightly/flash-linear-attention-npu/) 下载。原[华为云镜像](https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/)保留 `main` 和版本分支的最新构建，以及版本分支通过回归的历史包。

## 1. 发布渠道与流程

| 渠道 | 写入条件 | 目录 |
| --- | --- | --- |
| Daily 构建 | 每个 wheel 编译和 CPU 安装验证通过 | staging 桶的 `nightly/flash-linear-attention-npu/`，所有分支和机型平铺 |
| Daily 最新构建 | `main` 和入选版本分支的每个 wheel 编译和 CPU 安装验证通过 | 原镜像 `nightly/<项目>/latest/` |
| Daily 历史归档 | 版本分支安排了 ATK，同组包齐全且计划内回归通过 | 原镜像 `nightly/<项目>/`，即 `latest/` 的父目录 |
| Release | 指定版本并开启发布开关后手动触发 | GitHub Releases 和[镜像正式目录](https://mirrors.huaweicloud.com/ascend/repos/pypi/) |

版本 Daily 和主线 Daily 各自按北京时间当天 01:45 的源码截点构建，可单独触发和重跑。Release 构建指定版本分支的最新提交。触发步骤、机器分工和仓库变量见 [CI 发布说明](../ci/publish/README.md)。

Release 可以沿用版本号重新发布。OBS 中没有同名包时直接上传，已有同名包且大小和 ETag 与本地文件一致时跳过上传，否则覆盖同名对象。上传后再次核对大小和 ETag，校验失败时任务报错。重新下载同版本包时，建议核对 GitHub Release 附件中的 `SHA256SUMS`。

### 构建与回归流程

版本 Daily 只构建计划内尚未正式发布的版本分支。主线 Daily 仅构建 `main` 的六个包，完成 CPU 验证和两路上传后结束。Release 只选 `RELEASE_VERSION` 对应的版本分支。

Daily 和 Release 都在生成计划时锁定 CANN 9.3.0 的最新快照。各架构使用同一个镜像完成本次编包、CPU 安装验证和真机回归。快照未变化时可复用已验证的镜像，详见 [CANN 环境](../ci/publish/README.md#cann-环境)。

Daily 由 ARM 主机编译 A2、A3，空闲的 ARM 辅机编译 A5，x86 机器编译三个平台。计划阶段辅机不可用时，A5 ARM 交给 ARM 主机。每个 wheel 通过版本、架构、CPU 安装和 SHA-256 校验后立即进入上传队列。

入选 `v26.12.0` 时，ARM 主机优先构建 A2 包，x86 优先构建 A5 包。两机分别安装本地包，用全部可用的匹配 NPU 按历史耗时均衡执行 ATK，完成后独立输出结果。首包构建或冒烟失败时仍继续其余包。镜像上传与冒烟并行，上传失败计入最终状态。

版本 Daily 的模型回归默认关闭，可按星期启用。Release 每次都执行模型回归和全量 ATK，回归期间继续编译其余包。模型回归跳过或失败时仍执行计划内的 ATK。

Daily 先查询新站已发布的同名包。文件大小和 ETag 均匹配时复用，否则按原文件名上传到 staging 桶。工作流校验源端对象，公开下载取决于下游同步。

Daily 的两路上传和本地回归独立执行。单路上传失败会导致工作流报错，其他队列继续执行。`main` 和入选的版本分支（如 `v26.12.0`）分别更新 `latest/`，无需等待回归。冒烟失败时仍保留已更新的包。`main` 不写入历史目录。

历史归档按分支分为两组。A2 ARM 通过后放行 A2、A3 双架构共四个包。A5 x86 通过后放行 A5 双架构共两个包。如果某组缺包、缺少报告，或计划内的模型回归、ATK 有一项失败，则跳过该组的历史归档。另一组可独立归档。

```mermaid
flowchart TD
    P["独立选择版本 Daily、主线 Daily 或 Release"] --> A["锁定提交、CANN 快照和机器分工，分别编包"]
    A --> C{"单个 wheel 编译与 CPU 安装验证通过？"}
    C -->|否| F["记录失败并继续其他包"]
    C -->|是| V["记录构建清单和 SHA-256"]
    V -->|Daily 全部分支| D["上传 staging 桶的平铺目录"]
    D -.->|异步同步，流水线不等待| DC["DevCloud 构建目录"]
    V -->|Daily 全部分支| L["更新原镜像 latest"]
    V -->|Release| R["上传正式目录"]
    V -->|需要回归的 A2 ARM 或 A5 x86| H["安装本机 wheel，按计划执行回归"]
    H -->|Daily 有 ATK 的版本分支| S["本机冒烟结束，独立输出结果"]
    S --> T["Actions 上传本机冒烟报告"]
    S -->|成功或失败都继续| B["本机继续编译分配到的其余版本包"]
    B --> J["汇总全部构建和两路上传状态"]
    D --> J
    L --> J
    J -->|主线 Daily| END_MAIN["输出六包构建和上传结果"]
    J -->|版本 Daily| G{"该组构建完整且回归通过？"}
    G -->|通过| KEEP["各原构建机上传到 latest 的父目录，核对 OBS 大小和 ETag"]
    G -->|失败或缺少报告| SKIP["跳过该组历史归档，保留已更新的 latest"]
```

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

将 `DAILY_DATE` 改为实际构建日期。以下命令从 DevCloud 的同一目录选择 `main` 或版本分支的构建包。

```sh
DAILY_DATE=20261102
BUILDS=https://ascend.devcloud.huaweicloud.com/artifactory/ascend-pypi/nightly/flash-linear-attention-npu/

# main
python -m pip install --upgrade --no-deps --no-index --find-links "$BUILDS" \
  "flash-linear-attention-npu-a2==0.dev${DAILY_DATE}"

# v26.12.0
python -m pip install --upgrade --no-deps --no-index --find-links "$BUILDS" \
  "flash-linear-attention-npu-a2==26.12.0.dev${DAILY_DATE}"
```

指定 `.dev日期` 时 pip 会接受开发版本，并匹配该日期下的本地版本（`+` 后的部分），无需写完整提交号。同一天有多次不同提交构建时，pip 按版本号排序，SHA 不代表构建时间先后。复现特定构建时请指定完整版本号。

### 3.3 从 latest 安装 Daily 构建包

`latest/` 提供通过编译和 CPU 安装验证的 `main` 和版本分支包，可能尚未通过真机冒烟。需要回归通过的版本分支包时使用下一节的历史目录。以下以 A2 为例，安装 `main` 时使用 `==0.*`，安装 `v26.12.0` 时使用 `==26.12.0.*`。

```sh
python -m pip install --pre --force-reinstall --no-cache-dir --no-deps --no-index \
  --find-links https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/flash-linear-attention-npu-a2/latest/ \
  "flash-linear-attention-npu-a2==26.12.0.*"
```

这里使用 `--force-reinstall`，确保同日切换提交时也安装 `latest` 当前提供的包；`--no-index` 将候选包限定为该目录。

DevCloud 构建目录和 `latest/` 都直接列出 wheel，使用 `--find-links`。历史目录使用 `--extra-index-url` 指向索引根，pip 会在其后追加项目名。参见 [pip 包来源与索引选项](https://pip.pypa.io/en/stable/cli/pip_install/#finding-packages)。

### 3.4 从历史目录安装版本分支包

以下命令从 A2 历史目录按版本号选择最新的 `v26.12.0` 开发版。旧流程写入的历史包仍可能存在，切换前的包请另行核对回归结果。

```sh
python -m pip install --upgrade --pre --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
  "flash-linear-attention-npu-a2>=26.12.0.dev0,<26.12.0a0"
```

### 3.5 固定到某次提交

将示例日期和 SHA 替换为实际版本。

```sh
# main 构建包
python -m pip install --no-deps --no-index \
  --find-links https://ascend.devcloud.huaweicloud.com/artifactory/ascend-pypi/nightly/flash-linear-attention-npu/ \
  "flash-linear-attention-npu-a2==0.dev20261102+main.fb3d47d"

# 版本分支历史包
python -m pip install --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
  "flash-linear-attention-npu-a2==26.12.0.dev20261102+ea56c7a"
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

DevCloud 平铺存放各项目的 wheel。原镜像按项目存放，每个分支、每种架构分别更新 `latest/`。同名同内容直接复用，同名不同内容直接覆盖。确认新包大小和 ETag 后才清理对应旧日期的包。若存在更晚日期或同日不同提交的包，任务会报错并保留原包。镜像同步可能有延迟。
