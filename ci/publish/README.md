# Daily 和 Release 构建与回归

| 入口 | 触发方式 | 模型回归 | 全量 ATK |
| --- | --- | --- | --- |
| [FLA NPU Daily](../../.github/workflows/Nightly-CI-Version-pipeline_fla.yml) | 每天北京时间 06:00，或手动运行 | 按仓库变量指定的星期执行 | 仅限入选的 `v26.12.0` |
| [FLA NPU Release](../../.github/workflows/release.yml) | 每月由维护者手动运行 | 每次 | 每次 |

## 手动触发

工作流合入 `main` 后，在仓库的 [Actions](https://github.com/flashserve/flash-linear-attention-npu/actions) 页面操作。两个入口都选择 `main` 作为工作流分支，无需填写额外参数。

### Daily

1. 在 Actions 左侧选择 **FLA NPU Daily**，点击 **Run workflow**。
2. 在 **Branch** 中选择 `main`，再次点击 **Run workflow** 确认。

**手动 Daily 会上传 OBS。** 它与定时任务使用相同的北京时间 05:45 源码截点、回归计划和 `latest/` 规则。关闭定时开关后仍可手动执行。

### Release

1. 在[仓库变量](#仓库变量)中设置 `RELEASE_VERSION`（例如 `26.11.0`），将 `RELEASE_ENABLED` 设为 `true`。
2. 在 Actions 左侧选择 **FLA NPU Release**，点击 **Run workflow**。
3. 在 **Branch** 中选择 `main`，再次点击 **Run workflow** 确认。工作流会锁定版本分支（例如 `v26.11.0`）的最新提交来编包。

**查看结果**　Daily 和 Release 都可以在本次运行的 **Summary** 查看上传、模型和 ATK 结果，在 **Artifacts** 下载各平台报告。

## 仓库变量

在 **Settings → Secrets and variables → Actions → Variables** 中设置。

| 变量 | 作用 |
| --- | --- |
| `DAILY_MIRROR_SCHEDULE` | 设为 `enabled` 开启 Daily 定时任务 |
| `DAILY_MODEL_WEEKDAY` | `1` 到 `7` 对应周一到周日，`0` 或留空关闭 Daily 模型回归 |
| `RELEASE_ENABLED` | 设为 `true` 允许手动运行 Release |
| `RELEASE_VERSION` | 填正式版本号，例如 `26.11.0`，对应分支 `v26.11.0` |

切换到 Actions 定时运行前，先停用原主机上同一时段的出包任务，避免重复执行。

## 共用流程

两个入口都调用 [build-regression.yml](../../.github/workflows/build-regression.yml)。[构建与回归流程图](../../docs/Daily和Release包发布与安装说明.md#构建与回归流程)展示了六包校验、并行上传和本地回归的执行顺序。

### Daily 上传和冒烟

每个 wheel 通过构建和 CPU 安装校验后立即上传到 `nightly/<项目>/`。`main` 和没有安排 ATK 的分支只写这个目录。安排了 ATK 的版本分支同时写入 `latest/`，保留旧包直到两台机器结束。冒烟期间新旧版本可能同时可见。

| 同一分支的冒烟结果 | 负责的 latest 包 |
| --- | --- |
| A2 ARM | A2、A3 各自的 ARM 和 x86 包，共 4 个 |
| A5 x86 | A5 的 ARM 和 x86 包，共 2 个 |

两个组独立处理。目标机回归通过且组内所有包的上传记录、大小和 ETag 校验一致后，才清理对应的回滚记录和旧版。冒烟失败、报告缺失或整组校验失败时，只回滚该组的 `latest/`，保留父目录构建产物。

- Daily 版本号和文件名保持不变。同名同内容的已发布包直接复用。同名不同内容时，先将旧包复制到 `nightly/<项目>/rollback/`，校验大小和 ETag 后立即覆盖 `latest/`。复制或校验失败时保留旧包并报错。仍拒绝日期回退和同日同分支同架构的不同文件名。
- 首次写入时先记下候选包的大小和 ETag。回滚时删除新增包，恢复被覆盖的同名旧包。发现无关内容或更新轮次的记录时停止操作并报错。
- 单个包回滚失败后分别等待 1、2、4 秒重试，共额外重试 3 次。仍失败时查看 `finalize` 日志，重新运行全部任务。新一轮先恢复未完成的记录，再发布新候选包。未收到上传报告时也能按计划中的包名恢复。

Daily 发布账号需要在项目路径下列举、写入和删除对象，并能读取 `latest/` 和 `rollback/` 中的对象以执行 OBS 服务端复制。流水线通过同一并发组串行发布，避免同时改写同一包。

A2、A5 都可以选用空闲且健康状态为 `OK` 或 `Warning` 的匹配设备。A2 固定机器仍限 3、4 卡，每台机器最多锁定两张卡。

### CANN 环境

Daily 每次生成计划时从 `obs://ascend-cann-open/version_combo_snapshot/9.3.0/latest/` 读取 CANN 9.3.0 最新快照，将版本、各包的 ETag 和大小写入环境变量 `PLAN_JSON`。ARM 从 `run/aarch64-linux/` 取 toolkit 和 910b-ops，x86 从 `run/x86_64-linux/` 取 toolkit 和 950-ops。任一端缺包时每隔 20 秒重查一次，共尝试三次。仍未配齐、下载内容与计划不符或镜像构建失败时停止本次任务，不回退到其他目录或版本。

Daily 需要本机 Docker BuildKit。它以现有 CI 镜像为基础构建独立的 `fla-npu-nightly:arm` 或 `fla-npu-nightly:x86`。基础镜像 ID、构建文件、取包地址或本机安装包标识变化时重建。Release 直接使用原有 CANN 9.2.1 镜像，不查询 Nightly 源。

Daily 先用临时标签构建候选镜像，核对快照标识、默认入口和 Python 工具链后再切换本机的 Daily 标签。下载、构建或检查失败时保留原标签，本次任务报错退出。安装包随临时目录清理。

每次 Daily 环境检查通过后，任务尝试删除已失去标签的上一版镜像，并重试回收带本架构 `fla.cann.daily` 标记的无标签镜像。保留基础镜像、当前镜像、有其他标签的镜像及容器仍在使用的镜像。Buildx 只回收描述含 `fla-npu-daily-cann-install` 且超过 48 小时未使用的构建缓存。清理失败时记录警告，不扩大清理范围。Release 跳过以上清理。

Daily 的容器入口和登录脚本通过 `/usr/local/Ascend/cann` 加载当前工具链。新建或复用镜像后，编包前先通过默认入口启动 `bash -lc`，检查 `ASCEND_HOME_PATH` 和 `bisheng`。此检查不占用 NPU。若真机在 `set_device` 阶段报 `E30009`，请按设备日志核对被拒绝的软件包，选择与驱动、固件及设备签名要求配套的官方发行包，在相同设备上先验证初始化，再复测算子。

每台机器用同一个镜像 ID 编译 A2、A3、A5 三个 wheel，并执行 CPU 安装验证和计划内的本机回归。CPU 验证记录还须匹配发布渠道、镜像 ID 和 CANN 版本。可在回归报告 `installed.json` 中核对 `channel`、`image` 和 `cann_version`。

Daily 的 OBS 包名使用基础版本（如 `9.3.0`），安装记录可能带有补丁号（如 `9.3.0.P036`）。编包前和冒烟前都要求仅检测到一个版本，允许计划版本或其 `.P` 加数字的后缀。预检日志中 `expected_cann` 为计划版本，`cann` 保留实际安装版本。Daily 的 CPU 安装验证通过镜像默认入口加载新 CANN 环境。Release 沿用原有的 Python 入口，始终要求精确匹配 `9.2.1`。

## 文件调用关系

### 入口与构建

| 文件 | 调用关系与职责 |
| --- | --- |
| [Nightly-CI-Version-pipeline_fla.yml](../../.github/workflows/Nightly-CI-Version-pipeline_fla.yml) 和 [release.yml](../../.github/workflows/release.yml) | 检查触发条件，向共用工作流传入 `daily` 或 `release`。 |
| [build-regression.yml](../../.github/workflows/build-regression.yml) | 依次调度计划、双机构建和验证。等待上传与回归都结束后汇总结果，任一项失败都会反映在任务状态中。 |
| [package_plan.py](package_plan.py) | 生成分支、提交 SHA、构建机器和模型回归计划。Daily 选择 `main` 和计划内尚未正式发布的版本分支，Release 选择指定版本分支。 |
| [nightly_cann.py](nightly_cann.py) | 解析 Daily 快照并校验下载，按需使用 [Dockerfile.nightly](Dockerfile.nightly) 构建本机镜像。 |
| [prepare_runner.sh](prepare_runner.sh) | 选择渠道对应的镜像，调用 `build_env.py` 核对版本，按 [requirements-publish.txt](requirements-publish.txt) 安装指定版本的 OBS SDK。 |
| [build_wheels.py](build_wheels.py) | 核对源码提交，为各平台准备依赖，调用 [build_wheel.py](../../scripts/build_wheel.py) 编包，再执行 [check_pypi_wheel.py](../../scripts/check_pypi_wheel.py) 并记录构建清单。 |
| [prepare_publish_dependencies.py](prepare_publish_dependencies.py) | 由编包脚本在容器内调用，准备并校验 `third_party` 依赖。 |
| [build_env.py](build_env.py) | 构建前检查镜像中的 CANN、PyTorch 和工具链，构建后在隔离的 CPU 环境中安装 wheel，检查依赖和 PyTorch 运行环境。 |
| [wheel_contract.py](wheel_contract.py) | 构建、上传和回归共用的校验逻辑。核对版本、架构、提交、安装记录和 SHA-256，确保各步骤使用同一批包。 |

### 上传与回归

| 文件 | 调用关系与职责 |
| --- | --- |
| [upload_plan.py](upload_plan.py) | 按构建清单上传 wheel，核对大小和 ETag。Daily 为新写入的 `latest/` 对象标记运行轮次，Release 只写正式目录。 |
| [finalize_daily.py](finalize_daily.py) | 读取两个架构的 `upload.json`，按分支和冒烟结果分别清理旧版本或回滚本轮 `latest/`。 |
| [obs_publish.py](obs_publish.py) | 为 `upload_plan.py` 创建 OBS 客户端、查询对象并解析响应。凭证来自 `daily-mirror` 环境的 `OBS_ACCESS_KEY` 和 `OBS_SECRET_KEY`。 |
| [run_regression.sh](run_regression.sh) | 调用 `regression.py prepare` 选择 910B ARM 或 950 x86 的本地包，锁定空闲 NPU，启动容器并依次执行安装和回归。 |
| [install_wheel.sh](install_wheel.sh) | 在容器内离线安装本地 wheel，核对版本、实际导入路径和 OPP 路径。 |
| [regression.py](regression.py) | 按计划调用[模型执行器](../model_cases/run.py)，再用 [ATK 执行器](../../tests/atk/smoke/run.py) 跑该平台启用的全部守护用例。模型跳过或失败时仍执行 ATK。 |

### 辅助文件

[.gitattributes](.gitattributes) 统一此目录下文本文件的换行符为 LF。
