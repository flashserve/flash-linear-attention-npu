# Daily 和 Release 构建与回归

| 入口 | 触发方式 | 模型回归 | 全量 ATK |
| --- | --- | --- | --- |
| [FLA NPU Daily](../../.github/workflows/Nightly-CI-Version-pipeline_fla.yml) | 每天北京时间 02:00，或手动运行 | 按仓库变量指定的星期执行 | 仅限入选的 `v26.12.0` |
| [FLA NPU Release](../../.github/workflows/release.yml) | 每月由维护者手动运行 | 每次 | 每次 |

## 手动触发

工作流合入 `main` 后，在仓库的 [Actions](https://github.com/flashserve/flash-linear-attention-npu/actions) 页面操作。两个入口都选择 `main` 作为工作流分支，无需填写额外参数。

### Daily

1. 在 Actions 左侧选择 **FLA NPU Daily**，点击 **Run workflow**。
2. 在 **Branch** 中选择 `main`，再次点击 **Run workflow** 确认。

**手动 Daily 会上传 OBS。** 它与定时任务使用相同的北京时间 01:45 源码截点、回归计划和 `latest/` 规则。关闭定时开关后仍可手动执行。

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

### CANN 环境

Daily 和 Release 每次生成计划时都从 `obs://ascend-cann-open/version_combo_snapshot/9.3.0/latest/` 获取最新快照，记录安装包的 ETag 和大小。ARM 使用 toolkit 和 910b-ops，x86 使用 toolkit 和 950-ops。快照不完整或校验失败时停止发布。

同一架构共用 `fla-npu-nightly:arm` 或 `fla-npu-nightly:x86`。基础镜像、构建文件、取包地址和安装包标识都未变化时复用镜像。新镜像验证通过后再切换标签并清理旧镜像和专属缓存。

每台机器用同一镜像编包、执行 CPU 安装验证和真机回归。预检和冒烟只接受计划中的 CANN 版本或其数字补丁版，例如 `9.3.0.P036`。CPU 安装记录按渠道、镜像和 CANN 版本隔离。

### 设备与上传

A2、A5 都可使用空闲且状态为 `OK` 或 `Warning` 的匹配设备。A2 固定机器限 3、4 卡，每台机器最多锁定两张卡。

Daily 的 `main` 和未安排 ATK 的分支只上传父目录。其余分支由 `verdict` 统一核对[两组回归和上传结果](../../docs/Daily和Release包发布与安装说明.md#构建与回归流程)，再由 `finalize` 回到原 ARM 和 x86 构建机，各自处理本机的三个包。

构建任务和 `finalize` 都将环境变量 `FLA_PKG_RUN_ROOT` 固定为 `$HOME/.local/state/fla-daily`，覆盖进程继承的值。两台机器各自在该目录的 `latest-approved/` 下保存通过回归的 wheel，后续构建不会清空它。换机或清理缓存后，如同名旧包缺失或与 OBS 的大小、ETag 不符，任务会拒绝覆盖。可从原构建机恢复经核对的同名副本。首次发布新文件名无需旧副本。

OBS 的 `rollback/` 只存临时状态记录。发布使用列举、写入和删除权限，无需下载或服务端复制旧包。

## 文件调用关系

### 入口与构建

| 文件 | 调用关系与职责 |
| --- | --- |
| [Nightly-CI-Version-pipeline_fla.yml](../../.github/workflows/Nightly-CI-Version-pipeline_fla.yml) 和 [release.yml](../../.github/workflows/release.yml) | 检查触发条件，向共用工作流传入 `daily` 或 `release`。 |
| [build-regression.yml](../../.github/workflows/build-regression.yml) | 依次调度计划、双机构建和验证。等待上传与回归都结束后汇总结果，任一项失败都会反映在任务状态中。 |
| [package_plan.py](package_plan.py) | 生成分支、提交 SHA、构建机器和模型回归计划。Daily 选择 `main` 和计划内尚未正式发布的版本分支，Release 选择指定版本分支。 |
| [nightly_cann.py](nightly_cann.py) | 解析 CANN 快照并校验下载，按需使用 [Dockerfile.nightly](Dockerfile.nightly) 构建本机镜像。 |
| [prepare_runner.sh](prepare_runner.sh) | 准备并验证本机快照镜像，按 [requirements-publish.txt](requirements-publish.txt) 安装指定版本的 OBS SDK。 |
| [build_wheels.py](build_wheels.py) | 核对源码提交，为各平台准备依赖，调用 [build_wheel.py](../../scripts/build_wheel.py) 编包，再执行 [check_pypi_wheel.py](../../scripts/check_pypi_wheel.py) 并记录构建清单。 |
| [prepare_publish_dependencies.py](prepare_publish_dependencies.py) | 由编包脚本在容器内调用，准备并校验 `third_party` 依赖。 |
| [build_env.py](build_env.py) | 构建前检查镜像中的 CANN、PyTorch 和工具链，构建后在隔离的 CPU 环境中安装 wheel，检查依赖和 PyTorch 运行环境。 |
| [wheel_contract.py](wheel_contract.py) | 构建、上传和回归共用的校验逻辑。核对版本、架构、提交、安装记录和 SHA-256，确保各步骤使用同一批包。 |

### 上传与回归

| 文件 | 调用关系与职责 |
| --- | --- |
| [upload_plan.py](upload_plan.py) | 按构建清单上传 wheel，核对大小和 ETag。Release 只写正式目录。 |
| [daily_latest.py](daily_latest.py) | 维护本机已通过的 wheel，处理回滚记录、重新上传和重试。 |
| [finalize_daily.py](finalize_daily.py) | 汇总两个架构的 `upload.json`，在原构建机上按统一结果保留或恢复本机的包。 |
| [obs_publish.py](obs_publish.py) | 为 `upload_plan.py` 创建 OBS 客户端、查询对象并解析响应。凭证来自 `daily-mirror` 环境的 `OBS_ACCESS_KEY` 和 `OBS_SECRET_KEY`。 |
| [run_regression.sh](run_regression.sh) | 调用 `regression.py prepare` 选择 910B ARM 或 950 x86 的本地包，锁定空闲 NPU，启动容器并依次执行安装和回归。 |
| [install_wheel.sh](install_wheel.sh) | 在容器内离线安装本地 wheel，核对版本、实际导入路径和 OPP 路径。 |
| [regression.py](regression.py) | 按计划调用[模型执行器](../model_cases/run.py)，再用 [ATK 执行器](../../tests/atk/smoke/run.py) 跑该平台启用的全部守护用例。模型跳过或失败时仍执行 ATK。 |

### 辅助文件

[.gitattributes](.gitattributes) 统一此目录下文本文件的换行符为 LF。
