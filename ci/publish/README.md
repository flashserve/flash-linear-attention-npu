# Daily 和 Release 构建与回归

| 入口 | 触发方式 | 模型回归 | 全量 ATK |
| --- | --- | --- | --- |
| [FLA NPU Daily](../../.github/workflows/Nightly-CI-Version-pipeline_fla.yml) | 每天北京时间 02:00，或手动运行 | 按仓库变量指定的星期执行 | 仅限入选的 `v26.12.0` |
| [FLA NPU Release](../../.github/workflows/release.yml) | 每月由维护者手动运行 | 每次 | 每次 |

## 手动触发

工作流合入 `main` 后，在仓库的 [Actions](https://github.com/flashserve/flash-linear-attention-npu/actions) 页面操作。两个入口都选择 `main` 作为工作流分支，无需填写额外参数。

### Daily

ARM 构建、A2 冒烟和 ARM 历史归档固定在 `fla-npu-a2-179-183-5-2`，Runner 注册名和专属标签必须一致。使用本机 `$HOME/.local/state/fla-daily` 下的 `tmp/npu-locks` 和 `cache_root/atk-reference/main`。x86 仍由 `fla-npu-a5-179-228-2-2` 执行。Release 沿用原机器。

1. 在 Actions 左侧选择 **FLA NPU Daily**，点击 **Run workflow**。
2. 在 **Branch** 中选择 `main`，再次点击 **Run workflow** 确认。

**手动 Daily 会上传 OBS。** 它与定时任务使用相同的北京时间 01:45 源码截点、回归计划和 `latest/` 规则。关闭定时开关后仍可手动执行。

### Release

1. 在[仓库变量](#仓库变量)中设置 `RELEASE_VERSION`（例如 `26.11.0`），将 `RELEASE_ENABLED` 设为 `true`。
2. 在 Actions 左侧选择 **FLA NPU Release**，点击 **Run workflow**。
3. 在 **Branch** 中选择 `main`，再次点击 **Run workflow** 确认。工作流会锁定版本分支（例如 `v26.11.0`）的最新提交来编包。

**查看结果**　Daily 每台机器的本地冒烟结束后立即开始编译后续包，Actions 同时上传 `smoke-daily-<run_id>-<attempt>-A2` 或 `smoke-daily-<run_id>-<attempt>-A5` 冒烟报告。任何一路镜像上传失败都会在最终汇总时报错，已通过的冒烟结论保持不变。Daily 和 Release 的完整结果仍在本次运行的 **Summary** 和 **Artifacts** 中。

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

A2、A5 冒烟都遍历本机全部 NPU，与 PR CI 共用设备锁。加锁后再次核对型号、空闲状态和健康状态。所有通过复查的 `OK` 或 `Warning` 卡都参与 ATK 分组执行。有一张可用就可以开始，无可用卡时才等待重试。仅执行模型回归时只锁一张卡。

每个 Daily wheel 编译和 CPU 安装验证通过后，先用 PACKAGES 凭证在新站平铺目录查询同名对象。大小和 ETag 都与本地 wheel 一致时跳过重复上传，否则用 STAGING 凭证上传到暂存桶。`main` 和入选的版本分支同时独立更新原镜像的 `latest/`，各分支和 CPU 架构分别保留最新构建。两路上传与本地回归并行，任一路失败都会标记任务失败，其余队列继续执行。

`verdict` 使用本次运行的构建清单和回归报告，按[两组回归结果](../../docs/Daily和Release包发布与安装说明.md#构建与回归流程)决定历史归档范围。`finalize` 回到原构建机，从 `$HOME/.local/state/fla-daily` 核对当次清单和 wheel 的 SHA-256，将通过的包写入 `latest/` 的父目录。`main` 不写入历史目录。冒烟失败不改变已发布的 `latest/`。

| 目标 | Actions 凭证 | 路径与权限 |
| --- | --- | --- |
| DevCloud 已发布包查询 | `CI_ARTIFACTS_PACKAGES_AK`、`CI_ARTIFACTS_PACKAGES_SK` | `obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/nightly/flash-linear-attention-npu/`，只列举同名对象 |
| DevCloud 构建包上传 | `CI_ARTIFACTS_STAGING_AK`、`CI_ARTIFACTS_STAGING_SK` | `obs://ascend-ci-artifacts-staging/pypi/packages/ascend/repos/pypi/nightly/flash-linear-attention-npu/`，列举和写入 |
| 原镜像 Daily | `OBS_ACCESS_KEY`、`OBS_SECRET_KEY` | `obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/nightly/<项目>/`，列举和写入，仅 `latest/` 需要删除旧版权限 |
| Release | `OBS_ACCESS_KEY`、`OBS_SECRET_KEY` | 原正式目录，列举和写入 |

原镜像沿用 `daily-mirror` 环境的凭证。新站两组凭证仅供 Daily 使用，不用于原镜像的上传或清理。Daily 校验 staging 对象的大小和 ETag，DevCloud 公开目录的可见性由下游同步决定。

PR CI 安装 `main` 基础包时，在 DevCloud 平铺目录和旧镜像的项目父目录中选取当前架构最新的 `0.*` wheel。旧镜像父目录中的历史 `main` 包可供迁移期间使用。

Daily 上传超时后等待 30 秒，复查同名对象的大小和 ETag。若未写入成功，最多重传 3 次。权限拒绝直接报错。编译和回归子进程不继承上传凭证。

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
| [daily_steps.py](daily_steps.py) | 在同一台 Daily 构建机上启动一次流水线，先向 Actions 返回本机冒烟结果，再由最终步骤读取构建和上传状态。临时日志和状态在本次任务的 runner 临时目录中。 |
| [pipeline.py](pipeline.py) | Daily 先在每台机器上构建并冒烟本机目标包，冒烟结束后立即编译其余包。两路上传在后台继续，最后按分支汇总。 |
| [upload_plan.py](upload_plan.py) | 按目标选择 OBS 路径，校验 SHA-256、大小和 ETag，更新 `latest/` 后清理旧日期的包。 |
| [finalize_daily.py](finalize_daily.py) | 汇总两个架构的 `upload.json`，按回归组放行并归档本机的包。 |
| [obs_publish.py](obs_publish.py) | 创建 OBS 客户端，列举对象并解析响应。 |
| [run_regression.sh](run_regression.sh) | 调用 `regression.py prepare` 选择 910B ARM 或 950 x86 的本地包，锁定空闲 NPU，启动容器并依次执行安装和回归。 |
| [install_wheel.sh](install_wheel.sh) | 在容器内离线安装本地 wheel，核对版本、实际导入路径和 OPP 路径。 |
| [regression.py](regression.py) | 按计划调用[模型执行器](../model_cases/run.py)，再用 [ATK 执行器](../../tests/atk/smoke/run.py) 跑该平台启用的全部守护用例。模型跳过或失败时仍执行 ATK。 |

### 辅助文件

[.gitattributes](.gitattributes) 统一此目录下文本文件的换行符为 LF。
