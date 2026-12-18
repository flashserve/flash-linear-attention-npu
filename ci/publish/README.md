# Daily 和 Release 构建与回归

| 入口 | 触发方式 | 模型回归 | 全量 ATK |
| --- | --- | --- | --- |
| [FLA NPU Daily](../../.github/workflows/Nightly-CI-Version-pipeline_fla.yml) | 每天北京时间 00:30，或手动运行 | 按仓库变量指定的星期执行 | 每次 |
| [FLA NPU Release](../../.github/workflows/release.yml) | 每月由维护者手动运行 | 每次 | 每次 |

## 手动触发

工作流合入 `main` 后，在仓库的 [Actions](https://github.com/flashserve/flash-linear-attention-npu/actions) 页面操作。两个入口都选择 `main` 作为工作流分支，无需填写额外参数。

### Daily

1. 在 Actions 左侧选择 **FLA NPU Daily**，点击 **Run workflow**。
2. 在 **Branch** 中选择 `main`，再次点击 **Run workflow** 确认。

**手动 Daily 会上传 OBS 并更新 `latest`。** 它与定时任务使用相同的北京时间 00:15 源码截点和模型回归规则。关闭定时开关后仍可手动执行。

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

### 源码检出与 Daily 复测

- 构建前，`pipeline.py` 在临时副本里检查计划提交引用的文件对象。缺失 1 到 32 个对象时，按对象 ID 从 GitHub 读取并校验内容。缺失更多对象、提交或目录树时，在全新目录按原 SHA 拉取一次。校验失败会阻止该分支编包和上传，其他分支继续执行。
- Daily 的 ATK 报告与 DUT、两路 CPU 执行记录完整时，仅将精度失败的用例按组、ID 和名称选出，在同一设备上用相同的 wheel 和种子复测一次。复测全部通过才恢复该组的通过状态。最终用例数不重复计入复测。
- 首轮日志和报告保留在原用例组目录，复测证据保存在该组的 `retry/` 子目录。`results.json` 保留首轮错误、失败用例和复测结果，Summary 显示复测数量及最终状态。
- 需要校验落盘张量的组会先检查首轮全部输出，再合并两种精度检查的失败用例。缺失报告或张量、执行异常、模型回归和 Release 沿用首轮判定。

## 文件调用关系

### 入口与构建

| 文件 | 调用关系与职责 |
| --- | --- |
| [Nightly-CI-Version-pipeline_fla.yml](../../.github/workflows/Nightly-CI-Version-pipeline_fla.yml) 和 [release.yml](../../.github/workflows/release.yml) | 检查触发条件，向共用工作流传入 `daily` 或 `release`。 |
| [build-regression.yml](../../.github/workflows/build-regression.yml) | 依次调度计划、双机构建和验证。等待上传与回归都结束后汇总结果，任一项失败都会反映在任务状态中。 |
| [package_plan.py](package_plan.py) | 生成分支、提交 SHA、构建机器和模型回归计划。Daily 选择 `main` 和计划内尚未正式发布的版本分支，Release 选择指定版本分支。 |
| [prepare_runner.sh](prepare_runner.sh) | 调用 `build_env.py` 检查本机镜像，按 [requirements-publish.txt](requirements-publish.txt) 安装指定版本的 OBS SDK。 |
| [build_wheels.py](build_wheels.py) | 核对源码提交，为各平台准备依赖，调用 [build_wheel.py](../../scripts/build_wheel.py) 编包，再执行 [check_pypi_wheel.py](../../scripts/check_pypi_wheel.py) 并记录构建清单。 |
| [prepare_publish_dependencies.py](prepare_publish_dependencies.py) | 由编包脚本在容器内调用，准备并校验 `third_party` 依赖。 |
| [build_env.py](build_env.py) | 构建前检查镜像中的 CANN、PyTorch 和工具链，构建后在隔离的 CPU 环境中安装 wheel，检查依赖和 PyTorch 运行环境。 |
| [wheel_contract.py](wheel_contract.py) | 构建、上传和回归共用的校验逻辑。核对版本、架构、提交、安装记录和 SHA-256，确保各步骤使用同一批包。 |

### 上传与回归

| 文件 | 调用关系与职责 |
| --- | --- |
| [upload_plan.py](upload_plan.py) | 按构建清单上传 wheel，核对源端大小和 ETag。Daily 写入 `nightly/<项目>/` 并更新 `latest/`，Release 写入正式目录 `<项目>/`。 |
| [obs_publish.py](obs_publish.py) | 为 `upload_plan.py` 创建 OBS 客户端、查询对象并解析响应。凭证来自 `daily-mirror` 环境的 `OBS_ACCESS_KEY` 和 `OBS_SECRET_KEY`。 |
| [run_regression.sh](run_regression.sh) | 调用 `regression.py prepare` 选择 910B ARM 或 950 x86 的本地包，锁定空闲 NPU，启动容器并依次执行安装和回归。 |
| [install_wheel.sh](install_wheel.sh) | 在容器内离线安装本地 wheel，核对版本、实际导入路径和 OPP 路径。 |
| [regression.py](regression.py) | 按计划调用[模型执行器](../model_cases/run.py)，再用 [ATK 执行器](../../tests/atk/smoke/run.py) 跑该平台启用的全部守护用例。模型跳过或失败时仍执行 ATK。 |

### 辅助文件

[.gitattributes](.gitattributes) 统一此目录下文本文件的换行符为 LF。
