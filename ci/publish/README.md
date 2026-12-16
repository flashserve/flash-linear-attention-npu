# Daily 和 Release 构建与回归

| 入口 | 触发方式 | 模型回归 | 全量 ATK |
| --- | --- | --- | --- |
| [Daily](../../.github/workflows/daily-mirror.yml) | 每天北京时间 01:00，或手动运行 | 由仓库变量指定星期 | 每次 |
| [Release](../../.github/workflows/release.yml) | 每月由维护者手动运行 | 每次 | 每次 |

## 仓库变量

在 Settings → Secrets and variables → Actions → Variables 中设置。

| 变量 | 作用 |
| --- | --- |
| `DAILY_MIRROR_SCHEDULE` | 设为 `enabled` 开启每日任务 |
| `DAILY_MODEL_WEEKDAY` | `1` 到 `7` 对应周一到周日，`0` 或留空关闭 Daily 模型回归 |
| `RELEASE_ENABLED` | 设为 `true` 允许手动运行 Release |
| `RELEASE_VERSION` | 填正式版本号，例如 `26.11.0`，对应分支 `v26.11.0` |

手动运行时，在 Actions 选择 **Daily wheels to Huawei mirror** 或 **FLA NPU Release**，选择 `main`，点击 Run workflow。无需填写其他参数。

**手动 Daily 会正式上传 OBS 并更新 `latest`。** 手动和定时运行使用同一份计划规则，包括北京时间 01:00 的源码截点和模型回归星期。`DAILY_MIRROR_SCHEDULE` 只控制定时触发。

## [共用流程](../../.github/workflows/build-regression.yml)

1. 锁定源码提交。Daily 取北京时间 01:00 截点的 `main` 和计划内尚未正式发布的版本分支。Release 取指定版本分支的最新提交。
2. 两台固定 runner 分别编译 ARM 和 x86 的 A2、A3、A5 包。全部通过版本、架构、安装和 SHA256 校验后，并行开始上传和回归。
3. 上传使用 `daily-mirror` 环境的 `OBS_ACCESS_KEY` 和 `OBS_SECRET_KEY`。Daily 写入 `nightly/<项目>/` 和对应的 `latest/`，Release 写入正式目录 `<项目>/`。核对 OBS 源端对象大小和 ETag，无需等待镜像同步。
4. A2 ARM 和 A5 x86 直接安装本次构建的本地 wheel。按计划执行模型回归，再运行 [ATK 守护清单](../../tests/atk/smoke) 中该平台启用的所有用例。跳过模型或模型失败时仍执行 ATK。
5. 在 Actions 摘要及附件查看结果。上传和回归都完成后结束任务，任一项失败都会反映在任务状态中。

两种入口共用已有的原生构建镜像和测试环境。切换到 Actions 定时运行前，先停用原主机上同一时段的出包任务，避免重复执行。
