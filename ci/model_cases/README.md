# KDA/GDN 模型回归

PR CI 只执行 Example/ST 和单算子 ATK；模型回归独立运行，不参与 PR 必需状态。进入 **Actions → NPU 模型回归 → Run workflow**，工作流分支选择默认分支。

## 已发布包验证

- `source=package`（默认），填写 `channel=nightly/release` 和完整 `package_version`。
- Daily 必须包含日期及提交号，如 `0.dev20261208+main.da487f9`；Release 如 `26.11.0`。示例不保证始终在镜像保留。
- `platforms=both/a2/a5`，默认双平台。每个平台完整执行当前清单的 39 条 KDA 和 5 条 GDN。
- `cache_mode=auto` 默认复用并补齐；`require` 仅复用，缺失或损坏时报 cache_miss，不能通过。该模式由用户选择，不会自动切换。
- 任务从镜像下载精确 wheel，检查内部版本及实际导入/OPP 路径，不重新编译 DUT。来源规则见[发布与安装说明](../../docs/Daily和Release包发布与安装说明.md)。

```bash
gh workflow run model-regression.yml --ref main \
  -f source=package -f channel=nightly -f package_version=0.dev20261208+main.da487f9 \
  -f platforms=both -f cache_mode=auto
```

两平台独立执行，一方失败不取消另一方。平台内逐例串行，单例默认超时 3600 秒，平台任务超时 960 分钟；单例失败或超时后继续收集其余结果。逐例 JSON、包来源/SHA256、运行环境和日志随任务保存 30 天。汇总校验平台、run/attempt、测试代码 SHA、包版本与完整用例集合，缺失结果不能通过。

```mermaid
flowchart TD
    A[手动填写完整版本] --> B[校验双平台包与服务器]
    B --> C[A2 安装 wheel 并执行 44 条模型]
    B --> D[A5 安装 wheel 并执行 44 条模型]
    C --> E[校验完整性并汇总]
    D --> E
```

## 服务器与本机入口

默认 A2 为 `ubuntu@179.184.3.3`（ARM64），A5 为 `cann@179.228.2.2`（x86_64）。CI 根目录统一 `/home/huangjunzhe/ci`。Actions 按 runner 标签路由，并核对宿主 IP 与 CPU 架构；不会在错误机器上继续执行。使用其他机器时填写 `servers` JSON，包括所选平台的 host、arch 和 runner labels，例如：

```json
{"a2":{"host":"192.0.2.10","arch":"aarch64","labels":["self-hosted","linux","my-model-a2"]}}
```

建议部署时为每台机器配置唯一自定义标签；默认标签匹配现有 CI 池，IP 守卫拒绝池内其他机器。runner 需预置对应 CI 镜像；任务不修改服务或临时构建镜像。任务复用 CI 的物理 NPU 锁，避免抢同一卡。

在独立测试代码 checkout 中，SSH skill 和 Actions 共用以下入口：

```bash
CI_ACCURACY_PLATFORM=a2 CI_MODEL_CHANNEL=nightly \
CI_MODEL_PACKAGE_VERSION=0.dev20261208+main.da487f9 \
bash ci/model_cases/run_host.sh
```

可通过 `CI_ROOT` 和 `CI_IMAGE` 设置自定义根目录、平台镜像。源码归档调用还需传入归档对应的 `CI_MODEL_HARNESS_SHA`。报告位于 `<CI_ROOT>/results/model-regression/<run>-<attempt>/<platform>/`。

## 唯一 main CPU 缓存

每台机器仅维护 `<CI_ROOT>/cache_root/atk-reference/main`，ATK 与模型记录通过内容键区分，不按 PR、包版本或 run 复制目录。PR 仅只读；可信主分支预热任务及手动模型任务可补齐。旧 PR 工作流的写目录参数会被容器入口覆盖为只读 main，避免迁移期间重新生成 pr-*。

每条 KDA 使用前向同精度/高精度和反向同精度/高精度 4 份记录，GDN 每条 1 份；当前模型清单每平台预期 161 份。逐例报告记录实际引用键、命中/补算、存储是否成功、字节数和读/计算耗时。summary 记录预期与实际覆盖、NPU/比较耗时保存在逐例结果中。首次启用用 auto 全量补齐，再检查覆盖；目录存在不代表缓存齐全。

CPU 键沿用实际输入、用例参数、torch 版本和标杆源代码。KDA 反向还匹配本次 NPU 前向中间张量，所以换包可能需要补算。缓存不包含历史 PASS，每次仍执行 NPU 和完整精度比较。并发写同一键使用文件锁，记录采用原子替换；报告与大张量分开，CPU 缓存不上传 GitHub。

```mermaid
flowchart TD
    A[固定输入与本次 NPU 执行] --> B{CPU 缓存匹配且有效}
    B -- 是 --> C[读取标杆]
    B -- 否 --> D{缓存模式}
    D -- auto --> E[计算并原子保存到 main]
    D -- require --> F[记录 cache_miss]
    E --> C
    C --> G[完整精度比较与报告]
```

## 保留的源码分支模式

使用 `source=branch` 和 `target_branch` 可验证本仓库分支。目标解析为固定 SHA，与固定工作流版本的测试代码分离，构建安装后执行相同模型清单。该模式同样只维护 main 缓存。

## 数值标杆

- KDA 前向使用仓内 ATK 冒烟目录的 `PublicForwardApi` 同精度与 FP64 参考；反向使用 `executor_chunk_kda_bwd_arch22.py`，将真实前向保存的中间张量传给两份 CPU 参考。七个输出均由 ATK 的 `cv_fused_double_benchmark` 判定，阈值为最大误差比 5、平均和均方根误差比各 1.5。[前向原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_kda_fwd/executor_chunk_kda_fwd_v2.py) · [反向原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_kda_bwd/executor_chunk_kda_bwd_A2.py)
- GDN Prefill 复用仓内 executor 的 `run_cpu`。Decode 的 [recurrent_reference.py](recurrent_reference.py) 摘自同一 GitCode 提交的 recurrent executor，保留输入校验和 FP64 计算。逐元素使用 `atol=rtol=0.005`，余弦相似度至少 0.999。[Prefill 原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_gated_delta_rule_fwd/executor_chunk_gated_delta_rule_fwd.py) · [Decode 原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/recurrent_gated_delta_rule/executor_recurrent_gated_delta_rule.py)
