<p align="center">
  <img src="docs/images/fla-npu.png" alt="FLA-NPU" width="282">
</p>

<p align="center">
  <a href="#quick-start">快速上手</a> ·
  <a href="docs/op_list.md">算子索引</a> ·
  <a href="#gdn-example">PyTorch 示例</a> ·
  <a href="#vllm-ascend">vLLM-Ascend</a> ·
  <a href="#performance">性能测试</a>
</p>

## 🚀 项目简介

**FLA-NPU**（flash-linear-attention-npu）是面向昇腾 NPU 的高性能线性注意力算子库，由天津大学主导开发，与昇腾技术团队联合开源。项目提供 **Gated DeltaNet（GDN）** 和 **Kimi Delta Attention（KDA）** 等线性注意力的训练与推理算子，已接入 [vLLM-Ascend](#vllm-ascend)。

## 🔥 Latest News

- [2026/12] **v26.11.0** 优化 A2、A3、A5 上的 GDN 递推解码，A5 上的 KDA 融合前向支持 `chunk_size=32`。PyTorch 适配层和算子包（OPP）支持独立增量安装。
- [2026/11] **v26.10.0** A5 上的 GDN 融合前向支持 `chunk_size=32`，A2、A3 上的 KDA 反向计算可接入上下文并行（CP）。
- [2026/10] **v26.9.1** 新增 KDA 分块反向和 GDN 融合反向接口，AscendC 算子默认通过 Stable ABI 调用。
- [2026/09] 完成与 `torch_npu` 的解耦，新增 KDA 递推与分块前向算子（`recurrent_kda` / `chunk_kda_fwd`）和 GDN 融合算子（fused forward / backward finalize）。
- [2026/06] 发布 v26.6.0 预编译 wheel，覆盖 A2 / A3 / A5 目标，可在 [Release v26.6.0](https://github.com/flashserve/flash-linear-attention-npu/releases/tag/v26.6.0) 下载。
- [2026/03] flash-linear-attention-npu 项目首次上线。

<a id="quick-start"></a>

## ⚡️快速上手

### Step 0. 确认硬件与目标芯片

在开始前，先确认机器上可用的 NPU 类型：

```sh
npu-smi info
```

确认机器类型后，按目标芯片选择后续构建参数（`--soc` / `FLA_NPU_SOC`）：

| 产品 | `--soc` / `FLA_NPU_SOC` |
| ---- | --------------------------- |
| A2   | `ascend910b`              |
| A3   | `ascend910_93`            |
| A5   | `ascend950`               |
| A6（平台构建支持；算子能力随后续 PR 合入） | `ascend960dt` |

### Step 1. 部署 CANN 开发环境

安装 toolkit 与对应机型 ops 两个包
- 运行环境：A2/A3：CANN ≥ 8.5.2；A5：CANN ≥ 9.0.0；A6：CANN ≥ 9.3.0
- 编译环境：A2/A3/A5：CANN ≥ 9.2.0；A6：CANN ≥ 9.3.0
- 下载页：[CANN 社区下载页](https://www.hiascend.com/developer/download/community/result?module=cann)

- `Ascend-cann-toolkit_<version>_linux-<arch>.run`
- `Ascend-cann-<chip>-ops_<version>_linux-<arch>.run`

### Step 2. 安装 wheel

#### 2.1 环境检查

以下命令在已激活的 Python 环境（conda/venv）的仓库根目录执行：

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 每次进入新 shell / Docker / venv 都要重新执行

# 本仓不自动安装 torch / torch_npu / triton-ascend，需按 CANN 与 Python 版本自行安装

python -m pip install -r requirements.txt
python scripts/check_npu_env.py            # 无 NPU 的纯构建环境可加 --build-only
```

#### 2.2 安装

##### 2.2.1 预编译包安装（推荐）

完成环境检查后，推荐从[华为云内源镜像站](https://mirrors.huaweicloud.com/ascend/repos/pypi/)直接安装正式 Release，无需本地编译。以下以 **A2** 为例，A3 / A5 将包名中的 `a2` 替换为 `a3` / `a5`；pip 自动匹配 ARM / x86。以下命令使用 `--no-deps`，运行时依赖需在 2.1 中准备好。

```sh
# 以正式版 26.9.1 为例
python -m pip install --upgrade --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/ \
  "flash-linear-attention-npu-a2==26.9.1"
```

Daily、`latest` 安装及版本命名等说明见 [Daily 和 Release 包发布与安装说明](docs/Daily和Release包发布与安装说明.md)。安装完成后进入 **Step 3 验证与测试**。

##### 2.2.2 手工编译安装

如需修改源码或定制编译算子，可按以下步骤编译并安装。

先编译 wheel：

```sh
FLA_NPU_SOC=ascend910b python scripts/build_wheel.py            # A2；A3→ascend910_93，A5→ascend950

# 可选：只构建指定算子；其余环境变量见开发者指南
FLA_NPU_OPS=chunk_fwd_o,chunk_bwd_dv_local FLA_NPU_SOC=ascend910b python scripts/build_wheel.py
```

编译完成后安装本地产物：

```sh
python -m pip install --force-reinstall --no-cache-dir --no-deps dist/<wheel文件名>.whl
```

需要单独编译一个或多个算子 run 包的开发者场景见[开发者指南](docs/开发者指南.md) 场景 1。

### Step 3. 验证与测试

```sh
python -c "import fla_npu; print('ok')"
python -c "from fla_npu.ops import ascendc; print(hasattr(ascendc, 'chunk_fwd_o'))"
python scripts/check_packaged_wheel_api.py
```

单算子测试（ATK 安装见 [Ascend/ATK](https://gitcode.com/Ascend/ATK)，用法见 [ATK 说明](tests/atk/README.md)）：

```sh
bash tests/atk/run_test_cpu.sh -op=<算子名> -npu_device_id=0
```

`-op` 使用 `tests/atk` 下的测试工程目录名；算子工程名及 ATK 使用说明见 [算子概览](docs/op_list.md#atk-op-options)。

## 🧩 算子与接口

<a id="gdn-example"></a>

- **GDN**　[分块前向](fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/README.md) · [分块反向](fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd/README.md) · [递推解码](fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/README.md) · [PyTorch 示例](examples/flash_gated_delta_rule.py)
- **KDA**　[分块前向](fla/ops/ascendc/kda/chunk_kda_fwd/README.md) · [分块反向](fla/ops/ascendc/kda/chunk_kda_bwd/docs/api.md) · [递推解码](fla/ops/ascendc/kda/recurrent_kda/README.md) · [PyTorch 示例](examples/chunk_kda.py)

[完整算子索引](docs/op_list.md) · [兼容与迁移指南](docs/兼容与迁移指南.md)

<a id="vllm-ascend"></a>

自 **vLLM-Ascend [v0.30.0 正式版](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/community/versioning_policy.md#L24-L30)** 起，A2、A3 和 950DT 的[官方镜像](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html)均预装 FLA-NPU。通过 pip 部署时，请参照[版本兼容表](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html)单独安装与机型匹配的算子包。

<a id="performance"></a>

## 📊 GDN 前向与反向性能

- **分块前向（A5）**　将预处理、状态递推和输出计算融合为一次内核调用后，30 组配置相比分阶段执行加速 **1.19×–2.69×**。[前向测试记录](https://github.com/flashserve/flash-linear-attention-npu/pull/951)
- **分块反向（A2、A5）**　在 BSND 和 TND 布局的 9 组用例中，省去 6 次转置后，完整反向耗时在 A2 上降低 **8.74%–29.97%**，在 A5 上降低 **12.64%–31.97%**。[反向测试记录](https://github.com/flashserve/flash-linear-attention-npu/pull/1315)

<details>
<summary>前向测试 · 6 种头数与 5 档序列长度</summary>

在昇腾 A5（950PR）上，基线为 `chunk_size=64` 时三个阶段的设备耗时之和，融合实现使用 `chunk_size=32`。以 28 头、40K 序列为例，耗时从 5.76 ms 降至 2.18 ms，降低 62.1%。

![GDN 分块前向在 30 组配置下的加速比与 40K 序列耗时](docs/images/gdn-a5-results.png)

测试采用 BNSD 定长布局、MHA、`B=1`、`K=V=128`。融合输入的 Q、K、V 和 beta 为 BF16，g 为 FP32。设备耗时取自 MSProf 的 `Task Duration`。[ATK 测试用例](tests/atk/chunk_gated_delta_rule_fwd/chunk32/README.md)

</details>

<details>
<summary>反向测试 · BSND 和 TND 布局的耗时降幅</summary>

优化前，算子需要转置 Q、K、V，再将对应的 3 个梯度转回原布局。优化后，算子直接按原布局读写。[PR #1315](https://github.com/flashserve/flash-linear-attention-npu/pull/1315) 共测试 18 组用例。下图展示其中涉及这 6 次转置的全部 9 组，编号与原记录一致。

![GDN 反向在 6 组 BSND 和 3 组 TND 用例下的耗时降幅](docs/images/gdn-backward-layouts.png)

</details>

<a id="developer-guide"></a>

## 🤝 贡献与反馈

- **贡献代码**前请阅读[贡献指南](CONTRIBUTING.md)。新增算子可参考[开发者指南](docs/开发者指南.md)、[示例工程](examples/README.md)和 [PyTorch 适配层](torch_custom/fla_npu/README.md)。
- **编译与安装**可参考[离线编译与使用指南](docs/离线编译与使用指南.md)和 [Wheel 增量安装指南](docs/Wheel增量安装指南.md)。
- **维护仓库**请参阅[仓库规则](docs/repository-rules.md)和 [NPU CI 部署说明](docs/Fla-npu仓CI部署教程.md)。
- **反馈问题**时，请在 [Issues](https://github.com/flashserve/flash-linear-attention-npu/issues) 中提供机型、软件版本、输入形状、数据类型和最小复现代码。安全问题请参阅[安全声明](SECURITY.md)。

## ⚖️许可证说明

本仓库包含多种许可证文件：未在文件头或更具体说明中另行标识的原创代码使用 BSD 3-Clause License；从 CANN ops-transformer 改编的代码，以及文件头标识为 CANN Open Software License Agreement Version 2.0 的代码，使用 CANN Open Software License Agreement Version 2.0。该 CANN 许可证全文见 [LICENSES/CANN-Open-Software-License-Agreement-Version-2.0.txt](LICENSES/CANN-Open-Software-License-Agreement-Version-2.0.txt)，来源和再分发说明见 [NOTICE](NOTICE)。若文件级许可证说明与仓库级说明不一致，以文件级说明为准。

## 🙏致谢

本项目的部分实现参考了 [ops-transformer](https://gitcode.com/cann/ops-transformer) 仓库，感谢华为 CANN 社区及相关开发团队的开源贡献。

## ⭐ Star History

![FLA-NPU 的 GitHub Star 数量变化趋势](docs/images/star-history.png)
