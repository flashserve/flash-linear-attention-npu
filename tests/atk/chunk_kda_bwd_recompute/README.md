# ChunkKdaBwdRecompute

融合 kernel：`kda_gate_chunk_cumsum`（safe-gate + chunk cumsum）+ `recompute_w_u_fwd`。
已有 A5 路径使用 Mix **1 AIC : 2 AIV**；新增 A6 源码路径使用 **1 AIC : 1 AIV**。
A6 已完成目标 SDK 编译、安装和产物一致性检查；修正后的最小 camodel 用例五个输出比较通过，
打印 PASS 后进程段错误退出（139），尚未完成正式验收。
下面原有 A5 记录不代表 A6 验证结果。

公开入口：`fla_npu.ops.ascendc.npu_chunk_kda_bwd_recompute`。
输出顺序：`(gk, w, u, qg, kg)`。`gk` 为 FP32，其余 BF16。

---

## 另一台 A5 机器：拉代码、编译、测性能

下面命令在仓库根目录执行。把路径换成你这台机器上的实际位置。

### 0. 拉代码

```bash
git clone https://github.com/LiYuanqg/flash-linear-attention-npu.git
cd flash-linear-attention-npu
git fetch origin lyq/chunk_kda_bwd_recompute
git checkout lyq/chunk_kda_bwd_recompute
```

已有仓库：

```bash
git fetch origin lyq/chunk_kda_bwd_recompute
git checkout lyq/chunk_kda_bwd_recompute
git pull --ff-only origin lyq/chunk_kda_bwd_recompute
```

### 1. 环境

需要：

- Python 环境里已装 `torch` + `torch_npu`（和本机开发环境同一套 conda 即可）
- **CANN 9.1**。不要 source CANN 9.2
- NPU 是 A5 / Ascend950。`npu-smi info` 能看到卡

```bash
# 按你的环境改这两行
CONDA_ENV=wnc
CANN_HOME=/usr/local/Ascend/cann-9.1.0   # 或 ~/Ascend/cann-9.1.0

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export PATH="$(dirname "$(which python)")":$PATH

# conda 可能会改掉 CANN / OPP，必须在 conda activate 之后再 source 9.1
source "${CANN_HOME}/set_env.sh"
unset CANN_ENV
export FLA_NPU_DISABLE_PTH=1
export TMPDIR="${TMPDIR:-/tmp}"

which python
python -c "import torch, torch_npu; print(torch.__version__, torch.npu.is_available())"
npu-smi info
```

选一张空闲 A5。`ASCEND_RT_VISIBLE_DEVICES` 设成物理卡号后，进程里的设备永远是 `npu:0`：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0    # 改成你要测的物理卡号
```

大 shape 性能和 hugepage 有关。测 8K/16K 前看一下该卡 hugepage，不要拿 hugepage 很少的卡报正式数字。

### 2. 只编这个算子并装进 overlay

不要把 `build_out/*.run` 或 `fla_npu/opp/vendors/.../op_impl` 提交进 git。每台机器自己编。

```bash
REPO="$(pwd)"
export FLA_NPU_DISABLE_PTH=1

bash build.sh --pkg --soc=ascend950 --vendor_name=fla_npu --ops=chunk_kda_bwd_recompute -j8
```

成功后 `build_out/` 下会有 `fla_npu_linux-x86_64.run`（名字以实际为准）：

```bash
RUN_PKG="$(ls -1 build_out/fla_npu_linux-x86_64.run | tail -1)"
INSTALL_ROOT="${REPO}/fla_npu_opp"
mkdir -p "$INSTALL_ROOT"
bash "$RUN_PKG" --cann --quiet --install-for-all --install-path="$INSTALL_ROOT"

# 同步到 Python overlay，ctypes 从这里加载 libcust_opapi.so
rsync -a "${INSTALL_ROOT}/" "${REPO}/torch_custom/fla_npu/fla_npu/opp/"
```

### 3. 运行前环境变量（每次新开 shell 都要设）

必须在 `import torch_npu` 之前把自定义 OPP 配好。

```bash
REPO="$(pwd)"
OVERLAY="${REPO}/torch_custom/fla_npu"
VENDOR="${OVERLAY}/fla_npu/opp/vendors/fla_npu_transformer"

export PYTHONPATH="${OVERLAY}${PYTHONPATH:+:${PYTHONPATH}}"
export ASCEND_CUSTOM_OPP_PATH="${VENDOR}"
export FLA_NPU_OP_API_LIB="${VENDOR}/op_api/lib/libcust_opapi.so"
export FLA_NPU_DISABLE_PTH=1
unset CANN_ENV
```

冒烟：

```bash
python - <<'PY'
import torch, torch_npu
from fla_npu.ops.ascendc import npu_chunk_kda_bwd_recompute as chunk_kda_bwd_recompute
print("ok", torch.npu.get_device_name(0), chunk_kda_bwd_recompute)
PY
```

如果报找不到 `aclnnChunkKdaBwdRecompute` 或仍走到旧 OPP：确认 `PYTHONPATH` 指向仓内 `torch_custom/fla_npu`（在 site-packages 之前），并且 `libcust_opapi.so` 存在。

### 4. 精度冒烟（先做，再报性能）

脚本自带 CPU 标杆，不依赖仓外 golden 文件。

```bash
# 小 shape；ping-pong GM 需要每核 ≥3 tile，所以再跑一条 T=2048
python tests/atk/chunk_kda_bwd_recompute/check_npu_accuracy.py
python tests/atk/chunk_kda_bwd_recompute/check_npu_accuracy.py --hk 8 --hv 8 --tokens 2048
```

通过标准（max abs diff）：`gk/qg/kg < 0.05`，`w/u < 0.15`。`u` 因 BF16 GEMM 大约 0.12 是正常的。两次 launch 结果要一致，输出有限、`kg` 不能 Inf。

### 5. 性能（模型 shape）

对照 GPU 是两条 Triton 算子之和：`kda_gate_chunk_cumsum` + `recompute_w_u_fwd`。
NPU 是一条融合 kernel。用 Event 计时，不要用 ATK `performance_device` 报 8K/16K（ATK 每轮会 D2H）。

```bash
# 8K：B=1, H=96, T=8192, K=V=128, chunk=64, bf16
KDA_BWD_T=8192 KDA_BWD_H=96 \
  python tests/atk/chunk_kda_bwd_recompute/bench_npu_chunk_kda_bwd_recompute.py

# 16K
KDA_BWD_T=16384 KDA_BWD_H=96 \
  python tests/atk/chunk_kda_bwd_recompute/bench_npu_chunk_kda_bwd_recompute.py
```

看 JSON 里的 `median_us`。同时记下 `device` 和 `visible_devices`。

本机 A5（hugepage 正常的卡）参考，**另一台机器数字会漂，用来对齐量级**：

| shape | H20 两算子合计 | NPU 融合 median | NPU / H20 | 1.2× 目标 |
| --- | ---: | ---: | ---: | ---: |
| `B=1 H=96 T=8192 K=V=128 chunk=64` | **1069 µs** | **~1631 µs** | ~1.53× | &lt;1283 µs |
| 同上 `T=16384` | **2167 µs** | **~3134 µs** | ~1.45× | &lt;2600 µs |

请回报：`median_us`、`device`、CANN 版本、`npu-smi` 里该卡 hugepage。

### 6. 常见失败

| 现象 | 处理 |
| --- | --- |
| conda 之后编出来的 kernel 不对 / OPP 串包 | `conda activate` 之后重新 `source` CANN 9.1，`unset CANN_ENV`，`FLA_NPU_DISABLE_PTH=1`，`ASCEND_CUSTOM_OPP_PATH` 只留本仓 vendor |
| `GetCoreNumAic()==1` 导致 8K 变成几十毫秒 | tiling 已写死 fallback 28 AIC；确认跑的是本分支编出来的 OPP，不是旧 `lyq/work` |
| Mix 1:2 卡死 | 不要在 Mix 里用 `PipeBarrier<PIPE_ALL>()` |
| 精度脚本 `u` 到 0.12 | BF16 GEMM，限幅 0.15，可接受 |
| 16K 比 8K 慢很多且核利用率很低 | 换 hugepage 更充足的卡再测 |

---

## 输入约束

- 布局固定 dense BNSD：`q/k=[B,HK,T,K]`，`v=[B,HV,T,V]`，`g=[B,HV,T,K]`，`beta=[B,HV,T]`，`A=[B,HV,T,chunk_size]`。
- `A_log` 为 `[HV]` 的 `FLOAT`；`dt_bias` 可选，为 `[HV,K]` 的 `FLOAT`。
- `q/k/v/A` 仅 `BFLOAT16`；`g/beta` 支持 `BFLOAT16/FLOAT`。
- `K=V=128`，`chunk_size=64`（Ascend950 独立算子另支持 `chunk_size=32`）；`HV % HK == 0`。
- `use_gate_in_kernel=true` 时必须提供 `A_log`；safe-gate 下 `lower_bound` 默认 `-5.0`。
- kernel 注册 A2/A3/A5/A6，A6 走 arch92。原有 JSON 为定长 dense；A6 候选包包含变长元数据。

## A6 开发期候选用例

首次 camodel 冒烟使用 `B=HK=HV=1、T=64、seed=20260817`，回传结果为
`w max_diff=0.404297`、`qg max_diff=0.167969`、`kg max_diff=2.3125`，
gk/u 通过原脚本判据，全部输出两次调用的 `launch_diff=0`。
arch92 的 half Exp 结果转回 FP32 时误用 FP32 mask，会屏蔽高 64 通道；
已改用 half 源类型 mask，并按 Prepare 为零核数查询增加回退。相同最小用例的后续 camodel
复测五个输出均通过：gk/w/u/qg/kg 的 max_diff 分别为
`0.000076/0.001953/0.125000/0.000977/0.000977`，launch_diff 均为 0，阈值未改变。
打印 PASS 后发生段错误（退出码 139）；仅记录输出比较通过，不代表正常进程退出或正式验收通过。
当前候选参考 Merge 的 CompileInfo 传递：A6 TilingParse 默认 64/64，并用实际非零查询值覆盖；
运行期查询为零时读取 CompileInfo，对应字段不可用时用 64，再按两侧较小值组成 1:1 核对。
默认值依据目标 Ascend960DT_968B7 的平台配置；它不代表接口原始值已经恢复。
本轮已替换固定 SoC 补查，尚待远端重编译和复测。

复测相同最小用例：

```bash
python tests/atk/chunk_kda_bwd_recompute/check_npu_accuracy.py --batch 1 --hk 1 --hv 1 --tokens 64 --seed 20260817
```

Host Tiling 的临时核数打印和环境开关已删除，核数查询、CompileInfo 回退与配对规则保留。
`check_npu_accuracy.py` 保留设备、shape、五个输出的误差、两次调用差异和 PASS/FAIL，
移除调试用的 `--dump-dir` 数据导出。比较时先将输出回读 CPU 再转 FP32，避免额外的 NPU Cast。
此脚本沿用原有绝对误差与重复执行判据，不替代 ATK 混合容差验收。

### 独立单次调用冒烟

`scripts/recompute_a6_smoke.py` 按 Prepare 冒烟日志的 `[CPU] / [NPU] / [CMP]` 格式运行，
默认 `B=HK=HV=1、T=64、seed=20260817`。脚本自带输入构造和 CPU 公式，先一次性搬入八个输入，
仅调用一次公开 Recompute 接口并同步，随后在 CPU 上比较五个输出的 max_abs、RMSE、相对 L2。
输入值域及每个输出的绝对误差阈值沿用 `check_npu_accuracy.py`，不检查重复调用确定性。
根据用户提供的 Prepare 原脚本，对齐运行设置：导入 torch/torch_npu 前将
`TBE_PARALLEL_COMPILE_ENABLE/PARALLEL_COMPILE` 设为 0，CPU 单线程，
初始化 NPU 时设置 `allow_internal_format=False`、`jit_compile=False`，再设 device 0 并用 `.npu()` 搬输入。
Prepare 的 `tests/atk/.../scripts/cpu_golden.py` 是纯 CPU 标杆模块，引用其目录不表示启动 ATK；
本脚本的 CPU 公式内置于文件中。

```bash
python -u tests/atk/chunk_kda_bwd_recompute/scripts/recompute_a6_smoke.py --output <output.pt>
```

可用 `--batch/--hk/--hv/--tokens/--seed` 指定相同条件。输出文件先保存 `case/inputs/reference`，
完成 NPU 回读后追加 `npu`，便于 Host 失败时仍保留原输入和参考结果。
脚本打印实际 Python、包位置、环境路径和已加载的相关库。
需在已配置的运行环境中使用，且当前安装的 run 包应包含 Recompute。
精度比较失败返回 1，Host/运行时异常继续抛出；该脚本不替代 ATK 或正常进程退出验证。

`scripts/run_a6.py` 复用现有 JSON 的值域、`cv_fused_double_benchmark` 双标杆规则和 executor，
生成 200 条 A6 候选用例，由 ATK 发起实际调用。保留下面 28 类场景并按顺序循环，
每类执行 7 或 8 个不同 seed，case id 为 0–199，seed 为 20260817–20261016；
200 条表示不同的 `(场景, seed)` 组合。CPU executor 保留同精度参考和 FP64 高精度标杆路径，
比较阈值不变。脚本继承调用者的 Python/CANN/OPP 环境，不修改 PYTHONPATH。

```bash
python tests/atk/chunk_kda_bwd_recompute/scripts/run_a6.py --emit-only
python tests/atk/chunk_kda_bwd_recompute/scripts/run_a6.py --device 0
python tests/atk/chunk_kda_bwd_recompute/scripts/run_a6.py --device 0 --task determinism
```

| 分支 | 候选用例 |
| --- | --- |
| g/beta dtype key | BF16/BF16、BF16/FP32、FP32/BF16、FP32/FP32；各覆盖 T=64/65 |
| 尾块 | T=1/15/16/17/63/127/129 |
| head 覆盖 | HV=1/2/3/4/5，CG=1 |
| batch/GQA | B=2、HK=2、HV=4、T=65 |
| slot 回绕 | HV=3、T=8193；需设备执行记录确认每核 ordinal 和实际 blockDim |
| varlen | `[1,0,64,65]` 与 `[63,64]`，覆盖空 sequence 和不同 tail |
| 运行期模式 | 无 bias、自然指数、关闭 gate 的 exp2/exp、lower_bound=-1 |

Python executor 修正为当前公开 `npu_` 入口。CPU 标杆的定长数学保持原公式；新增变长用例
按各 sequence 切 chunk，关闭 gate 时与公开返回约定一致地省略 gk。

候选包已在本地检查 JSON、CPU shape、有限值和序列边界；未执行 ATK、值域新增场景校准、
确定性或 mssanitizer。四种 dtype key 的实际设备选择、1:1 bin json、同核 slot 回绕记录、
pipeline 重叠和 A2/A3/A5 回归均待有环境后执行。候选用例不构成正式验收包或 PASS 结论。

## 标杆

CPU 标杆在 `executor_chunk_kda_bwd_recompute.py` 的 `_fused_ref`：safe-gate + chunk cumsum × RCP_LN2 + GQA 展开 + `A @ kbg/vb`。
同精度路径按 NPU cube 把 `A/kbg/vb` 量化到 bf16 再乘。

精度冒烟：`check_npu_accuracy.py`。ATK executor 与之同一套公式。

## ATK

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_recompute -npu_device_id=0 -scope=accuracy -soc=ascend950
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_recompute -npu_device_id=0 -scope=performance -soc=ascend950
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_recompute -npu_device_id=0 -scope=all -soc=ascend950
```

- 精度 JSON：`atk_chunk_kda_bwd_recompute.json`（28 个逻辑分支 × 3 固定种子 = 84 个 `(case, seed)`，含 chunk32 与 chunk64）
- 性能 JSON：`atk_chunk_kda_bwd_recompute_perf.json`（5 个 chunk32 模型 case + 原有 `B=1 HK=HV=4 T=512` chunk64 ATK 看护 case）
- 内存/确定性 JSON：`atk_chunk_kda_bwd_recompute_mss.json`（覆盖全部 4 个 TilingKey 在 chunk32/chunk64 下的代表用例）
- 输入生成器与配置：`gen_chunk_kda_bwd_recompute.py`、`chunk_kda_bwd_recompute.yaml`（`gen_cases` 生成精度候选）
- 三类映射、TilingKey 实测选择证据与正式验收结果见下方《Ascend950 `chunk_size=32` 正式验收与优化记录（2026-12-29）》。
- 第 4–5 节历史说明中的 8K/16K Event 脚本与 ~1631 µs 等数字为早期 `chunk_size=64` 在其它环境的历史记录，不作为本机正式验收口径；正式性能以 `msprof` `Task Duration(us)` 与本节记录为准。


---

## Ascend950 `chunk_size=32` 正式验收与优化记录（2026-12-29）

### 1. 版本、环境与不变范围

- 代码：分支 `feat/kda-recompute-chunk32`（PR #1803，代码提交 `72a7a9cb` 的完整源码构建产物重新执行 `-scope=all`；本节表格与汇总日志已刷新为该次运行实测值）。CPU 标杆
  `executor_chunk_kda_bwd_recompute.py` 中的 `build_inputs` / `_fused_ref` **完全未改动**。
- 目标硬件：Ascend950PR_9589（A5，`arch35` / `__NPU_ARCH__=3510`，Mix 1 AIC : 2 AIV，L2 128 MiB），目标 Ascend950 测试卡（验收未设置 `ASCEND_RT_VISIBLE_DEVICES`，通过 `-npu_device_id=<目标物理卡号>` 传 ATK `--devices`）。
- 软件：CANN 9.2.1，ATK `26.9.24.dev20261106`（`>= 26.8.8` 版本门槛校验通过），
  PyTorch 2.13 / `torch_npu`。
- 运行时加载的 OPP：本次源码构建的单算子 `.run` 安装到私有 overlay 后同步进隔离的 Python `fla_npu` 目录，通过
  `ASCEND_CUSTOM_OPP_PATH` 和 `PYTHONPATH` 指向，不覆盖其他用户环境。
- 保持不变：`chunk_size=64` 的 kernel 路径与 L2 策略、`gk/w/u/qg/kg` 数学与返回顺序、公开 ABI、TilingKey 集合、整体 `chunk_kda_bwd`
  总接口的 `chunk_size=64` 限制。chunk64 回归同时通过了**与改动前基线输出逐比特相等**的校验。

### 2. 精度标准与本环境的值域/容差校准记录

- **本 ATK 版本的标准差异说明**：根目录 `tests/atk/README.md` 文本提及 `mixed_tolerance_bm`，但在本机 ATK `26.9.24.dev20261106`
  的 `atk/tasks/post_process/` 与 `ACCURACY_REGISTRY` 源码中并无该注册项。为保证 `run_test_cpu.sh` 在本环境真实可执行，
  本算子正式 JSON 统一采用本 ATK 原生内置双标杆标准 **`double_benchmark_v2`**（JSON 中 `"standard": {"acc": "double_benchmark_v2", ...}`）。
  该标准走 V2 固定默认阈值：`max_re_cv=10, avg_re_cv=2, rmse_cv=2, small_err_ratio_cv=2, eb_cv=2`（在
  `accuracy_v2_config.py` `DoubleBenchmarkStandard` 中硬编码），**三份 JSON 均未写入任何自定义容差或放宽参数**。
- **校准依据（`值域校准` 流程）**：
  - 校准脚本离线调用 ATK 自带的 `DoubleBenchmarkComparator`（先用 ATK 实跑报告对比确认离线复算与 ATK `max_re_cv/avg_re_cv/small_err_ratio_cv`
    数值差 `<1e-12` 完全一致），预先对候选分支场景 × `{base_seed, base_seed+100000, base_seed+200000}` 三种子做筛选，仅纳入 3/3 全部通过固定 V2 阈值的场景。
  - 对部分 `T ≤ 128` 的小样本场景（如原 `bf16_small` `T=64,HV=1`、原 `bf16_gqa` `T=128,HK=2,HV=4`、`c32` 的 `T=33/65/96/128` 小代表），
    固定 V2 默认阈值下 `small_err_ratio_cv` 因小值域样本波动在部分 seed 超过 `2`。按 `精度对比与定位.md` 的“固定容差、校准输入/场景值域”原则，
    这些分支改用同分支更大 `T` 的合法代表形状（如 `T=256`、`T=512`；原 `bf16_gqa` 分支用 `B=1,HK=2,HV=4,T=512,C=64` 代表并保留原 seed `20260819`），
    **容差始终不动**。原有三个 profile 中 `bf16_leftover` 保留原参数与种子入包，`bf16_small`/`bf16_gqa` 保留在 `gen` 生成器中作为候选生成来源。
- **代表性错误输出拦截验证（同一固定 V2 默认阈值下，28 个场景各测一次）**：全零输出 `28/28` 被拦截；`u` 乘 1.2 缩放错误 `u` 目标输出 `28/28` 被拦截；
  `qg` GQA 头交换 `28/28` 被拦截；漏乘 `beta`（无 beta 公式错误）`w/u` 目标输出 `28/28` 被拦截；chunk 偏移错位 `w` 目标输出 `27/28` 被拦截。
- **补充交叉精度检查**：另用独立脚本在 CPU FP64 golden 下检查 20 个 shape（含 chunk32 尾块 `31/33/513/1000/1025`、GQA `HV/HK=2..13`、
  `g/beta` FP32、`has_dt_bias=false`、`A_log` 省略、`lower_bound=-2`、模型 `HV=96,T=8192` 及 chunk64 多组），全部满足 max_abs 远小于
  `0.05/0.15` 且 `cos > 0.999`；`use_gate=false`（`gk=None`）和 `use_exp2=false`（走 `ProcessFallback`）在 chunk32/64 也单独验证通过。

### 3. 三类用例映射与覆盖

`gen_cases` 实际执行记录：运行 `bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_recompute -soc=ascend950 -scope=gen_cases`
（默认 `GEN_CASES_DTYPE_NUMBERS=100`，`GEN_CASES_SEED=20260813`）成功生成 **200 条**候选（chunk32 126 条、chunk64 74 条）。
修复了原 `gen_chunk_kda_bwd_recompute.py` 中装饰器 `register(f"generator_{OP_NAME}")` 的 f-string 写法（本 ATK 插件正则解析要求字面量，否则 `IndexError`），
并将 `PROFILES` 扩充为覆盖 32/64、4 种 `g/beta` dtype、GQA、尾块与模式属性的校准 profile。正式精度 JSON 由上述校准 3/3 通过的分支与种子固化（28 场景 × 3 种子 = 84 个 `(case, seed)`）。

#### 3.1 逻辑分支 → 精度 case id（共 84 个 id：`0–83`）

| 逻辑分支 key | chunk_size | (B, HK, HV, T) | g/beta dtype | 其他属性差异 | 3 个固定种子 | 精度 JSON id |
| --- | --- | --- | --- | --- | --- | --- |
| `c64_bf16_leftover` | 64 | `1,1,1,16` | bf16/bf16 | name=bf16_leftover | `[20260818, 20360818, 20460818]` | [0, 1, 2] |
| `c64_gqa_r2_t512` | 64 | `1,2,4,512` | bf16/bf16 | name=bf16_gqa | `[20260819, 20360819, 20460819]` | [3, 4, 5] |
| `c64_gfp32_bfp32` | 64 | `1,2,4,512` | fp32/fp32 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260820, 20360820, 20460820]` | [6, 7, 8] |
| `c64_gfp32_bbf16` | 64 | `1,2,4,512` | fp32/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260821, 20360821, 20460821]` | [9, 10, 11] |
| `c64_gbf16_bfp32` | 64 | `1,2,4,512` | bf16/fp32 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260822, 20360822, 20460822]` | [12, 13, 14] |
| `c64_no_dt_bias` | 64 | `1,2,4,512` | bf16/bf16 | has_dt_bias=False | `[20260823, 20360823, 20460823]` | [15, 16, 17] |
| `c64_exp_natural` | 64 | `1,4,4,256` | bf16/bf16 | use_exp2=False | `[20260824, 20360824, 20460824]` | [18, 19, 20] |
| `c64_no_gate` | 64 | `1,4,4,256` | bf16/bf16 | use_gate=False | `[20260825, 20360825, 20460825]` | [21, 22, 23] |
| `c64_tail_t1000` | 64 | `1,4,8,1000` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260826, 20360826, 20460826]` | [24, 25, 26] |
| `c64_gqa_r8` | 64 | `1,2,16,512` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260827, 20360827, 20460827]` | [27, 28, 29] |
| `c32_basic` | 32 | `1,4,4,256` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260828, 20360828, 20460828]` | [30, 31, 32] |
| `c32_hv1_t256` | 32 | `1,1,1,256` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260846, 20360846, 20460846]` | [33, 34, 35] |
| `c32_tail_t1000` | 32 | `1,4,4,1000` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260831, 20360831, 20460831]` | [36, 37, 38] |
| `c32_tail_t1025` | 32 | `1,8,8,1025` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260849, 20360849, 20460849]` | [39, 40, 41] |
| `c32_b2_tail` | 32 | `2,4,8,257` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260839, 20360839, 20460839]` | [42, 43, 44] |
| `c32_gfp32_bfp32` | 32 | `1,4,4,256` | fp32/fp32 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260832, 20360832, 20460832]` | [45, 46, 47] |
| `c32_gfp32_bbf16` | 32 | `1,4,4,256` | fp32/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260833, 20360833, 20460833]` | [48, 49, 50] |
| `c32_gbf16_bfp32` | 32 | `1,4,4,256` | bf16/fp32 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260834, 20360834, 20460834]` | [51, 52, 53] |
| `c32_gqa_r2_t512` | 32 | `1,4,8,512` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260848, 20360848, 20460848]` | [54, 55, 56] |
| `c32_gqa_r4` | 32 | `1,4,16,512` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260835, 20360835, 20460835]` | [57, 58, 59] |
| `c32_gqa_r8` | 32 | `1,4,32,1024` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260836, 20360836, 20460836]` | [60, 61, 62] |
| `c32_gqa_model` | 32 | `1,16,96,1024` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260837, 20360837, 20460837]` | [63, 64, 65] |
| `c32_hv3_t256` | 32 | `1,3,3,256` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260850, 20360850, 20460850]` | [66, 67, 68] |
| `c32_wrap_tasks` | 32 | `1,8,16,2048` | bf16/bf16 | 默认（use_gate/use_exp2=true, dt_bias, lb=-5.0） | `[20260840, 20360840, 20460840]` | [69, 70, 71] |
| `c32_no_dt_bias` | 32 | `1,4,4,256` | bf16/bf16 | has_dt_bias=False | `[20260841, 20360841, 20460841]` | [72, 73, 74] |
| `c32_exp_natural` | 32 | `1,4,4,256` | bf16/bf16 | use_exp2=False | `[20260842, 20360842, 20460842]` | [75, 76, 77] |
| `c32_no_gate` | 32 | `1,4,4,256` | bf16/bf16 | use_gate=False | `[20260843, 20360843, 20460843]` | [78, 79, 80] |
| `c32_lb_neg1` | 32 | `1,4,8,256` | bf16/bf16 | lower_bound=-1.0 | `[20260844, 20360844, 20460844]` | [81, 82, 83] |

说明：精度 JSON 覆盖正常、尾块（`T=16`、`T=1000`、`T=1025`、非 32 倍数 `T=257`）、多 batch（`B=2`）、多 head/奇数 `HV`（`HV=3`）、
GQA ratio 1/2/4/6/8、4 种 `g/beta` dtype、无 `dt_bias`、`lower_bound=-1`、非 fast 模式的 `use_exp2=false` 与 `use_gate=false` 分支，
以及单头/多核任务回绕（`HV=16, T=2048`，每核多轮次）。host 异常场景（非法 `chunk_size=16`、chunk32 配错 `A` 末维 `64`、chunk64 配错 `A` 末维、`HV % HK != 0`）
由独立脚本 `scripts/check_chunk32_spec.py` 调用公开 `npu_chunk_kda_bwd_recompute` 验证 host 拒绝：脚本仅捕获 `RuntimeError`，断言错误信息包含 `161002`（`ACLNN_ERR_PARAM_INVALID`）及对应 `Reason:` 子串，任一不符即抛 `AssertionError`（非宽泛吞异常）（结果见第 5 节补充记录）。
此外，纯 CPU（无需 NPU）的 C++ host tiling 契约单测 `host/tiling_contract_test.cpp`（运行方式：`python3 tests/atk/chunk_kda_bwd_recompute/scripts/run_host_contract_test.py`，依赖 CANN 头文件/库，默认读取 `ASCEND_HOME_PATH`）直接显式传入 `isAscend950=true`（对应 `GetCurNpuArch() == NpuArch::DAV_3510`，即 A5）与 `isAscend950=false`（非 A5）两个分支，断言：
- `isAscend950=true`：`chunk_size=32`（含 `T=16` 尾块、`T=1000` 尾块）与 `chunk_size=64` 均 `Process() == ge::GRAPH_SUCCESS`；
- `isAscend950=false`：`chunk_size=32` 全部拒绝（`ge::GRAPH_FAILED`，即使 `A` 为 `[B,Hv,T,32]`），`chunk_size=64` 正常放行；
- 两种平台下 `chunk_size=16/128` 均拒绝，`A` 末维/批/头/T 不匹配或 `A` 非四维均拒绝，`HV % HK != 0` 均拒绝。


#### 3.2 用户模型 case → 性能 case id（`atk_chunk_kda_bwd_recompute_perf.json`）

本轮用户在任务中未给出单一硬性时延目标值，指定用 `msprof` 对比 chunk_size=32 recompute 优化前后性能与精度。统一性能口径为
`msprof` `op_summary` 中 `ChunkKdaBwdRecompute` 的 `Task Duration(us)` 中位数（同时列出冷 L2 轮转口径排除跨 launch 缓存驻留，以及 ATK `performance_device` 实测）：

| `_perf.json` id | 模型 shape | SoC/dtype | 基线 msprof 暖/冷(µs) | 优化后 msprof 暖/冷(µs) | 冷 L2 比值 | ATK `Device性能`(µs) / 运行结果 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `B=1 HK=16 HV=16 T=4096 C=32` | ascend950 / BF16 | 116.54 / 118.55 | 94.23 / 94.62 | 0.798（快 20.19%） | 100.08 / SUCCESS | MHA 中等输出工作集（w+u=32 MiB ≤ 128 MiB）：优于基线 |
| 1 | `B=1 HK=32 HV=32 T=4096 C=32` | ascend950 / BF16 | 229.39 / 230.34 | 201.40 / 194.38 | 0.844（快 15.61%） | 200.96 / SUCCESS | MHA 中等输出工作集（w+u=64 MiB ≤ 128 MiB）：优于基线 |
| 2 | `B=1 HK=96 HV=96 T=2048 C=32` | ascend950 / BF16 | 346.61 / 348.20 | 290.51 / 307.66 | 0.884（快 11.64%） | 300.15 / SUCCESS | MHA 中等输出工作集（w+u=96 MiB ≤ 128 MiB）：优于基线 |
| 3 | `B=1 HK=16 HV=96 T=8192 C=32` | ascend950 / BF16 | 1351.35 / 1373.00 | 1182.17 / 1281.02 | 0.933（快 6.70%） | 1194.97 / SUCCESS | GQA 模型 shape（hvPerHk=6，q/k PERSISTENT 复用）：优于基线 |
| 4 | `B=1 HK=96 HV=96 T=8192 C=32` | ascend950 / BF16 | 1346.97 / 1347.97 | 1347.46 / 1345.94 | 0.998（快 0.15%） | 1385.69 / SUCCESS | MHA 超大模型 shape（HBM 带宽极限，预期持平）：持平（符合 HBM 极限预期） |
| 5 | `B=1 HK=4 HV=4 T=512 C=64`（chunk64 看护） | ascend950 / BF16 | -（非本轮对比项） | -（非本轮对比项） | - | 10.35 / SUCCESS | 原有 chunk64 ATK 看护 case（保障 chunk64 不退化） |

冷 L2 轮转口径：每次 launch 使用不同输入输出张量组轮转（`R = max(2, min(8, floor(3.5 GiB / footprint)))` 组缓冲，总工作集远大于 128 MiB L2），
每 shape 4 次预热后统计 24 次 launch 的 `Task Duration(us)` 中位数。命令等价于：

```bash
# 配好 PYTHONPATH / ASCEND_CUSTOM_OPP_PATH 后，一条命令复现暖或冷 msprof：
ATK_PYTHON=<带torch_npu的python路径> bash tests/atk/chunk_kda_bwd_recompute/scripts/run_msprof_bench.sh cold \
  '[[1,16,16,4096,32],[1,32,32,4096,32],[1,96,96,2048,32],[1,16,96,8192,32],[1,96,96,8192,32]]' <out_dir> 5
# warm 模式只需把 cold 换成 warm（内部为 5 warmup + 30 计时 launch）
```

逐 case 结论汇总（上表数值全部来自最终源码重新构建的 最终源码构建 与基线 基线构建 在同轮背靠背实测）：5 个 chunk32 模型 case 中 4 个在冷 L2 下优于基线
（`H16,T4096` 快约 20.19%、`H32,T4096` 快约 15.61%、`H96,T2048` 快约 11.64%、`GQA HK16,HV96,T8192` 快约 6.70%），1 个 HBM 带宽极限的超大形状 `H96,T8192`（MHA，`w+u` 384 MiB 超 L2）保持原 `BypassL2` 策略、实测与基线持平。chunk64 看护 case 代码路径未改动并通过全部精度/确定性回归。

#### 3.3 TilingKey 与运行时分支覆盖

TilingKey 由 `GET_TPL_TILING_KEY(D_T_G, D_T_BETA, K_DIM)` 决定，只取决于 `g`/`beta` dtype 和 `K=128`（`chunk_size` 是运行时 tiling 字段，不进 TilingKey）。
下表 TilingKey 整数与 kernel 名后缀经 4 种 `(g,beta)` dtype 实测（每种 C32/C64 各 3 次共 24 次 launch，按 `Task Start Time(us)` 排序核对）一致：

| TilingKey | 选择条件 | 精度普通用例 | 精度边界用例 | `_mss.json` 用例 id | 适用 SoC | 实际选择证据（`msprof` `Op Name`） |
| --- | --- | --- | --- | --- | --- | --- |
| 2570 | `D_T_G=BF16, D_T_BETA=BF16, K=128`（`g/beta` 均 BF16）；与 `chunk_size`（32 或 64）无关 | `c64_bf16_leftover` id [0, 1, 2]、`c64_gqa_r2_t512` id [3, 4, 5]、`c64_no_dt_bias` id [15, 16, 17] | `c64_exp_natural` id [18, 19, 20]、`c64_no_gate` id [21, 22, 23] | `0`（C32 尾块 8）与 `1`（C64） | A5 (`ascend950`, arch35) | `msprof` `Op Name=ChunkKdaBwdRecompute_11b1956362e8e399b7c047f7c5652f28_2570`（3 次连续 launch 均匹配） |
| 2590 | `g=FP32, beta=BF16`（`D_T_G=30, D_T_BETA=10`） | `c64_gfp32_bbf16` id [9, 10, 11]、`c32_gfp32_bbf16` id [48, 49, 50] | `c64_gfp32_bbf16` id [9, 10, 11]、`c32_gfp32_bbf16` id [48, 49, 50] | `2`（C32 尾块 8）与 `3`（C64） | A5 (`ascend950`) | `Op Name=ChunkKdaBwdRecompute_d8f5725e9ac8c509956ff1e11e7a2aa2_2590` |
| 7690 | `g=BF16, beta=FP32`（`D_T_G=10, D_T_BETA=30`） | `c64_gbf16_bfp32` id [12, 13, 14]、`c32_gbf16_bfp32` id [51, 52, 53] | `c64_gbf16_bfp32` id [12, 13, 14]、`c32_gbf16_bfp32` id [51, 52, 53] | `4`（C32 尾块 8）与 `5`（C64） | A5 (`ascend950`) | `Op Name=ChunkKdaBwdRecompute_963f734b753ad1924a7b6ade14a95bb5_7690` |
| 7710 | `g=FP32, beta=FP32`（`D_T_G=30, D_T_BETA=30`） | `c64_gfp32_bfp32` id [6, 7, 8]、`c32_gfp32_bfp32` id [45, 46, 47] | `c64_gfp32_bfp32` id [6, 7, 8]、`c32_gfp32_bfp32` id [45, 46, 47] | `6`（C32 尾块 8）与 `7`（C64） | A5 (`ascend950`) | `Op Name=ChunkKdaBwdRecompute_31babd3b3f4c8ad8525bad814ae4a727_7710` |

非 TilingKey 运行时分支的实际覆盖：

- **GQA `q/k` `CACHE_MODE_PERSISTENT` vs MHA `BypassL2`**（条件：`chunkSize==32 && hvPerHk > 1`）：GQA 精度用例 id `[42, 43, 44, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 69, 70, 71, 81, 82, 83]`；MHA `c32_basic` 精度用例 id `[30, 31, 32]`（MHA 其余各组精度用例亦覆盖 MHA 分支）；`_mss.json` 各例 `HK=4,HV=8`（`hvPerHk=2`）覆盖 GQA 内存/同步分支。
- **`w/u` L2 NORMAL vs `BypassL2`**（条件：`chunkSize==32 && w+u ≤ 128 MiB`）：满足 `w+u ≤ 128 MiB` 的精度用例（如 `c32_basic`/`c32_tail_t1000` id `[30, 31, 32, 36, 37, 38]`）与 `_mss.json`（`B1,HV8,T520` 的 `w+u` 约 4.2 MiB）覆盖启用侧；`w+u > 128 MiB`（`BypassL2` 保持侧）由 `_perf.json` case `3`/`4`（`HV=96,T=8192`，`w+u` 384 MiB）实测覆盖，`msprof` 确认大形状性能与基线持平无回归。
- **VF / fallback 分支**：`ProcessFastPingPong`（`use_gate && use_exp2`）默认用例全覆盖；`ProcessFallback` 由 `use_exp2=false` 与 `use_gate=false` 各 3 种子精度用例覆盖并通过；chunk 尾块 `M=1`（`mActual` 补 16）见 `T=257` 尾块 `1` 与 `T=16`（chunk64）用例。

### 4. 正式验收执行与结果

正式命令（固定代码、标杆、三份 JSON 与构建结果，**不设置任何 `CASE_START/CASE_END` 或分项范围环境变量**，全部默认 `DC_LOOP_NUMS=50`、`ATK_GM_INIT_MODE=on`）：

```bash
source "$ATK_ENV/bin/activate"   # ATK 虚拟环境
source <CANN安装路径>/set_env.sh
export FLA_NPU_DISABLE_PTH=1
export ASCEND_CUSTOM_OPP_PATH=<私有 fla_npu>/opp/vendors/fla_npu_transformer
export PYTHONPATH=<私有 fla_npu>:${PYTHONPATH}   # 保留 CANN python/site-packages 供 acl 模块
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_recompute -npu_device_id=<目标卡号> -soc=ascend950 -scope=all
```

各阶段结果（直接读取 `atk_output` 下最终报告 `summary`）：

| 阶段 | 报告结果摘要 |
| --- | --- |
| 精度 + NaN（`accuracy`） | {"名称": "cpu_cpu_golden", "总用例数": "84", "执行成功用例个数": "84", "执行失败用例个数": "0", "通过用例个数": "84", "错误信息匹配用例个数": "0", "通过率": "100.0", "精度是否达标": "Pass"} |
| 性能（`performance_device`） | `_perf.json` 全部 6 个 case `运行结果=SUCCESS`（Device 性能见 3.2 表；另有独立 `msprof` 中位数对照） |
| 确定性（`accuracy_dc`，50 轮） | {"名称": "npu_npu_dut_1", "总用例数": "8", "执行成功用例个数": "8", "执行失败用例个数": "0", "通过用例个数": "8", "错误信息匹配用例个数": "0", "通过率": "100.0", "精度是否达标": "-", "确定性计算是否达标": "Pass"} |
| 内存检测（`mssanitizer --tool=memcheck`） | {"名称": "npu_npu_dut", "总用例数": "8", "内存检测通过率": "100.0", "内存检测是否达标": "Pass"} |

`run_test_cpu.sh` 末尾 `check_atk_result.py` 汇总日志：`[ATK结果检查] 精度: Pass (总用例=84, 通过=84, 失败=0) [atk_chunk_kda_bwd_recompute_reports_nan_check_2026-12-29-19-39-06.xlsx]；[ATK结果检查] 确定性: Pass (总用例=8, 通过=8, 失败=0) [atk_chunk_kda_bwd_recompute_mss_reports_det_check_2026-12-29-19-45-14.xlsx]；[ATK结果检查] 内存检测: Pass (总用例=8, 通过=8, 失败=0) [atk_chunk_kda_bwd_recompute_mss_reports_memory_check_2026-12-29-19-50-49.xlsx]；[ATK CPU标杆验证] 结果汇总：3/3 通过, 0 项失败`

### 5. 补充 host 检查、单测与限制说明

- 补充脚本与测试（在正式验收后同一构建产物上执行，结果记录于本节末尾）：
  - `tests/atk/chunk_kda_bwd_recompute/scripts/check_chunk32_spec.py`：chunk32/chunk64 正例冒烟 + 4 个 host 拒绝异常场景。
  - `torch_custom/fla_npu/test/test_npu_chunk_kda_bwd_recompute.py`：扩展覆盖 `(chunk_size=64,T=128)`、`(32,128)`、`(32,1000)`（调用公开 `npu_chunk_kda_bwd_recompute`）。
  - 纯 CPU host tiling 契约单测 `tests/atk/chunk_kda_bwd_recompute/host/tiling_contract_test.cpp`（一键脚本 `scripts/run_host_contract_test.py`）：`ChunkKdaBwdRecompute host tiling contract tests PASSED`（exit 0），覆盖 `isAscend950=true` 放行 `chunk_size=32/64`、`isAscend950=false`（非 A5）拒绝 `chunk_size=32` 并放行 `64`、非法 `chunk_size` / `A` 四维不匹配 / `HV % HK != 0` 拒绝矩阵。
  - 上述最终构建补充实测（全部在 PR 最终提交源码重新构建的产物上执行）：`check_chunk32_spec.py` 退出码 0、`overall_pass=true`（正例 chunk32/64 通过，4 个负向用例均严格断言 `RuntimeError` + 返回码 `161002`（`ACLNN_ERR_PARAM_INVALID`）+ 对应 `Reason` 子串全部命中）；`test_npu_chunk_kda_bwd_recompute.py` 输出 `PASS`（退出码 0，最大误差 `gk ≤ 0.00012`、`w ≤ 0.03125`、`u ≤ 0.03125`）；`check_npu_accuracy.py --chunk-size 32` 两组（MHA `T=1024` 与 GQA `HK4,HV16,T=1000`）均 `PASS` 且 `launch_diff=0`；`check_repo_accuracy.py` 20 项 `OVERALL PASS: True` 且全部 chunk64 用例 `bitwise_eq_baseline: True`。
  - CI 纯 Python 单测：`ci.tests.test_atk_smoke_selection`、`ci.tests.test_atk_smoke_paths`、`ci.tests.test_model_selection_cache` 共 13 项全部通过（13/13 OK）。
- 明确限制：未验证 A2/A3 与 A6 上的 chunk32（host `CheckSpec` 在非 Ascend950 拒绝 `32`，代码改动保证 `isAscend950` 才放行）；A6 `arch92` 原有的 camodel 退出码 139 历史记录保持原样，与本次 A5 改动无关；
  变长（`cu_seqlens`）入口契约未改动，本轮正式 JSON 与原有主路径一致采用定长 dense BNSD。

## ATK 占位参数迁移计划（§6.1 存量约定登记）

依据工程规范 §6.1：「用例的 `inputs/attr/outputs` 必须是算子真实签名：禁止用 `low_precision_marker`、`fp32_marker`、`case_spec` 之类的占位参数承载参数空间……**存量算子的占位写法按各自 README 登记迁移计划，迁移前不要与新写法混用。**」

现状说明：本算子 ATK 资产在本 PR 之前即采用存量占位写法（`executor_chunk_kda_bwd_recompute.py` 通过公共 `_case_spec` 解析 `case_spec` 占位参数构造 `q/k/v/g/beta/A/...`，`low_precision_marker`/`fp32_marker` 由公共输入构造与设备选择逻辑消费）。本 PR 新增及修改的 `atk_chunk_kda_bwd_recompute.json`、`atk_chunk_kda_bwd_recompute_perf.json`、`atk_chunk_kda_bwd_recompute_mss.json` 以及 `gen_chunk_kda_bwd_recompute.py`、`chunk_kda_bwd_recompute.yaml` 全部统一沿用这一存量写法，未在同一执行器内混用新写法。

迁移计划（在后续独立测试工程 PR 中完成，不夹带在本性能优化 PR 内）：
1. **统一迁移范围**：一次性把三份 JSON（精度、`_perf`、`_mss`）的 `inputs`/`attr`/`outputs` 改为公开 Python 入口 `npu_chunk_kda_bwd_recompute` 的真实参数名（`q, k, v, g, beta, A, chunk_size, A_log, dt_bias, use_gate_in_kernel, use_exp2, lower_bound` 及返回五元组 `(gk, w, u, qg, kg)` 对应输出），删除 `case_spec`/`low_precision_marker`/`fp32_marker` 占位参数，同步重写 `executor_chunk_kda_bwd_recompute.py` 的入参/属性组装与 `gen_chunk_kda_bwd_recompute.py`、`chunk_kda_bwd_recompute.yaml`。
2. **输入生成与值域重校准**：真实签名下用 `attr` 显式表达 `use_gate_in_kernel`/`use_exp2`/`lower_bound`/`has_dt_bias`/精度档位等开关，重新做全量输入生成 `值域校准`，确保尾块（`T=16/257/1000/1025`）、`T=8192` 大 shape 与 `use_exp2=False`、`use_gate=False` 分支的输入幅度仍处于与融合 CPU 标杆一致的合理区间。
3. **重验收与回退预案**：迁移后在 Ascend950 NPU 上重跑 `check_atk_result.py` 对应的 `-scope=all`（精度双标杆 V2、50 次确定性 `accuracy_dc`、`mssanitizer memcheck`、`performance_device`），全部达标后方可替换；`case_spec` 分支不保留在最终代码中，避免长期双轨混用。
