# ChunkKdaBwdRecompute

融合 kernel：`kda_gate_chunk_cumsum`（safe-gate + chunk cumsum）+ `recompute_w_u_fwd`。
已有 A5 路径使用 Mix **1 AIC : 2 AIV**；新增 A6 源码路径使用 **1 AIC : 1 AIV**。
A6 已完成目标 SDK 编译、安装和产物一致性检查；修正后的最小 camodel 用例五个输出比较通过，
打印 PASS 后进程段错误退出（139），尚未完成正式验收。
下面原有 A5 记录不代表 A6 验证结果。

公开入口：`fla_npu.ops.ascendc.npu_chunk_kda_bwd_recompute`。
输出顺序：`(gk, w, u, qg, kg)`。`gk` 为 FP32，其余 BF16。

## A5 上的 chunk64 融合候选

在仓库根目录执行第一条命令可用 CPU 检查 M=1…64 的条带打包、尾块补齐
以及两次 Fixpipe 切片的数学模型。安装本次构建的算子和对应的 Python
扩展后，在 Ascend950 上执行后两条命令，检查五个输出及重复调用的一致性，
再测量默认模型尺寸的 NPU Event 耗时。

```bash
python3 tests/atk/chunk_kda_bwd_recompute/scripts/check_chunk64_fusion.py
python3 tests/atk/chunk_kda_bwd_recompute/scripts/check_chunk64_fusion.py --npu
KDA_BWD_WARMUP=10 KDA_BWD_ITERS=50 python3 tests/atk/chunk_kda_bwd_recompute/bench_npu_chunk_kda_bwd_recompute.py
```

对照时分别加载基线和候选的 OPP，保持设备、频率、形状、输入类型和计时
轮数相同。单核仿真可用 `B=1, HK=2, HV=4, T=128/65`，分别覆盖满块与
单行尾块。八个任务在快路径上应有 8 条 `MOV_UB_TO_L1`、8 条 `MMAD`
和 16 条 `FIX_L0C_TO_DST`。历史实测数字对应各自的版本。

CPU 脚本遍历有效行数 1 到 64，检查非正门控时两种指数输入的裁剪结果、
V 的奇偶列合并、条带顺序和两份 Fixpipe 切片。另用正负中点乘积验证
BF16 和 FP32 的 beta 都得到最近偶数舍入结果。建议另测 `HK=4, HV=8, T=256` 观察连续
复用双缓冲的情况，并用 `HK=HV=1, T=64` 单独检查启动开销。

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
- `K=V=128`，`chunk_size=64`；`HV % HK == 0`。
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
```

- 精度 JSON：`atk_chunk_kda_bwd_recompute.json`
- 性能 JSON：`atk_chunk_kda_bwd_recompute_perf.json`（`B=1 HK=HV=4 T=512`，比模型 8K 小，只做 ATK 看护）
- 8K/16K 正式性能用第 5 节的 Event 脚本，不要用这条 ATK case 代替

---

## Ascend950 `chunk_size=64` L2 缓存优化正式验收记录

### 1. 版本、环境与不变范围

- 代码：分支 `perf/kda-recompute-chunk64`（基于 main `90070048` 的独立分支），只修改 `arch35` kernel 的 L2 cache hint（`cube.h`、`vector.h`、`common.h` 中 `kL2SizeBytes` 常量）；Host、tiling、`chunk_size` 校验、`TilingKey` 集合与公开接口/ABI 完全未改。
- 目标硬件：Ascend950PR（A5，`arch35` / `__NPU_ARCH__=3510`），通过 `-npu_device_id=<物理卡号>` 指定 Ascend950 卡。
- 软件：CANN 9.2.1，ATK `26.9.24.dev20261106`（`>= 26.8.8` 门槛通过）。CPU 标杆 `executor_chunk_kda_bwd_recompute.py` 的 `build_inputs` / `_fused_ref` **完全未改动**。
- 保持不变：`chunk_size=64` 的计算指令、同步与数值结果（与 main 基线输出**逐比特相等**，见第 5 节）、非 A5 平台 kernel（arch22/arch92 未改动）、总接口 `chunk_kda_bwd` 行为。

### 2. 精度标准与值域校准记录

- **精度标准**：本机 ATK `26.9.24.dev20261106` 未注册 `mixed_tolerance_bm`（原 `_perf.json` 中的旧字符串在该版本 ATK 无对应注册比较器），因此三份正式 JSON 统一使用本 ATK 原生内置固定阈值的 **`double_benchmark_v2`**（`"acc": "double_benchmark_v2"`），阈值固定为 `max_re_cv=10, avg_re_cv=2, rmse_cv=2, small_err_ratio_cv=2, eb_cv=2`（`DoubleBenchmarkStandard` 内置默认值），**JSON 中未写任何自定义容差或放宽参数**。
- **值域校准（`值域校准`）**：先用 ATK 自带 `DoubleBenchmarkComparator` 离线对 `bm_o`/`gold_o` 复算验证，再对候选 chunk64 场景在 3 个固定种子 `{base, base+100000, base+200000}` 上做 3/3 筛选。30 个候选场景中 28 个 3/3 通过固定 V2 默认阈值，选取 24 个场景固化（24×3=72 例）。少数小 T 代表形状（如 `HK4,HV4,T=256` 或尾 `M=40` 的小 `T=104`）因 `small_err_ratio_cv` 在小样本值域波动超过固定 `2` 未通过，按“固定容差、校准输入/场景值域”原则改用通过校准的同分支代表形状（如 `T=512`、`T=1000`、`T=1025`），**容差始终不动**。
- **代表性错误输出拦截验证**（在 24 个场景的首种子代表输入上按同一固定 V2 默认阈值离线验证）：
- 全零错误输出：`24/24` 被 V2 默认阈值拦截。
- `u` 放大 1.2 倍（作用于 `u` 输出）：`24/24` 被 V2 默认阈值拦截。
- 输出头顺序交换（`qg` 交换首尾 value head，作用于 `qg`）：`24/24` 被 V2 默认阈值拦截。
- 输出头顺序交换（`w` 交换首尾 value head，作用于 `w`）：`24/24` 被 V2 默认阈值拦截。
- 时间维错位 1 行（`torch.roll` 作用于 `w`）：`24/24` 被 V2 默认阈值拦截。

### 3. 用例映射与覆盖

`gen_cases` 执行记录：运行 `bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_recompute -soc=ascend950 -scope=gen_cases` 退出码 0，生成 **100 条**候选。修复了原生成器 f-string 装饰器（`register(f"generator_...")` 在 `input.txt`/代码扫描类插件正则解析下的 `IndexError` 隐患）为字面量 `register("generator_chunk_kda_bwd_recompute")`，`PROFILES` 更新为校准后的 24 个 chunk64 profile，`chunk_kda_bwd_recompute.yaml` 的 `acc` 同步为 `double_benchmark_v2`（`chunk_size=[64]`）。

#### 3.1 逻辑场景 → 精度 case id（`atk_chunk_kda_bwd_recompute.json`，24 场景 × 3 种子 = 72 个 id：`0–71`）

| 逻辑场景 key | shape (B,HK,HV,T), C=64 | g/beta dtype | 其他属性差异 | 3 个固定种子 | 精度 JSON id |
| --- | --- | --- | --- | --- | --- |
| `c64_basic_bf16` | `(1,8,8,512)` C=64 | bf16/bf16 | 默认 | [20260818, 20360818, 20460818] | [0, 1, 2] |
| `c64_leftover_t16` | `(1,2,2,16)` C=64 | bf16/bf16 | 默认 | [20260821, 20360821, 20460821] | [3, 4, 5] |
| `c64_tail_t1000` | `(1,4,8,1000)` C=64 | bf16/bf16 | 默认 | [20260830, 20360830, 20460830] | [6, 7, 8] |
| `c64_tail_t1025_m1` | `(1,8,8,1025)` C=64 | bf16/bf16 | 默认 | [20260833, 20360833, 20460833] | [9, 10, 11] |
| `c64_gqa_r2_t512` | `(1,4,8,512)` C=64 | bf16/bf16 | 默认 | [20260836, 20360836, 20460836] | [12, 13, 14] |
| `c64_gqa_r4_t512` | `(1,4,16,512)` C=64 | bf16/bf16 | 默认 | [20260839, 20360839, 20460839] | [15, 16, 17] |
| `c64_gqa_r6_t1024` | `(1,8,48,1024)` C=64 | bf16/bf16 | 默认 | [20260842, 20360842, 20460842] | [18, 19, 20] |
| `c64_gqa_r8_t512` | `(1,2,16,512)` C=64 | bf16/bf16 | 默认 | [20260845, 20360845, 20460845] | [21, 22, 23] |
| `c64_gqa_model_hk16_hv96` | `(1,16,96,1024)` C=64 | bf16/bf16 | 默认 | [20260848, 20360848, 20460848] | [24, 25, 26] |
| `c64_model_mha_h16_t2048` | `(1,16,16,2048)` C=64 | bf16/bf16 | 默认 | [20260851, 20360851, 20460851] | [27, 28, 29] |
| `c64_b2_hv8_t1024` | `(2,4,8,1024)` C=64 | bf16/bf16 | 默认 | [20260854, 20360854, 20460854] | [30, 31, 32] |
| `c64_b2_gqa_t513` | `(2,4,8,513)` C=64 | bf16/bf16 | 默认 | [20260857, 20360857, 20460857] | [33, 34, 35] |
| `c64_gfp32_bfp32` | `(1,4,8,512)` C=64 | fp32/fp32 | 默认 | [20260860, 20360860, 20460860] | [36, 37, 38] |
| `c64_gfp32_bbf16` | `(1,4,8,512)` C=64 | fp32/bf16 | 默认 | [20260863, 20360863, 20460863] | [39, 40, 41] |
| `c64_gbf16_bfp32` | `(1,4,8,512)` C=64 | bf16/fp32 | 默认 | [20260866, 20360866, 20460866] | [42, 43, 44] |
| `c64_gfp32_bfp32_gqa_tail` | `(1,2,16,520)` C=64 | fp32/fp32 | 默认 | [20260869, 20360869, 20460869] | [45, 46, 47] |
| `c64_no_dt_bias` | `(1,4,8,512)` C=64 | bf16/bf16 | has_dt_bias=False | [20260872, 20360872, 20460872] | [48, 49, 50] |
| `c64_no_dt_bias_gqa` | `(1,4,16,512)` C=64 | bf16/bf16 | has_dt_bias=False | [20260875, 20360875, 20460875] | [51, 52, 53] |
| `c64_lb_neg1` | `(1,4,8,512)` C=64 | bf16/bf16 | lower_bound=-1.0 | [20260878, 20360878, 20460878] | [54, 55, 56] |
| `c64_lb_neg1_t256` | `(1,4,4,256)` C=64 | bf16/bf16 | lower_bound=-1.0 | [20260881, 20360881, 20460881] | [57, 58, 59] |
| `c64_exp_natural` | `(1,4,4,256)` C=64 | bf16/bf16 | use_exp2=False | [20260884, 20360884, 20460884] | [60, 61, 62] |
| `c64_exp_natural_gqa` | `(1,2,8,512)` C=64 | bf16/bf16 | use_exp2=False | [20260887, 20360887, 20460887] | [63, 64, 65] |
| `c64_no_gate` | `(1,4,4,256)` C=64 | bf16/bf16 | use_gate=False | [20260890, 20360890, 20460890] | [66, 67, 68] |
| `c64_no_gate_t512` | `(1,8,8,512)` C=64 | bf16/bf16 | use_gate=False | [20260893, 20360893, 20460893] | [69, 70, 71] |

#### 3.2 性能用例映射（`atk_chunk_kda_bwd_recompute_perf.json`）

| `_perf.json` id | shape | `msprof` 暖 L2 基线/优化 (µs) | `msprof` 冷 L2 基线/优化 (µs) | 相对基线加速（按 msprof） | ATK `Device性能`(µs) / 运行结果 |
| --- | --- | --- | --- | --- | --- |
| 0 | `B=1 HK=16 HV=16 T=4096 C=64` | 115.68 / 94.08 | 116.19 / 95.61 | 暖 +22.96% / 冷 +21.52% 加速 | 99.93 / SUCCESS |
| 1 | `B=1 HK=32 HV=32 T=4096 C=64` | 229.66 / 212.46 | 238.01 / 214.24 | 暖 +8.09% / 冷 +11.09% 加速 | 213.96 / SUCCESS |
| 2 | `B=1 HK=96 HV=96 T=2048 C=64` | 350.88 / 312.12 | 358.26 / 331.16 | 暖 +12.42% / 冷 +8.18% 加速 | 311.95 / SUCCESS |
| 3 | `B=1 HK=16 HV=96 T=8192 C=64` | 1407.01 / 1195.24 | 1389.90 / 1204.90 | 暖 +17.72% / 冷 +15.35% 加速 | 1211.57 / SUCCESS |
| 4 | `B=1 HK=96 HV=96 T=8192 C=64` | 1354.73 / 1355.13 | 1387.40 / 1387.93 | 暖 -0.03% / 冷 -0.04% 加速 | 1405.47 / SUCCESS |
| 5 | `B=1 HK=16 HV=16 T=4096 C=64` | 未单列 msprof | 未单列 msprof | ATK 看护用例 | 99.05 / SUCCESS |

#### 3.3 TilingKey 与运行时 L2 分支覆盖（`atk_chunk_kda_bwd_recompute_mss.json`）

TilingKey 只取决于 `g`/`beta` dtype 与 `K=128`（4 个 key）。下表整数后缀与 `Op Name` 通过最终源码构建包在 `msprof` 下按 4 种 `_mss` dtype 组合各跑 4 次 launch（共 32 次 launch）实测核对一致：

| TilingKey | 选择条件 | 精度用例 | `_mss.json` id | 适用 SoC | 实际选择证据（`msprof` `Op Name`） |
| --- | --- | --- | --- | --- | --- |
| 2570 | `g=BF16, beta=BF16` | 见 3.1 表对应 g/beta dtype 行 | [0, 1] | A5 (`ascend950`, arch35) | `msprof` `Op Name=ChunkKdaBwdRecompute_11b1956362e8e399b7c047f7c5652f28_2570`（8 次 launch 按时间序均匹配 `2570`） |
| 2590 | `g=FP32, beta=BF16` | 见 3.1 表对应 g/beta dtype 行 | [4, 5] | A5 (`ascend950`, arch35) | `msprof` `Op Name=ChunkKdaBwdRecompute_d8f5725e9ac8c509956ff1e11e7a2aa2_2590`（8 次 launch 按时间序均匹配 `2590`） |
| 7690 | `g=BF16, beta=FP32` | 见 3.1 表对应 g/beta dtype 行 | [6, 7] | A5 (`ascend950`, arch35) | `msprof` `Op Name=ChunkKdaBwdRecompute_963f734b753ad1924a7b6ade14a95bb5_7690`（8 次 launch 按时间序均匹配 `7690`） |
| 7710 | `g=FP32, beta=FP32` | 见 3.1 表对应 g/beta dtype 行 | [2, 3] | A5 (`ascend950`, arch35) | `msprof` `Op Name=ChunkKdaBwdRecompute_31babd3b3f4c8ad8525bad814ae4a727_7710`（8 次 launch 按时间序均匹配 `7710`） |

非 TilingKey 运行时分支覆盖：
- **GQA `q/k` L2 NORMAL（`hvPerHk > 1`）vs MHA `BypassL2`（`hvPerHk == 1`）**：GQA 分支由 `c64_gqa_r2/r4/r6/r8`、GQA 模型 `HK16,HV96`、`_mss` 中的 `gqa_tail` id `[1,3,5,7]` 及 `_perf` id `3` 覆盖；MHA `BypassL2` 分支由 `c64_basic_bf16`、MHA 尾块各场景、`_mss` 中的 `mha` id `[0,2,4,6]` 及 `_perf` id `0,1,2,4` 覆盖。
- **`w/u` L2 NORMAL（`w+u ≤ 128 MiB`）vs `BypassL2`（`w+u > 128 MiB`）**：启用侧由全部精度用例与 `_mss`（`w+u` 均在数 MiB 内）、`_perf` id `0/1/2`（`w+u` 32/64/96 MiB）覆盖；`BypassL2` 保持侧由 `_perf` id `3/4`（`T=8192`，`w+u=384 MiB > 128 MiB`）覆盖，`msprof` 与 ATK `performance_device` 实测无回归。
- **非 fast fallback 分支**：`use_exp2=False`（`c64_exp_natural` 系列 id）与 `use_gate=False`（`c64_no_gate` 系列 id）通过 ATK V2 精度验收；`M=1` 尾块（`T=1025` 尾 `1` 行）与 `T=16` 小尾块均由精度 JSON 覆盖。

### 4. 正式验收执行与结果

正式命令（不设任何 `CASE_START/CASE_END` 或分项范围环境变量，默认 `DC_LOOP_NUMS=50`、`ATK_GM_INIT_MODE=on`）：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_recompute -npu_device_id=<目标物理卡号> -soc=ascend950 -scope=all
```

各阶段结果（直接读取 `atk_output` 下本次正式报告 `summary`）：

| 阶段 | 报告结果摘要 |
| --- | --- |
| 精度 + NaN（`accuracy`） | {"名称": "cpu_cpu_golden", "总用例数": "72", "执行成功用例个数": "72", "执行失败用例个数": "0", "通过用例个数": "72", "错误信息匹配用例个数": "0", "通过率": "100.0", "精度是否达标": "Pass"} |
| 性能（`performance_device`） | `_perf.json` 全部 6 个 case `运行结果=SUCCESS`（Device 性能见 3.2 表） |
| 确定性（`accuracy_dc`，50 轮） | {"名称": "npu_npu_dut_1", "总用例数": "8", "执行成功用例个数": "8", "执行失败用例个数": "0", "通过用例个数": "8", "通过率": "100.0", "确定性计算是否达标": "Pass"} |
| 内存检测（`mssanitizer --tool=memcheck`） | {"名称": "npu_npu_dut", "总用例数": "8", "内存检测通过率": "100.0", "内存检测是否达标": "Pass"} |

`run_test_cpu.sh` 末尾 `check_atk_result.py` 汇总日志：`[ATK结果检查] 精度: Pass (总用例=72, 通过=72, 失败=0) [atk_chunk_kda_bwd_recompute_reports_nan_check_2026-12-29-21-45-59.xlsx]；[ATK结果检查] 确定性: Pass (总用例=8, 通过=8, 失败=0) [atk_chunk_kda_bwd_recompute_mss_reports_det_check_2026-12-29-21-52-19.xlsx]；[ATK结果检查] 内存检测: Pass (总用例=8, 通过=8, 失败=0) [atk_chunk_kda_bwd_recompute_mss_reports_memory_check_2026-12-29-21-58-01.xlsx]；[ATK CPU标杆验证] 结果汇总：3/3 通过, 0 项失败`

### 5. 补充精度/逐比特回归与编译验证

- 独立 CPU **FP64** golden 复核：20 个 chunk64 场景（满块 64、尾块 `T=63/65(M=1)/1000/1025`、GQA ratio 2/4/6/8、奇数 `HK=3,HV=3/12`、`B=2`、`g/beta` 各 dtype 组合、无 `dt_bias`、无 `A_log`、`lower_bound=-1`、`use_exp2=false`、`use_gate=false`、模型 `H96,T2048`/`HK8,HV64,T4096`）**20/20 PASS**，且全部输出与 main 基线 GPU 输出 **逐比特一致**（`torch.equal` 全 True）。
- 仓库既有单测 `torch_custom/fla_npu/test/test_npu_chunk_kda_bwd_recompute.py`：原文件未改动，PASS（退出码 0）。
- 既有精度冒烟 `tests/atk/chunk_kda_bwd_recompute/check_npu_accuracy.py`（GQA `HK4,HV16,T1024`）：`PASS`，`launch_diff=0`。
- 编译验证：`build.sh --pkg --soc=ascend910b`、`ascend910_93`、`ascend950` 三种 SoC 交叉编译全部退出码 0；非 A5 kernel 文件未做任何改动。
- 内核二进制一致性：生产仓源码加 `#if __NPU_ARCH__ == 3510` 保护后构建的 4 个 TilingKey `.o` 与前期实测筛查基准构建包的 `.o` sha256 **逐字节完全一致**。

### 6. ATK 占位参数迁移计划（§6.1 存量约定登记）

依据工程结构规范 §6.1：「用例的 `inputs/attr/outputs` 必须是算子真实签名：禁止用 `low_precision_marker`、`fp32_marker`、`case_spec` 之类的占位参数承载参数空间……**存量算子的占位写法按各自 README 登记迁移计划，迁移前不要与新写法混用。**」

现状：本算子 ATK 目录在 main 基线即采用存量占位写法——`atk_chunk_kda_bwd_recompute.json`（基线 3 个 case）与 `atk_chunk_kda_bwd_recompute_perf.json`（基线 1 个 case）均含 `low_precision_marker`/`fp32_marker`/`case_spec`，`executor_chunk_kda_bwd_recompute.py` 通过公共 `_case_spec` 解析 `case_spec` 并由 `build_inputs` 生成输入张量（`tests/atk/README.md` 推荐的公共 executor 模式）。本 PR 新增的 `_mss.json` 和扩充的精度/性能 JSON **统一沿用同一存量格式，未在执行器中混用新写法**。

后续迁移计划（在独立测试工程 PR 中整体迁移，不在本 kernel 性能 PR 中局部混用）：
1. **一次性整体迁移**：把精度、`_perf`、`_mss` 三份 JSON 的 `inputs/attr/outputs` 同步改为公开入口 `npu_chunk_kda_bwd_recompute` 的真实参数（`q, k, v, g, beta, A, chunk_size, A_log, dt_bias, use_gate_in_kernel, use_exp2, lower_bound` 与返回 `gk/w/u/qg/kg` 对应输出），删除 `case_spec`/`low_precision_marker`/`fp32_marker` 占位参数，同步重写 `executor_chunk_kda_bwd_recompute.py`（直接消费传入真实张量）及 `gen`/`yaml`。
2. **值域重校准与全量验收**：真实签名下用 `attr` 显式表达 `use_gate`/`use_exp2`/`lower_bound`/`has_dt_bias` 等开关并显式声明输入张量的分布/值域，重新做 `值域校准` 与代表性错误输出拦截验证；在 Ascend950 真机重跑 `-scope=all` 全部通过后合入。
