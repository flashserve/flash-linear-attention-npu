# GDN2 测试脚本与数据目录

本任务统一在本目录保存测试资产：`scripts/` 保存可审阅脚本，`runs/` 保存输入、真实输出、
CT 报告和执行日志。`runs/` 已被仓库 `.gitignore` 忽略，不提交张量或大型运行产物；
有意义的精简证据另归档到算子 `docs/evidence/`。27 个模型场景继续以 `model_cases.json` 为准。

A5 最新代码交接、已确认接口和后续优化提示词见
[`A5_HANDOFF.md`](../../../fla/ops/ascendc/gdn2/docs/A5_HANDOFF.md) 与
[`A5_HANDOFF_PROMPT.md`](A5_HANDOFF_PROMPT.md)。

```text
chunk_gdn2_fwd/
  scripts/                         # CPU 标杆、固定 FLA、CT 比较
  runs/
    reference_<case>/
      inputs.pt                    # CPU 张量与 cu、scale、状态属性
      reference_report.json        # FLA 源码摘要、版本、编译适配、观测值
      attn_out_fla.pt
      attn_out_cpu_fp64.pt
      final_state_fla.pt
      final_state_cpu_fp64.pt
      <intermediate>_{fla,cpu_fp64}.pt
    dut_<case>/
      input_manifest.json
      attn_out_dut.pt
      final_state_dut.pt
    ct_<case>/
      dual_benchmark_report.json
      attn_out_ct_l1.json
      final_state_ct_l1.json
```

`inputs.pt` 是固定 FLA 与独立 CPU 标杆共用的同一份输入；FLA 适配器仅将门控 rank3 包成
原始 FLA 所需的 B=1 rank4 容器，不改变值或序列边界。公开 NPU DUT 读取同一文件。
FLA 参考覆盖同 head 与 activated/softplus/safe；GVA 的额外检查单独记录，不冒充同 head FLA 对照。

先 source CANN、准备独立固定版本 FLA 和它的依赖，再运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/scripts/run_fla_triton_reference.py \
  --fla-root <固定版本 FLA 源码根目录> \
  --drop-unsupported-ubuf-option --disable-unit-flag --save-intermediates \
  --dim 128 --qkv-dtype bfloat16 --heads 2 --lengths 1 64 65 \
  --state-v-first \
  --output-dir tests/atk/chunk_gdn2_fwd/runs/reference_varlen_bf16_d128
```

只传一个长度时为 dense B=1；多个长度自动构造 cu；`--packed` 可为单序列也传入 cu。
脚本没有根据观测误差调整容差，也不把 JIT 在内的耗时作为性能基线。输出目录必须为空，避免旧报告与新输入混用。
`--trace-stages` 增加逐阶段同步、编译 hook 和定时 Python 栈，用于区分长编译和设备等待；
`--disable-unit-flag` 仅用于单变量编译调度诊断，若使用会记录到参考报告，不能与原配置性能混比。

CPU 候选标杆的 CT 检查：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/scripts/run_dual_benchmark.py \
  --reference-dir tests/atk/chunk_gdn2_fwd/runs/reference_single_bf16_d64 \
  --output-dir tests/atk/chunk_gdn2_fwd/runs/ct_cpu_candidate_single_bf16_d64
```

这时 test 是 CPU chunk 候选转换到输出 dtype，gt 是 CPU 逐 token FP64，bench 是固定 FLA
真实设备输出。结果明确写 `implementation_role=cpu_candidate_only`、`ascendc_acceptance=false`。
它用于检查候选 CPU 结果相对参考的误差，不能证明 AscendC 实现已通过测试。

待 AscendC DUT 可运行时，保存真实 DUT 输出，并写入 `dut_<case>/input_manifest.json`：

```json
{"implementation_role": "ascendc_dut", "input_sha256": "同一 reference inputs.pt 文件的 SHA256"}
```

向上述双标杆命令增加 `--dut-dir tests/atk/chunk_gdn2_fwd/runs/dut_<case>`，test 才来自 DUT。
不同输入摘要、缺失 DUT 输出、CT 运行异常均不能得到 PASS。当前比较只包含 attn_out 与
final_state；保存的其它可见输出、混合容差、正式 ATK、确定性和内存检测要分别完成。

H200 性能基线必须来自实际 H200 环境。当前机器未发现 CUDA GPU；本地 Triton Ascend
执行只作为精度参考，不标成 H200 数据。用户最新确认当前先在昇腾保证精度和正确性，H200 性能基线延后。

## 2026-11-18：A3 Prepare 的 FP32 score 修订

真实 DUT 为 `dev/prepare_probe.cpp` 编译的 C++ ACLNN runner，内部 canonical BNSD、D128/BF16。
原始五例输入保存在 `runs/prepare_fp32_stage1_{identity,norm_varlen,softplus,safe,reuse}_20261118`。
`stage0.py generate` 可重建各例；配置分别为默认 S16/H2、norm+exp2/lengths 1 64 65/HV4/HK2、
norm+raw-g softplus/S65/H2、同规格 safe-gate，以及 norm+exp2/B4/S257/HV3/HK1。固定 seed=1729。
原始输入以 inputs.pt 和每个 tensor 的二进制文件双份保存，回归只复制同一输入，不重新随机生成。

编译 runner（已 source CANN）：

```bash
g++ -std=c++17 -O2 tests/atk/chunk_gdn2_fwd/dev/prepare_probe.cpp \
  -I fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api \
  -I /usr/local/Ascend/cann/include -L /usr/local/Ascend/cann/lib64 \
  -lascendcl -lnnopbase -ldl -Wl,-rpath,/usr/local/Ascend/cann/lib64 \
  -o /tmp/gdn2-prepare-probe
```

按仓库开发流程完成 build.sh --pkg、run --install 和 opapi/kernel MD5 全部 OK 后，source 当前
conda 中 vendor 的 set_env.bash，再按顺序运行以下命令；前一条失败就停止，不能跳过进入下一条：

```bash
bash tests/atk/chunk_gdn2_fwd/dev/run_prepare_stage.sh 2
bash tests/atk/chunk_gdn2_fwd/dev/run_prepare_stage.sh 3
bash tests/atk/chunk_gdn2_fwd/dev/run_prepare_stage.sh 5
bash tests/atk/chunk_gdn2_fwd/dev/run_prepare_stage.sh 6
bash tests/atk/chunk_gdn2_fwd/dev/run_prepare_stage.sh 8
```

runner 默认设备0，可通过 GDN2_DEVICE 修改；每个设备只安排一个 NPU runner。
每条命令检查当前阶段、所有前序局部输出和真实任务 trace，CT 结构化 success 参与阶段判断；
S1 的 FP32 指数操作数 CT 仅为诊断，混合容差是其开发阶段条件，公开输出仍必须单独通过固定 FLA L1。
stop=8 是带采数的完整 Prepare，stop=7 是不采数的完整 Prepare；还需要二者逐位一致性和
`check_prepare_fla.py` 的同输入三方验收，不能由上述局部通过直接推断完整前向通过。

## 完整前向的当前可复现环境与命令

此前阶段使用独立环境 `/tmp/gdn2-dev-env-20261118`。用户最新要求改用myenv；
当前A3重建与回归均在myenv，旧fla_npu及未跟踪残留已备份。
目标 SoC 为 ascend910_93。构建当前融合/三算子双路径需包含四个工程：

```bash
source /home/liufujiang/miniconda3/etc/profile.d/conda.sh
conda activate myenv
source /usr/local/Ascend/cann/set_env.sh

FLA_NPU_SOC=ascend910_93 \
FLA_NPU_OPS=chunk_gdn2_fwd,chunk_gdn2_fwd_prepare,chunk_fwd_h,chunk_kda_fwd_finalize \
python -m pip wheel --no-build-isolation --no-deps . -w dist
```

完整 wheel 安装步骤按仓库开发者指南执行。只改现有Host/kernel时，使用同样四个 `--ops` 的标准
build.sh --pkg、run --install，以及 opapi/kernel MD5检查；必须在myenv中安装当前版本，并核对opapi与目标kernel。
source当前环境 `site-packages/fla_npu/opp/vendors/fla_npu_transformer/bin/set_env.bash` 后，公开入口为：

```python
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd
result = npu_chunk_gdn2_fwd(
    q, k, v, g, b_gate, w_gate, 128**-0.5,
    layout="BSND", cu_seqlens=cu_seqlens,
    initial_state=initial_state, output_final_state=True,
    disable_recompute=True,
)
```

当前 A3 的 BF16/FP16、D64/D128、四布局及两种 raw-g 激活已有 CT L1 代表用例证据，
融合与 BF16/D128 三算子均已跑通。门无cu时BSND、有cu时TND，不能从qkv rank猜门rank。
A2/A5代码及交叉构建已补齐。A5 的 27 个指定模型 case 正确性/CT L1 复测和同形状 KDA/GDN2
性能测量于 2026-11-25 完成；正式 ATK 验收仍未完成。A3 优化分支的 27 case CT L1 双标杆正确性复测于 2026-12-03 完成，结果与逐例证据见 [A3 27 case 精度及性能路径表](A3OPT_27_CASES_PRECISION_AND_PRIOR_PERF_20261203.md)。

## 2026-11-25：A3 优化分支与 KDA 的快速性能对比

在独立工作树 `gdn2-forward-a3-opt`（HEAD `826e48f3`）的 A3/NPU 0 上运行 CANNBot
`ops/ops-profiling --quick`，配置 BF16、K=V=128、chunk_size=64、warmup=3、repeats=1。
27 个指定 case 中完成 26 个，按避免 OOM 的要求跳过 `sow_08`。已测 case 的 KDA/GDN2
几何平均加速比为 1.355×，GDN2 快 15 例、KDA 快 11 例；dense 子集几何平均 1.441×。
变长 `sow_21`–`sow_26` 均慢于 KDA，几何平均比值 0.826×；`sow_27` 的 8.101×优势
明显影响整体变长汇总。repeats=1 的 quick 数据只用于筛查，不作正式性能验收。KDA beta 与
GDN2 向量门语义不同，这组数据只比较同 shape workload 时延，也不代表精度结果。

按 host 条件推导，GDN2 融合 case 为 5/5 胜 KDA，三算子 case 为 10 胜、11 负；A3 上本轮
普通 KDA 前向全部走单 fused kernel，故不能把总加速归结为同路径内核效率。当前分支只把
GDN2 sequence-major Prepare 读路径扩展到 A3，没有调整 `work>=4096` 阈值；分路与耗时的
完整分析见性能报告。

逐例分析和限制见 [A3 优化分支性能报告](PERF_A3_OPT_VS_KDA_20261125.md)。原始 CANNBot
运行产物保存在本地忽略目录 `runs/cannbot_gdn2_kda_26of27_a3opt_device0_20261125/`；
其 `performance.json` 为计时来源。自动生成的 `perf_report.md` 把 case 总数写成 27，本文
及逐例报告按 JSON 的 `n_cases_valid=26` 更正。

## 2026-11-25：A5 指定 27 case 正确性与 KDA/GDN2 性能对比

本轮固定范围为 `model_cases.json` 中恰好 `sow_01`–`sow_27`。A5 正确性目录
`runs/model_cases_a5_boundary_fix_20261125/summary.json` 记录 27/27 case 执行成功，
`attn_out` 与 `final_state` 的 CT 0.6.1 L1 均为 PASS，输入哈希均匹配；没有把 A3 结果并入。

性能对比也完成 27/27 case pairs、54/54 个 method-runs，均成功采集并解析。设备为
Ascend950PR_9579、CANN 9.2.1，warmup=3、repeats=5。CANNBot `ops-profiling` 在该环境不可用，
本轮使用 CANN `msprof --task-time=l2 --ai-core=on` 直接采集，并保留每例原始 PROF 数据、日志和解析结果。
指标是每次 API 调用中 `AI_CORE` 与 `AIV_SQE` device-task 时长之和的 5 次中位数，首 3 次预热排除。

KDA scalar `beta` 与 GDN2 `b_gate/w_gate` 语义不同，因此这些数字只比较同形状 workload 时延，
不是数学等价的 A/B。27 例中 GDN2 device-task 时长较低的有 14 例，KDA 较低的有 13 例；
per-case KDA/GDN2 ratio 中位数为 1.010，几何均值为 0.560。不要用异构形状的单一平均时延
掩盖逐例差异。

逐例报告：[performance_report.md](runs/a5_gdn2_kda_27_perf_20261125/performance_report.md)，
机器可读数据：[performance.csv](runs/a5_gdn2_kda_27_perf_20261125/performance.csv)、
[performance_summary.json](runs/a5_gdn2_kda_27_perf_20261125/performance_summary.json)。
范围、运行状态和包/Kernel 哈希核对见同目录的 `case_map.json`、`performance_status.json`、
`performance_metadata.json`、`verification.json` 与 `build.log`。性能目录位于被 `.gitignore`
忽略的本地 `runs/` 下。

## 2026-11-19：27 个模型 case 的 GDN2/KDA 快速性能对比（原轮次作废）

**更正：**原 27 例适配器将 `g/b_gate/w_gate` 全部生成为 BF16，但 GDN2 Host 注册和 tiling 要求这三个输入为 FP32。因此 `runs/cannbot_gdn2_kda_quick_20261119/` 中 27 例及 sow_27 复测的速度数字均不作为有效 GDN2 性能证据；原始日志保留供追溯。已修正 `dev/cannbot_perf/model.py`，并对 sow_27 用 FP32 门重新测量和做同输入精度验证，详见下方更正记录。27 例完整性能对比尚待用修正后的适配器重跑。

原始记录使用 CANNBot Skills `ops/ops-profiling` 的 `msprof` quick 模式，在当前 A3 的 `myenv`、CANN 9.0.0-beta.1 和设备 6 上顺序测量，warmup=3、repeats=5，提取 `Task Duration(us)`。虽然日志显示 27/27 采集成功，但事后发现 GDN2 门控 dtype 不符合 Host 接口约束，故这些采集结果不能用于性能比较结论。

Ref 是当前仓库 `npu_chunk_kda_fwd`，Asc 是 `npu_chunk_gdn2_fwd`。这份结果只比较性能，不作输出正确性或 CT 精度结论；由于 KDA 标量 beta 与 GDN2 的 b_gate/w_gate 向量门语义不同，它反映相同模型形状下两种前向 workload 的耗时，不是数学等价输入的严格 A/B。

原汇总的 15/12 胜负数、1.084× 几何平均、0.906× 延迟和比值以及 8.16× sow_27 数值全部作废，不应引用。

### sow_27 修正 dtype 后的单例复测

将 `g/b_gate/w_gate` 改为 FP32 后，CANNBot quick（device 6，warmup=3、repeats=5）记录 KDA 36,833.24 μs、GDN2 3,892.23 μs，KDA/GDN2=9.463×。该单例结果仅是性能现象复现，不能代替完整 27 例有效对比，也不能单独解释性能原因。

对同一输入生成器和调用配置保存的 GDN2 DUT 输出通过 CT 0.6.1 L1 双标杆：`attn_out` 与独立 CPU FP64、固定 FLA 均 PASS，`final_state` 也 PASS。指标报告见 `runs/cannbot_gdn2_kda_quick_20261119_sow27_fp32_gates/sow_27_{attn_out,final_state}_ct_l1.json`。此精度检查的 `output_final_state=True` 仅为验证 final_state；性能计时调用仍为 False。固定 FLA 的 FwdH 为通过当前 UB 编译限制使用 `state_v_first=True`，最终状态转回原顺序比较，注意力输出与该存储选项无关。

性能原因目前只能给出待验证的实现侧线索：该输入是 43 条短变长序列、4096 token、83 个 chunk；KDA 默认选融合路径，因 `32 heads × 83 chunks = 2656 < 4096` 且没有开启三阶段专属开关。GDN2 同样执行单 kernel 融合路径，Prepare 内部按每任务两个 head 分组，总 Prepare work item 为 `83 × 16 = 1328`。任务粒度和各自融合内核的同步/矩阵计算实现可能造成差异，但现有 quick 结果未保留 PROF 明细，不能把这些线索写成已证实的根因；需要对同一配置保留 PROF 或做逐阶段/逐核分析。

完整逐例数据、case ID 映射、运行输入适配器及复测证据保存在被 `.gitignore` 忽略的目录：
`runs/cannbot_gdn2_kda_quick_20261119/` 和 `runs/cannbot_gdn2_kda_quick_20261119_repeat_sow27/`；分析摘要为前一目录中的 `comparison_notes.md`。这些是 quick profiling 结果，不是正式性能验收或 H200 性能基线。

已保存的全链路输入在 `runs/forward_{cpp,stable}_fixed_fla_<LAYOUT>_20261118`、
`runs/forward_stable_dense_<LAYOUT>_20261118` 和 `runs/forward_stable_noncontiguous_NTD_20261118`。
相应参考输入在 `reference_varlen_bf16_d128_unit_off` 与 `reference_dense_bf16_d128_s65_20261118`。
运行Stable并执行11输出同输入双标杆示例：

```bash
python tests/atk/chunk_gdn2_fwd/dev/run_stable_forward.py \
  tests/atk/chunk_gdn2_fwd/runs/forward_stable_fixed_fla_BSND_20261118
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/dev/check_forward_fla.py \
  tests/atk/chunk_gdn2_fwd/runs/forward_stable_fixed_fla_BSND_20261118 \
  tests/atk/chunk_gdn2_fwd/runs/reference_varlen_bf16_d128_unit_off \
  --dut-format pt
```

开发混合容差提前固定在 `dev/forward_precision.json`，FP32存储的final_state仍受上游BF16计算舍入影响；
CT按输出实际dtype和0.6.1默认L1规则执行。汇总为13例143项混合容差/固定FLA L1通过，不是正式ATK验收。
`dev/check_stable_contract.py` 的额外12组配置只记录CPU FP64混合容差和接口约定，不能算作这些配置的FLA L1。

新增定长FLA参考沿用原固定commit与相同编译适配，依赖从已留存的隔离目录
`/tmp/gdn2-fla-reference-deps-20261117` 加入PYTHONPATH；不修改固定源码，编译选项适配记录在reference_report.json。


## 2026-11-18 当前公开入口复现

精度判据按用户确认采用 CT0.6.1 L1；`forward_precision.json` 的混合容差只作诊断。
每例分别检查11项导出输出、四个 caller-provided norm 保存量和原始状态对象。
公开调用的测试参数开启保存输出以便逐项比较，运行耗时不作为性能基线。

当前基本矩阵的固定参考目录为：

| qkv dtype / D | runs/ 下参考目录 | 基本 DUT 目录前缀 |
| --- | --- | --- |
| BF16 / 128 | reference_varlen_bf16_d128_unit_off | forward_stable_matrix_bf16_d128_ |
| BF16 / 64 | reference_varlen_bf16_d64_20261118 | forward_stable_matrix_bf16_d64_ |
| FP16 / 128 | reference_varlen_fp16_d128 | forward_stable_matrix_fp16_d128_ |
| FP16 / 64 | reference_dense_fp16_d64_cached | forward_stable_matrix_fp16_d64_ |

基本 DUT 目录在前缀后追加 `<BSND|BNSD|TND|NTD>_20261118`。
非连续输入目录为 `forward_stable_noncontig_<bf16|fp16>_d<64|128>_NTD_20261118`。
CT 工具版本必须保持0.6.1；选择一个新输出目录，不能覆盖已有失败或成功数据：

```bash
GDN2_REFERENCE_CASE=tests/atk/chunk_gdn2_fwd/runs/reference_varlen_bf16_d64_20261118
GDN2_OUTPUT_CASE=tests/atk/chunk_gdn2_fwd/runs/stable_d64_ntd_new_run
python tests/atk/chunk_gdn2_fwd/dev/materialize_forward_case.py \
  "$GDN2_REFERENCE_CASE" "$GDN2_OUTPUT_CASE" --layout NTD
TORCH_DEVICE_BACKEND_AUTOLOAD=0 timeout --signal=TERM --kill-after=5s 65s \
  python tests/atk/chunk_gdn2_fwd/dev/run_stable_forward.py \
  "$GDN2_OUTPUT_CASE" --device 0 --noncontiguous
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/dev/check_forward_fla.py \
  "$GDN2_OUTPUT_CASE" "$GDN2_REFERENCE_CASE" --dut-format pt
```

materializer 只改变 qkv 的轴顺序，不改输入值；checker 独立检查原始值、激活属性、scale、
序列与状态属性的一致性，再运行独立 CPU FP64 和 CT 双标杆。关闭 norm 时 epsilon 不参与
数学，单独记录的三算子选路探针可使用不同 epsilon；不能将其解释为 norm 精度对照。

raw-g 的参考与 DUT 目录分别为：

```text
reference_raw_<softplus|safe>_<bfloat16|float16>_d<64|128>_20261118
forward_stable_raw_<softplus|safe>_<bfloat16|float16>_d<64|128>_20261118
```

参考执行器新增 `--gate-mode softplus|safe`，直接调用固定 FLA 原生激活；不对 b/w 再做 sigmoid。
`--no-initial-state` 用于初始状态缺省分支。两份额外参考目录：
`reference_model13_bfloat16_d128_20261118`、`reference_noinitial_float16_d64_20261118`。
模型13仅核对其 B=1/S=1024/H=4/D128/BF16 shape、raw safe gate 与无初始状态；正确性测试
显式打开 final_state/中间输出，不将它当作原性能配置的基线或正式模型case验收。

D64 的私有 Prepare 留存五例各 S0→S7 截止结果。`run_prepare_stage.sh` 使用固定留存输入，
不按新输出tag重新随机生成；`GDN2_PREPARE_SOURCE_PREFIX` 选择 bf16/fp16 输入前缀，
`GDN2_PREPARE_PROBE` 指向支持真实 head_dim 与 dtype 的 C++ probe。
`check_prepare_stage.py` 在同一CPU进程内运行原有检查，避免重复导入 Torch；
`check_normal_vs_trace.py` 重新执行 stop=7 并与已通过的 stop=8 十二项输出逐位比较。
私有 Stage 的 CPU FP32 bench 仅用于局部定位，完整前向的 bench 始终是固定 FLA 真实设备结果。

当前精简证据见 GDN2 docs/evidence/ 下的 `stable_matrix_20261118.json`、
`stable_raw_gate_matrix_20261118.json` 和 `ct_same_input_audit_20261118.json`。
原始数据、源码版本、输入摘要、完整 CT 指标和 NPU 日志均保留在 runs/ 对应目录。

## 2026-11-19 A3 27 个模型 case 正确性执行记录

[指定 27 例的精度与性能汇总](MODEL_CASES_27_SUMMARY.md)列出五个未完成判定的用例及各自原因。

本次使用 `model_cases.json` 中固化的 27 个用例，配置为 BF16 Q/K/V、FP32 门控、K=V=128、
C=64、BSND/TND（按 case 定义）、safe gate lower_bound=-5，并同时对照独立 CPU FP64 计算结果
和固定 FLA commit `b0de6fc886300ef99b019591cd67abca3f77527b`。CT 版本为 0.6.1，分别检查
`attn_out` 与 `final_state` 的 L1 指标。

结果为 22/27 两个输出均通过；`sow_07`、`sow_13`、`sow_19`、`sow_20` 的 DUT 与 CPU golden
均为有限值，但固定 FLA bench 的两个输出含 NaN，导致 CT 双标杆的 `inf_nan` 检查失败。这四例
目前属于标杆无效、结论未定，不能据此判为 GDN2 精度失败。`sow_08` 未产出 DUT：GDN2 请求
40.09 GiB workspace 时设备仅剩 39.08 GiB，属于执行资源失败，不是精度结果。`sow_11` 在解决
Triton grid 限制后重跑通过。此轮为 A3 开发期正确性检查，不代表 ATK 正式验收或性能达标。

逐例状态、CT 子项指标和 FLA 非有限值数量见
[`summary.json`](runs/model_cases_a3_correctness_full_20261119/summary.json)；初次中断的父进程汇总
保留为 [`summary_initial_partial.json`](runs/model_cases_a3_correctness_full_20261119/summary_initial_partial.json)，
重跑过程见 [`attempts.json`](runs/model_cases_a3_correctness_full_20261119/attempts.json)。

四个 FLA NaN case 的独立 DUT/CPU 全量误差，以及 sow_08 的 KDA/GDN2 同 shape 实际执行和
workspace 对比，见 [五例独立分析](MODEL_CASES_ANALYSIS_20261119.md)。KDA 实测可运行，
workspace 18.0974 GiB；GDN2 为 40.0913 GiB，差异定位到额外输入布局转换及未裁剪保存量，
不能单纯解释为两门数学固有开销。本轮没有修改设备实现或修复 OOM。

平台包、可转移参考数据及31例CT复测入口见[PLATFORM_TESTING.md](PLATFORM_TESTING.md)。

## 2026-12-10 扩展前向复测

在安装当前 wheel 并 source 对应 OPP 后，运行
[`check_extended_forward.py`](dev/check_extended_forward.py)，分别指定
`--group smoke`、`--group matrix`、`--group legacy`，每次提供可用的 `--device`
和独立的 `--report` 路径。三组分别覆盖 5 组边界/GVA、30 组规格和 3 组旧路径 reset。

[`extended_forward_a3_20261210`](runs/extended_forward_a3_20261210/) 保存 A3 wheel、
A2 OPP、两组固定 FLA 双标杆、逐输出诊断报告和 CANNBot 同步审查结果。其中
`check_ct_routes.py` 在仓库根目录运行，依次接收 CT 输出目录和设备编号，引用已留存的
`forward_checklist_stage02_20261209` 与 `forward_impl_a3_20261210` 标杆。
A5 的分离编译记录、对象文件和旧 Prepare 反证日志在同目录的 `a5_build`。
