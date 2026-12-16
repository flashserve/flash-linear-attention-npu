# ChunkGatedDeltaRuleBwdFinalize ATK 测试说明

## A6 性能候选验证（按 CG 选择与状态预取）

本候选取消四head配置，使用CG=1/2/3，实际UB总量188/376/372KiB，
L1为152/304/456KiB。G=2..4且Nc×HK小于可用AIC/AIV核数时，
按独立HV生产partial，经一次最终AIV-only barrier后按原BF16顺序归并。
G>4保留原FP32奇偶归并。规则且canonical的真实元数据可选择算术调度，
重排/不规则/值不可得保留通用路径。详见算子设计中的A6性能候选章节。

从仓库根执行资源与调度helper自检：

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I. \
  tests/atk/chunk_gated_delta_rule_bwd_finalize/scripts/check_arch92_resources.cpp \
  -o "$TMPDIR/finalize_arch92_resources"
"$TMPDIR/finalize_arch92_resources"
```

当前检查结果：

| 检查项 | 结果与边界 |
| --- | --- |
| CG1/2/3阶段并发UB/L1区间、state池、S4/S5别名消费前缀 | 通过 |
| 5000组规则/非规则/空序列元数据及canonical重排回退 | 通过；实际源码Host helper |
| 源码事件及partial所有权模型 | 通过；约818万次事件操作，覆盖CG1/2/3、G1..16、尾块、多wave及归并；未执行Cube/VF算术 |
| A6入口分派源码CPU模型 | 通过；Cube与设备intrinsic由模型替代，不能视为设备编译 |
| Host对象构建 | 通过 |
| A6原生编译 | 未完成；SDK缺失目标SoC平台配置，在进入设备代码编译前失败 |
| A6精度、确定性与性能 | 未执行；缺少可用A6设备及报告9条case的原始完整输入 |
| A2/A3/A5构建、设备回归及整体Example ST | 本轮未执行；相关kernel和VF保持原样 |
| 内存异常检查 | 未执行 |

A6验收必须重放原9条case的原始shape、元数据、dtype、属性和seed；
不能从摘要B/T字段推造packed长度。先精度、确定性，再用msopprof按相同
warmup=3、至少5次采样比较Task Duration中位数和离散度。
依据原case分核类别逐条要求A5/A6：未满核≥1.1、满核≥1.6，未测或不达标均不得报告达标。
Host调试行给出实际CG、split、chunkMode、tasks和blocks；
调试日志用于分派核验，正式性能采集关闭调试输出。
对规则、通用元数据和拆分归约均需确认真实命中，额外覆盖合法pair重排与空序列。
源码模型和资源自检不能替代上述设备验收。


本目录提供 `chunk_gated_delta_rule_bwd_finalize` 的 ATK 精度、性能、确定性和
内存检查资产。CPU 标杆完整实现 Stage 0--15 公式，不使用零输出或
NPU 结果作为标杆。

## CPU golden 接口

`scripts/chunk_gated_delta_rule_bwd_finalize_cpu.py` 提供完整 CPU 标杆：

```python
from scripts.chunk_gated_delta_rule_bwd_finalize_cpu import (
    chunk_gated_delta_rule_bwd_finalize_golden,
)

dq, dk, dv, dbeta, dg = chunk_gated_delta_rule_bwd_finalize_golden(
    q, k, v, v_new, do, du, g, beta, h, dh, a,
    q_rstd=q_rstd,
    k_rstd=k_rstd,
    beta_raw=beta_raw,
    cu_seqlens=cu_seqlens,
    chunk_indices=chunk_indices,
    scale=scale,
    chunk_size=64,
    use_qk_l2_norm_in_kernel=use_qk_l2_norm_in_kernel,
    use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
    use_gate_in_kernel=False,
    state_v_first=state_v_first,
    use_exp2=True,
)
```

该函数与 `fla_npu.ops.ascendc.npu_chunk_gated_delta_rule_bwd_finalize`
使用相同的参数顺序、默认值和五输出语义；作为独立 CPU 标杆，输入
tensor 必须位于 CPU。

## 支持范围

- Ascend 950，`q/k/v/v_new/do/du/h/dh/A` 为 BF16。
- `g/beta` 支持 BF16 或 FP32 且 dtype 必须相同，`beta_raw` 跟随 `beta.dtype`。
- `state_v_first=false/true` 分别验证 `h/dh` 末两维的 `[K,V]` 和 `[V,K]` 存储语义。
- `K=V=128`，`chunk_size=64`，支持定长和变长序列。
- `use_qk_l2_norm_in_kernel` 和 `use_beta_sigmoid_in_kernel` 为两个独立
  TilingKey 模板参数，默认值均为 `false`，支持 `false/true`。
- `use_gate_in_kernel` 只支持 `false`，`use_exp2` 支持 `true` 和 `false`；ATK executor
  显式传入这两个固定属性。
- `q/k` 由 ATK 生成，数据范围为 `[-0.2, 0.2]`，`v` 数据范围为
  `[-0.5, 0.5]`；`v_new/do/du/h/dh/a`
  数据范围为 `[-0.03, 0.03]`，`g/beta/beta_raw` 数据范围为
  `[-0.09, 0.09]`；CPU 节点在
  算子 ABI 边界将 ATK 升精度输入还原为实际输入 dtype，并按 NPU 各 Stage
  的 BF16 落盘和 FP32 Vector 驻留边界执行标杆。
- 输出顺序为 `dq, dk, dv, dbeta, dg`；`dbeta` 跟随 `beta.dtype`，
  `dg` 跟随 `g.dtype`。executor 会对所有输出的 shape 和 dtype 做强校验。

## 用例矩阵

| 文件 | 用例数 | 覆盖 |
|---|---:|---|
| `atk_chunk_gated_delta_rule_bwd_finalize.json` | 200 | 4 类边界 shape + 8 个模型派生 shape + 13 个泛化 shape x 8 个模板 key |
| `atk_chunk_gated_delta_rule_bwd_finalize_perf.json` | 64 | 8 个模型派生 case x 8 个模板 key |
| `atk_chunk_gated_delta_rule_bwd_finalize_mss.json` | 8 | 每个模板 key 一条尾块 GVA 用例 |

精度矩阵覆盖完整 chunk、尾 chunk、多 chunk、GVA、varlen、泛化 shape
和全部 8 个模型派生 shape。为控制 ATK CPU 标杆耗时，各派生 shape 的 `T`
约为原模型长度的四分之一；`T=64/65` 的最小完整块和尾块边界保留。

## 执行

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_gated_delta_rule_bwd_finalize -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=chunk_gated_delta_rule_bwd_finalize -npu_device_id=0 -scope=performance
bash tests/atk/run_test_cpu.sh -op=chunk_gated_delta_rule_bwd_finalize -npu_device_id=0 -scope=determinism
bash tests/atk/run_test_cpu.sh -op=chunk_gated_delta_rule_bwd_finalize -npu_device_id=0 -scope=mssanitizer
bash tests/atk/run_test_cpu.sh -op=chunk_gated_delta_rule_bwd_finalize -scope=gen_cases
```

默认不保存正常输入、输出或 CPU golden；保留 ATK 原始 Excel、日志和数值摘要。
本套泛化用例按上述分组值域生成，不得通过修改精度阈值或跳过失败用例制造通过结论。


## A2/A3 新增回归（原 A5 路径保留）

上方 200/64/8 条为原 A5 资产，ID、seed、payload 和原 CPU 标杆未改动。
原三个 JSON 保持原始文件内容；`formal_payloads` 与默认 `Generator` 只生成这些 A5 用例，
旧 `run_test_cpu.sh` 的 accuracy/MSS/DC 入口仍读取原文件，不会混入 arch22 矩阵。
新增 `executor_chunk_gated_delta_rule_bwd_finalize_arch22` 独立注册，使用真实公开输入与属性，
不新增 `case_spec` 或用来替代真实 shape 的控制字段。`cu_seqlens/chunk_indices` 是公开的
int64 列表参数，以 `non_param` JSON 列表字面量存储后解码成列表；不是随机整数张量。
ATK 在 `before_call` 过滤该通道之前，先调用 executor 的 `init_by_input_data`；此时已将
真实元数据量化/解析并缓存到 `actual/case/data`，后续调用使用该缓存，不重新读取被过滤的字段。

| 正式文件 | 用途 | 用例数与源 ID |
| --- | --- | --- |
| `atk_chunk_gated_delta_rule_bwd_finalize.json` | 原 A5 精度 | 200，ID 0–199 |
| `atk_chunk_gated_delta_rule_bwd_finalize_perf.json` | 原 A5 性能 | 64，ID 0–63 |
| `atk_chunk_gated_delta_rule_bwd_finalize_mss.json` | 原 A5 MSS/DC | 8，ID 0–7 |
| `atk_chunk_gated_delta_rule_bwd_finalize_arch22.json` | 独立 A2/A3 精度 | 68 个逻辑代表 ×3 seed = 204，源 ID 200–403 |
| `atk_chunk_gated_delta_rule_bwd_finalize_arch22_mss.json` | 独立 A2/A3 MSS/DC/keys | 32 key 代表 +8 条关键分支 =40，源 ID 8–47 |

`formal_arch22_payloads` 单独生成 204/40；生成器 CLI 默认同时更新这五个文件。
`scripts/arch22_cases.py` 只读取两个独立 arch22 文件，保留源 ID 并为 ATK 从零编号，
不会改变旧 A5 文件、默认 Generator 或旧测试入口的用例数量。

三个精度 seed 固定为 `20261030/20261031/20261032`，每个逻辑用例分别保留。
32 条普通代表覆盖 GT BF16/FP32、norm、sigmoid、exp2、owner 五个独立模板维度。
32 条边界代表保留同一 key：owner=0 覆盖 BT128/V256、varlen 和空序列；owner=1
覆盖奇数 head、31/33/1 尾块及空序列，执行 owner key 内的 fallback。
额外 4 条覆盖 BT64/V256+ratio3、BT128/V128+B2、偶数 MHA dense 尾块、合法元数据重排。
`state_v_first` 两种布局在真实 V=128/256 状态张量中覆盖，不以 K=V 掩盖转置。

### CPU 两路与输入边界

原 A5 CPU 函数和调用路径保持原样。A2/A3 的 `scripts/arch22_cpu.py` 只依赖 NumPy，
抽取已验证外部标杆的纯函数，原件 SHA256 为
`891b42da51150735eb4306ebfd6b573d8fa58f21950a8febab33a5cc1386a340`；不导入其 ATK
执行器或 fixture 脚手架。调整仅为公开 `scale` 入参、合法零长度序列和公开状态 bank
布局/重排适配；`REFERENCE_ARTIFACT_SHA256` 可追溯原件。

- `cpu_lowp`：公开输入先按真实 BF16/FP32 量化，模拟 BF16 GEMM 落盘、FP32 Vector、
  GVA 累加、BT64/128 DG2 规约、gate 尾处理和最终输出 dtype。BLAS MMA、Vector 指令
  超越函数、FTZ/NaN 尚未证明逐位等价，不能声称 bit exact。
- CPU FP64 golden：共享同一份量化输入，独立执行 FP64 数学式；不调用 lowp 函数，
  不把中间量或输出降成 BF16/FP32。精度使用既有转测 ATK 的
  `cv_fused_double_benchmark`，DUT 和 lowp 分别对同一真 FP64 记录误差，
  按原 5/1.5/1.5 双标杆比例判据判断，不隐藏 lowp 本身的误差。
- 三个角色均记录同一公开输入的 SHA，只有摘要进入回执，不保存张量。
- ATK 属性在输入边界按公开 ABI 规范成 Python 标量：scale 为 `float`、chunk_size 为
  `int`、五个开关为 `bool`。NumPy FP32 scale 精确提升后供三个角色共享，不替换成常数。
- DUT 先严格校验原生输出 dtype；lowp 的 `dq/dk/dv` 按 BF16、`dbeta/dg` 按公开 GT
  保留 BF16 或 FP32 数值。沿用既有已实测执行器的比较表示，DUT/lowp 无损转 FP32，
  golden 的计算、中间量与结果始终保持 FP64。原生 ABI 检查在表示转换之前完成。
- 仅独立 204 条 accuracy 采用 `standard.acc={"cv_fused_double_benchmark":{
  "max_re_ratio":5,"avg_re_ratio":1.5,"root_mean_squared_ratio":1.5}}`；
  来自原转测双标杆合同。它与 `mixed_tolerance_bm` 固定容差并非同一判据，
  这是新精度资产的标准修正，不把旧单标杆运行称为三角色精度通过。
- 独立 40 条 MSS/DC/keys JSON 的全部输入和原 mixed/ABI overrides 声明保持；
  不因 cv 名称触发额外 golden。对应任务的 DUT 比较表示为 FP32，DC 仍按确定性比较。
- 输出回执的 `dtype/sha256` 保留原生或 CPU 生产值；`comparison_dtype/comparison_sha256`
  单列实际交给 ATK 的 FP32 或 FP64 表示。BF16 原生 SHA 仅用独立 FP32 临时副本计算。

新增矩阵保留原 q/k `[-0.2,0.2]`、v `[-0.5,0.5]`、gradient/state/A
`[-0.03,0.03]`、g/beta/beta_raw `[-0.09,0.09]`，未收窄范围或提高阈值。
q/k rstd 为新增真实可选输入，范围 `[0.8,1.2]`。A 和 g 使用 ATK 实际生成值，
没有复制外部标杆的三角逆矩阵或累计 g 构造器。随机 g 可能非单调，而源码精度链的
`exp(min(delta,0))` 与独立 FP64 数学式 `exp(delta)` 在这种输入上可能有差异；
此矩阵用于暴露该公共输入合同边界，不能预先声明全部通过，也不能改 FP64 截断来通过。
真实 GDN 累计 g 校准可另作标明的附加实验，不能替换这套随机范围矩阵。

本地 `scripts/check_cpu_reference.py` 检查 68 个代表的输出 shape/有限值、独立 FP64 dtype、
零梯度、合法空序列、状态 bank 与 pair 同步重排以及 BF16 RNE tie；它不代表 NPU 精度通过。

### TilingKey 映射与实际选择

预期 key 来自当前 arch22 模板字段和 Host owner 位：
`10 | (gKey << 8) | (norm << 16) | (sigmoid << 17) | (exp2 << 18) | (owner << 19)`，
其中 gKey 为 10(BF16)/30(FP32)。owner 仅在 K128/BT64/V128/HK==HV 时置位；
owner=1 不代表每个运行时块都使用 fast owner。

下表 ID 是正式源 JSON ID；运行入口筛选后从 0 编号，并把源 ID 保存于 `selection.json`。
A2 与 A3 使用相同源逻辑矩阵，必须分别取得设备实际证据；任何一端的静态预期或实测不能代替另一端。

| 预期 key | GT | norm/sigmoid/exp2 | 精度普通 ID | 精度边界 ID | MSS ID | A2/A3 实际选择 |
| ---: | --- | --- | --- | --- | ---: | --- |
| 2570 | bf16 | 0/0/0 | 200–202 | 296–298 | 8 | A2 已实测匹配，A3 待验证 |
| 264714 | bf16 | 0/0/1 | 203–205 | 299–301 | 9 | A2 已实测匹配，A3 待验证 |
| 133642 | bf16 | 0/1/0 | 206–208 | 302–304 | 10 | A2 已实测匹配，A3 待验证 |
| 395786 | bf16 | 0/1/1 | 209–211 | 305–307 | 11 | A2 已实测匹配，A3 待验证 |
| 68106 | bf16 | 1/0/0 | 212–214 | 308–310 | 12 | A2 已实测匹配，A3 待验证 |
| 330250 | bf16 | 1/0/1 | 215–217 | 311–313 | 13 | A2 已实测匹配，A3 待验证 |
| 199178 | bf16 | 1/1/0 | 218–220 | 314–316 | 14 | A2 已实测匹配，A3 待验证 |
| 461322 | bf16 | 1/1/1 | 221–223 | 317–319 | 15 | A2 已实测匹配，A3 待验证 |
| 7690 | fp32 | 0/0/0 | 224–226 | 320–322 | 16 | A2 已实测匹配，A3 待验证 |
| 269834 | fp32 | 0/0/1 | 227–229 | 323–325 | 17 | A2 已实测匹配，A3 待验证 |
| 138762 | fp32 | 0/1/0 | 230–232 | 326–328 | 18 | A2 已实测匹配，A3 待验证 |
| 400906 | fp32 | 0/1/1 | 233–235 | 329–331 | 19 | A2 已实测匹配，A3 待验证 |
| 73226 | fp32 | 1/0/0 | 236–238 | 332–334 | 20 | A2 已实测匹配，A3 待验证 |
| 335370 | fp32 | 1/0/1 | 239–241 | 335–337 | 21 | A2 已实测匹配，A3 待验证 |
| 204298 | fp32 | 1/1/0 | 242–244 | 338–340 | 22 | A2 已实测匹配，A3 待验证 |
| 466442 | fp32 | 1/1/1 | 245–247 | 341–343 | 23 | A2 已实测匹配，A3 待验证 |
| 526858 | bf16 | 0/0/0 | 248–250 | 344–346 | 24 | A2 已实测匹配，A3 待验证 |
| 789002 | bf16 | 0/0/1 | 251–253 | 347–349 | 25 | A2 已实测匹配，A3 待验证 |
| 657930 | bf16 | 0/1/0 | 254–256 | 350–352 | 26 | A2 已实测匹配，A3 待验证 |
| 920074 | bf16 | 0/1/1 | 257–259 | 353–355 | 27 | A2 已实测匹配，A3 待验证 |
| 592394 | bf16 | 1/0/0 | 260–262 | 356–358 | 28 | A2 已实测匹配，A3 待验证 |
| 854538 | bf16 | 1/0/1 | 263–265 | 359–361 | 29 | A2 已实测匹配，A3 待验证 |
| 723466 | bf16 | 1/1/0 | 266–268 | 362–364 | 30 | A2 已实测匹配，A3 待验证 |
| 985610 | bf16 | 1/1/1 | 269–271 | 365–367 | 31 | A2 已实测匹配，A3 待验证 |
| 531978 | fp32 | 0/0/0 | 272–274 | 368–370 | 32 | A2 已实测匹配，A3 待验证 |
| 794122 | fp32 | 0/0/1 | 275–277 | 371–373 | 33 | A2 已实测匹配，A3 待验证 |
| 663050 | fp32 | 0/1/0 | 278–280 | 374–376 | 34 | A2 已实测匹配，A3 待验证 |
| 925194 | fp32 | 0/1/1 | 281–283 | 377–379 | 35 | A2 已实测匹配，A3 待验证 |
| 597514 | fp32 | 1/0/0 | 284–286 | 380–382 | 36 | A2 已实测匹配，A3 待验证 |
| 859658 | fp32 | 1/0/1 | 287–289 | 383–385 | 37 | A2 已实测匹配，A3 待验证 |
| 728586 | fp32 | 1/1/0 | 290–292 | 386–388 | 38 | A2 已实测匹配，A3 待验证 |
| 990730 | fp32 | 1/1/1 | 293–295 | 389–391 | 39 | A2 已实测匹配，A3 待验证 |

MSS ID 40–47 依次选择逻辑代表 32、39、48、63、64、65、66、67，覆盖 BT128/V256
varlen/空序列、奇数 MHA 尾块 fallback、两种混合 BT/V、B2、ratio3、偶数 MHA 尾块和重排。

`keys` 专项只开启现有 SDK debug/stdout，不增加 kernel/Host 功能开关，不作性能结论。
worker 每次真实 ACLNN 调用前后打印 case 边界，Host `SetTilingKey` 后输出
`GDN_FINALIZE_ARCH22_TILING actualKey=... owner=... gKey=... norm=... sigmoid=... exp2=...`。
`scripts/capture_key_evidence.py` 仅提取调用边界内的实际 Host 行，
`scripts/check_key_evidence.py` 对照全部 case，保留原日志路径、行号和 SHA。
没有 Host 行、关联不全、key 不一致或证据文件缺失均不能通过；输入参数推导只写入 expected_key。

### 运行入口、身份与 no-save

准备含真实 `cv_fused_double_benchmark` 注册器的既有 ATK >=26.7.8、CANN/OPP、当前构建和冻结 binding。
仅版本号不够；须绑定实际比较器实现及安装树 SHA。当前 26.9.8 Python wheel 不含此注册器，
不能靠添加别名或改标准名称冒充双标杆支持。确定性任务沿用含 `mixed_tolerance_bm`
的 ATK（如 26.9.8）；可通过 `ATK_BIN` 显式选择对应安装，入口按实际模块加载流程
检查比较器注册，不添加别名。
入口不设置 PYTHONPATH、不安装依赖、不构建、不替换设备环境。

```bash
export ATK_PYTHON=<python>
export ATK_BIN=<ATK bin/atk>
export FINALIZE_SOURCE_COMMIT=<当前源码提交>
export FINALIZE_BINDING_PATH=<runtime-binding.json绝对路径>
export FINALIZE_BINDING_SHA256=<binding原始文件字节SHA256>
export REVIEWFIX_RESULT_DIR=<全新的阶段结果目录>
export FINALIZE_CPU_EVIDENCE="$REVIEWFIX_RESULT_DIR/role-evidence"
bash tests/atk/chunk_gated_delta_rule_bwd_finalize/scripts/run_arch22.sh accuracy 0 A2
# A3 使用独立输出目录并把末参数改为 A3。
# 每个动作使用自己的全新 REVIEWFIX_RESULT_DIR：
bash tests/atk/chunk_gated_delta_rule_bwd_finalize/scripts/run_arch22.sh mssanitizer 0 A2
bash tests/atk/chunk_gated_delta_rule_bwd_finalize/scripts/run_arch22.sh determinism 0 A2
bash tests/atk/chunk_gated_delta_rule_bwd_finalize/scripts/run_arch22.sh keys 0 A2
```

可选小批量使用 `ARCH22_SOURCE_CASE_IDS=<逗号分隔源ID>`，入口传给选择器的
`--source-case-ids`。省略时仍运行该 scope 的全部 204/40 条；筛选只匹配源 ID，
保留原输入、seed 与源 ID，运行 ID 重新从零编号。空值、重复或不存在的 ID 会报错。

worker 首次调用核 binding 原始 SHA、frozen、源码 HEAD/clean、完整 installed_files 成员/字节/SHA，
并核实际 `fla_npu.__file__`、目标双符号解析到的 cust_opapi 及该安装树内库的实测 SHA；
允许的 CANN 默认 registry/proto 库按精确路径单列 `external_dependencies`。
DUT 成功调用后刷新身份，要求新包 tiling 库已映射且 SHA 匹配，独立保存新的 maps 快照；
库映射不能证明回调被选中，还须与该 case 的真实 `actualKey` Host 标记联合核验。
每个 DUT 回执记录实测身份、库 SHA 与 `/proc/self/maps` 原件；CPU 角色不加载 NPU 库。
仅请求中的 `SOURCE_COMMIT/BINDING_SHA` 环境值不能充当实测证据。

所有动作均不传 `--save_data` 或 `--print_data`。结果目录保留原始 Excel、日志、
`selection.json`、`role-evidence/`、`summary.json`，keys 另有 `actual-keys.json/key-evidence.json`。
默认后验盘点拒绝 tensor 归档和符号链接；不通过删除数据后改判 no-save。
`summary.json` 只有原生结果、角色完整性、实测身份、同输入 SHA 与 no-save 均满足时才写 pass。
204 个新精度 case 是 68 种小 shape ×3 seed；MSS 仅 40 条，不扩展成全形状开关笛卡尔积。
MSS 外层 `--log-file` 与 ATK 的 `-msl` 使用同一个新日志文件，保留 info 级工具记录；
不得通过创建空日志或只检查 ATK 退出码代替实际 sanitizer 覆盖和错误检查。
MSS 运行时间尚未实测；建议预留 10–20 分钟，实际总时长按原日志统计，不能把估计当验收耗时。

### 真实 Host 负向

```bash
# 使用上面的冻结身份环境；只申请 workspace，不调用 launch。
python -B tests/atk/chunk_gated_delta_rule_bwd_finalize/scripts/check_host_contract.py \
  --device 0 --output "$REVIEWFIX_RESULT_DIR/host-contract.json"
```

固定 18 条：9 条非法元数据（首非0、尾非T、下降、seq越界、localChunk越界、缺漏、重复、
空序列误配、奇数 pair 数）断言真实 `ACLNN_ERR_PARAM_INVALID=161002`、参数路径、
actual 数字与 expected 关键词，且拒绝返回 executor；另 3 条合法空序列、合法 pair 重排、dense
断言 SUCCESS。真实消息来自 `aclGetRecentErrMsg`，兼容 EZ0002 模板的 incorrect value/should be，
不硬编码日志前缀为 actual/expected。不会调用 NPU DUT，也不会拿旧版危险 kernel 试跑非法输入。
另 6 条代表验证 K/V、HV%HK、state NT、启用的 q_rstd/beta_raw shape 前置校验，
同样断言 161002 和真实参数级消息。地址乘积/workspace 溢出仍可能在 tiling 层发现并映射到其他返回码，
不把未覆盖的超大描述符场景伪装为已测试。

## 本次验证状态

最新 A2 实测绑定自检整改源码 `a458ab293a3458cf08510a7208ce5154919e4e7f`，各项结果按下表的 scope 读取。
此前 ACLNN 调整的 `46a46ea2` 结果保留为独立历史记录。

| 平台与环境 | 源码与 scope | 已有结果或待验项目 |
| --- | --- | --- |
| A2 910B3 / CANN 9.1.0.beta1 | `46a46ea2` 独立 Finalize | SDK/wheel、accuracy 204/204、keys 40/40（32 实际 key）、Host 返回码/消息 18/18、alias 240 次（208 次重叠）通过 |
| CPU / Host | `46a46ea2` 对应源码与回执 | alias helper 251 组、ABI 10 通过/2 声明跳过、完整 Bwd Host 对象编译通过，3112 组布局结果沿用已有回执 |
| A3 / A5 | 对应设备版本待绑定 | 独立 Finalize 设备回归待验证 |
| A2 / A3 / A5 | 对应设备版本待绑定 | 完整 Bwd 设备链路、Example ST、全量 MSS52 与完整确定性回归待验证 |
| A2 910B3 / CANN 9.1.0.beta1 | `a458ab29` 自检整改，工具 `0c1972e6` | SDK/wheel、accuracy 204/204、keys 40/40、Host 18/18、alias 240 次、新 Bwd 负向 11/11 通过，两份设备 kernel 的整文件 SHA256 与原版相同 |

A2 的安装身份和 scope 细节见[ACLNN 职责调整回归](#2026-11-16-aclnn-职责调整回归)。
三核心性能使用[保留版本的测量结果](#保留版本的三核心性能与-workspace)，绑定候选
`817eed14cf76d4dd86e70b682066c511b7c17df6` 与基线 `64a695c8d6c904cbcc179d78f177af143ac2e05e`。
当前 head 的正式 NPU CI 与 Code Owner 门禁继续按仓库实际记录执行。

### 资产首次交付时的 CPU 自检

首次交付阶段已完成本地 CPU 自检，三份 JSON 和 Python/YAML 的静态检查见该阶段回执。
当时 A2/A3 原生 ATK、32 key 实际选择、真实 Host 返回码/消息和 MSS/确定性尚待固定构建运行。
该阶段的证据覆盖可执行资产与预期映射，后续设备结果按以下日期和源码分别记录。

### 2026-11-14 workspace 优化提交前 A2 回归

本轮执行源码为 `1d36c41008d0f69bc5e3e7aff56061522a1a96a6`，基于 main `7786e83c2189d084e930d9f52fdf56fe7e0031f2`。
设备为 Ascend 910B3，CANN 为 9.1.0.beta1，Python 环境为 `chw-py11`。
构建使用源码固定的 opbase `c8cfc45e350d4e07cd8cab8448d3b40f9727ea4c`，
其公共头在本次执行副本映射到 `pkg_inc/op_common`，Host opapi 编译预加载该 pin 的
`log/log.h`。该配置解决 beta SDK 旧 DFX 宏与运行时错误码定义的差异，构建 profile
和原始编译参数随回执保存。

| 检查 | 实际结果 |
| --- | --- |
| A2 Finalize SDK 编译、wheel 安装及 metadata | 通过 |
| 正式双标杆 accuracy | 204/204，源 ID 200–403，三个固定 seed |
| 正式 keys | 40/40，32 种实际 TilingKey 全部匹配 |
| Host 参数返回码及错误文本 | 18/18 |
| 输入输出重叠与同进程连续调用 | 16 组 shape/dtype，240 次调用通过，含 208 次重叠调用 |
| 重叠输出数值 | 五个输出逐字节匹配同一安装的独立输出，非重叠输入及 backing 哨兵检查通过 |
| executor cache 配置 | `ACLNN_CACHE_LIMIT=1024`，独立输出 → 逆序重叠场景 → 独立输出复查 |
| CPU workspace 布局 | 3112 组通过，旧单槽布局作为预期失败对照 |
| CPU 源码 Host alias helper | 251 组通过 |
| 当前 ABI 单测 | 12 项，10 项通过，2 项按测试声明跳过 |
| 完整 Bwd Host TU | 使用本次实际 CMake 参数编译对象通过 |

204 条精度继续采用 `cv_fused_double_benchmark` 的 5/1.5/1.5 判据。
40 条 keys 使用原 JSON 的比较规则。所有公开输入、seed、dtype、元数据及三角色输入摘要均已核对，
原始 Excel、日志、角色记录和实际加载库身份在远端复核，正常张量文件保存数为 0。
重叠回归包含 BF16/FP32 gate、BT64/128、V128/256、dense/packed、GVA、norm、
两种状态布局以及 ±7 元素偏移。逐字节比较针对同一二进制的两种输出存储关系。

冻结 binding SHA256 为 `5315178deba60f96e497a310a8f1d075f669072e9008de62f64e42ed9ef6857d`，wheel SHA256 为 `8a4c3975eee918a644f211e79bb19bbd0ef7c88ef08e90ba6f5d4e529479ef6d`。
本轮完整审核回执 SHA256 为 `98c6e62f971e67a490aa016849919e0ae94f90d53a580d34acf33eee6f694f00`。
构建和验收工具版本为 `7ec17e6aca3933b3a73cc3e694f2fafd6ed134e5`，原始失败及重跑使用独立目录保存。

### 2026-11-16 ACLNN 职责调整回归

实际测试源码为 `46a46ea2e91d13317159bed2c4f4c3968bcd8ef0`。输出别名判断、临时输出分配和显式回写共用 arch22 私有 ACLNN
辅助函数。公开 Finalize 与完整 Bwd 的 DAV_2201 分支将同一 mask 纳入缓存身份并完成构图，
DFX guard 在构图返回后析构。L0 的头文件与实现均恢复为 main `7786e83c2189d084e930d9f52fdf56fe7e0031f2` 的原始字节。

A5 的公共 Host 包含平台分流和完整 Bwd 共享构图函数封装。两个入口沿用原
DFX/cache 参数及计算流程。源码审查对照基线核实
Finalize 的 A5 投影和完整 Bwd 的计算体，全部 18 个 kernel 文件与本轮调整前一致。
当前 A5 SSH 连接未成功建立，A5 设备回归继续待验证。

本轮 A2 910B3/CANN 9.1.0.beta1 重新构建并安装后，accuracy 204/204、keys 40/40
（32 实际 key）、Host 返回码与错误文本 18/18、同进程输出重叠 240 次均通过，
其中 208 次重叠调用的五输出与同二进制独立输出逐字节匹配。非重叠输入与 backing
哨兵检查通过。当前 ACLNN 源码提取的 Host alias helper 251 组和完整 Bwd Host
对象编译通过。ABI 12 项为 10 通过、2 项按测试声明跳过。3112 组已有布局结果
沿用原始回执，其相关 kernel 源码在本轮保持同一 Git blob。

构建工具为 `08e7b270337137a1c4c71de22c4d658802dcbb71`。固定 opbase 日志头仅对 Finalize ACLNN 编译单元预加载，
L0 使用基线日志头。完整 Bwd Host 对象使用相同实际 CMake 参数并显式预加载该固定头。
首轮 wheel ABI 扫描误识别私有函数名的失败现场已保留，私有函数改回普通名称后重建完成。
原始数据与逐件 SHA 清单保留远端，本地收回结果回执。

binding SHA256 为 `ae12a615e1d3179213850917b98918a21318103709859dd80f995bdf3b2201d5`，wheel SHA256 为 `e592a33613b1fc751473777297f0a6c4c10171d865f60497845a4b56dc7360fd`，
本轮完整审核回执 SHA256 为 `e894d04e0478719eb0527f7a8d00cf5cdb732d4fe754704ad33156ab034dcddf`。

### 2026-11-16 operator-review 自检整改回归

实际测试源码为 `a458ab293a3458cf08510a7208ce5154919e4e7f`，工具为
`0c1972e63fa799189d50e1c874ebda9c716ded42`。本次将 QK 批尾借用的 UB 布局集中到
具名常量，并增加容量、组成关系和 32B 对齐静态断言。完整 Bwd 的单边 rstd 诊断在读取
shape 前处理空指针，截短 `chunk_indices` 在读取 pair 和生成报文前校验长度。

A2 910B3/CANN 9.1.0.beta1 实际重新构建、安装并通过 accuracy 204/204、keys 40/40
（32 实际 key）、Finalize Host 返回码与完整消息 18/18、alias 240 次（208 次重叠）。
源码 Host alias helper 251 组和完整 Bwd Host 对象编译通过，ABI 为 10 通过、2 声明跳过。
两份设备 kernel 对象与 `46a46ea2` 安装件逐文件 SHA256 相同。

新增完整 Bwd 回归脚本 `../chunk_gated_delta_rule_bwd/scripts/check_host_contract.py`
通过公开 GetWorkspaceSize 入口检查参数错误。实际执行 `--negative-only` 的 11 个用例，
覆盖单边 rstd、optional 开关组合、空或截短 pair 及非规范 pair，全部匹配返回码、完整
消息片段和空 executor。所用共享库由当前 Bwd Host TU 及本轮实际 CMake 参数编译、链接。
这组测试在参数检查早退，完整 Bwd 合法构图模式的 5 个用例及设备链路待完整依赖环境验证。

A5 的完整 Bwd 共享 Host 同样包含上述两条异常诊断修订，其设备回归待验。A3/A5、
完整 Bwd 设备链路/Example ST、全量 MSS52、完整确定性及当前 head 正式 NPU CI/Owner
门禁继续按各自回执记录。三核心性能仍读取下节保留版本的测量结果。

binding SHA256 为 `382dd152992d503d2f4c581c9fbe1326f64f8391a5a7e046c03b9a0a959ac710`，
wheel SHA256 为 `54a0bcb93260558003cf535a38f2d996616879c471be2ffd944ae5661965c63c`，
本轮收审回执 SHA256 为 `162f14c236f5274c86d2efcf06c8c2ca45aaff52665bab11c577a9f6c6f641f5`。
17 份必要结果回收到本地，原始日志与张量保存在远端。

### 2026-11-17 原生 SDK 编译修复

正式 NPU CI 运行 `43995288776` 在 CANN 9.2.1 下编译失败。Finalize 的共享输出辅助头
先加载结构化日志宏，随后未使用的 `aclnn_kernels/common/op_error_check.h` 将整数错误码
传给同名日志宏，触发 `GetOpInfo<int>` 的 context 指针错误。A2 与 A5 日志均命中此问题。
已从 Finalize arch22 头与完整 Bwd Host 中删除该未使用的 SDK 头引用。

修复源码为 `1ffb924beb95275487de46a250b3ed5658894c5f`，回归工具为
`af3e79e01215169cfa3351b4faa58801fbd702b5`。在 A2 主机的原生 CANN 9.3.0/aarch64
SDK 下，用真实 CMake 通用参数和系统 g++ 编译两个完整 Host TU，修复前 Finalize
复现相同错误，完整 Bwd 成功作为控制；修复后两者均生成对象文件。依赖文件核实使用
SDK 自带日志头，且未包含上述 SDK 校验头。构建参数采用普通头文件搜索，NPU kernel 调用为 0。

该回归验证 Host 编译修复。最新提交的 CANN 9.2.1 正式 A2+A5 全量 CI、安装和精度结果
继续按对应 Actions 回执确认。前节 204/204 等设备结果归属其列明的源码与安装版本。

### 保留版本的三核心性能与 workspace

下表来自保留版本 `817eed14cf76d4dd86e70b682066c511b7c17df6` 对
基线 `64a695c8d6c904cbcc179d78f177af143ac2e05e` 的正式 ABBA 测量。
36 个应用、120 份 Task CSV、1200 个 Event 样本和三组 workspace 矩阵已完整复核，
测量设备为同一张 A2 910B3 物理卡 2，测量期间均未观察到共享。

| 用例 | workspace MiB 基线 → 候选 | 节省 | Task 延迟变化 | Event 延迟变化 |
| --- | --- | --- | --- | --- |
| C01 | 107.0103 → 67.5103 | 36.91% | -0.4476% | +0.8690% |
| C02 | 137.0103 → 75.0103 | 45.25% | -0.0488% | +0.4832% |
| C20 | 317.1255 → 63.1255 | 80.09% | -2.7065% | -2.6288% |

三例均为 B1、K/V128、BT64、norm 开启。C01 为 T11264/HK16/HV128 dense，
C02 为 T16384/HK16/HV128 且 16 段各 1024 token，C20 为 T65536/HK16/HV32，
序列长度为 `[257,511,769,1023,1025,1279,1537,1791]` 重复 8 次。
GWS 数值表示算子 workspace 申请量。C01 Event 回退 0.8690%，三例逐项满足 1% 上限。
冻结的历史 H20 kernel 时间除以候选 A2 Task P50，三例分别为 0.5404、0.5560、0.5589。

本次 PR 的 18 个 kernel 文件经架构宏映射后与保留版本逐字对应，最新日志修订的
18 个 kernel 文件与本轮最初集成代码原字节一致。表中时延归属于上述原始测量版本。
本轮集成代码另取得上节列出的精度与功能结果。

A3/A5 设备回归、完整 Bwd 设备链路和全量 MSS52 继续等待相应实际验证。
保留版本的四例相关 racecheck 结果按该原版本单独记录。
