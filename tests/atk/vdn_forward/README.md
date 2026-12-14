# VDN 前向测试

DUT 调用公开入口 `fla_npu.ops.vdn.vdn_forward`。输入格式、预处理开关和原生子算子接口见[接口文档](../../../fla/ops/ascendc/vdn/vdn_forward/docs/api.md)。CPU FP32 标杆独立计算加权 Gram，对每帧每头直接解线性系统，两端按帧推进并分别计算窗口衰减乘积。BF16 标杆保留加权 V、value Gram、状态读出与输出的模型舍入点。

## 精度与逻辑分支

固定精度集包含 24 个 case，每行配置各运行两个求解器，每个求解器用种子 431、433、439。ATK 对 CPU 与 NPU 使用同一输入和仓库的 `mixed_tolerance_bm`。HF32 关闭，NPU 正向完成后比较完整输出。测试矩阵的生成、合法值域和独立回归见[用例设计](test_case_design_report.md)。

| 精度 case id | F × H × S | dtype | 文本初态 | SiLU / QK L2 | frame_tile / pad_tail / value_first |
| --- | --- | --- | --- | --- | --- |
| 0–5 | 1 × 1 × 1 | FP32 | 有 | 关 / 关 | 1 / 开 / 关 |
| 6–11 | 7 × 2 × 13 | FP32 | 无 | 开 / 关 | 4 / 关 / 开 |
| 12–17 | 8 × 2 × 13 | BF16 | 有 | 关 / 开 | 4 / 开 / 关 |
| 18–23 | 11 × 3 × 33 | BF16 | 无 | 开 / 开 | 8 / 开 / 开 |

每组前 3 个 id 用 Cholesky，后 3 个用 Newton–Schulz。辅助回归覆盖空间与时间短卷积跨越帧块边界、转置视图、非法窗口/求解器/分块、原生子算子的写回，以及 FP32 求逆残差。独立端到端测试要求相对 L2 误差 < 2e-4（FP32）或 < 0.007（BF16），相对参考输出峰值的最大绝对误差 < 4e-4 或 < 0.04。对单位阵、最大特征值 405 的秩一 Gram 与稠密旋转谱，要求 `||MX−I||F / ||I||F < 2e-5`。

## 性能与模板覆盖

| 性能 case id | F × H × S × D | 路径 |
| --- | --- | --- |
| 0、1 | 85 × 7 × 405 × 128 | Cholesky、Newton–Schulz |
| 2、3 | 87 × 7 × 405 × 128 | Cholesky、Newton–Schulz |

模型用例为 BF16、TP8 后每卡 7 头、带文本状态、SiLU 与 QK L2 开启、帧块 64、尾块补齐、value Gram 优先。独立基准在计时前将输出与 CPU FP32 标杆逐元素比较，8 次预热后测量 31 次同步前向。报告 P10、P50、P90、峰值 allocated、增量 allocated 以及 reserved，输入准备和 CPU 比对位于计时区间外。

| 原生子算子模板 | MSS / 确定性 case id | 选择条件 |
| --- | --- | --- |
| VdnScan，D=128 | 0、1、2 | FP32 transition 与前后状态 |
| VdnBridge，OUT_BF16=0 | 0 | CPU 窗口边界，FP32 输出 |
| VdnBridge，OUT_BF16=1 | 1、2 | CPU 窗口边界，BF16 输出 |
| VdnAddDiagonal，64 列分块 | 2 | 32 帧 × 7 头 = 224 个矩阵，超过原生 Newton 对角校正阈值 |

## 运行

在已安装 A2 wheel/OPP 并初始化 CANN 的环境中，从仓库根目录执行。ATK 环境配置见[公共说明](../README.md)。

```bash
bash tests/atk/run_test_cpu.sh -op=vdn_forward -scope=gen_cases -soc=ascend910b
bash tests/atk/run_test_cpu.sh -op=vdn_forward -scope=accuracy -soc=ascend910b -npu_device_id=0
bash tests/atk/run_test_cpu.sh -op=vdn_forward -scope=determinism -soc=ascend910b -npu_device_id=0
bash tests/atk/run_test_cpu.sh -op=vdn_forward -scope=performance -soc=ascend910b -npu_device_id=0
VDN_TEST_DEVICE=0 python -m unittest discover -s tests/atk/vdn_forward -v
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 87 --rule vdn_solve
```

CPU 标杆自检可独立运行 `python -m unittest discover -s tests/atk/vdn_forward -p test_reference.py -v`。

内存检查需同时读取 ATK 的用例报告和 mssanitizer 原始输出。部分 ATK/CANN 组合将设备访存诊断写到 stdout，而 `-msl` 指向的文件可能为空。以下 Bash 命令保留完整日志，并在工具命令失败或检测到原始错误时返回非零值。

```bash
set -o pipefail
failed=0
log=vdn_memcheck.log
bash tests/atk/run_test_cpu.sh -op=vdn_forward -scope=mssanitizer -soc=ascend910b -npu_device_id=0 \
    2>&1 | tee "$log" || failed=1
if grep -aF '====== ERROR:' "$log"; then failed=1; fi
test "$failed" -eq 0
```

## A2 验证记录

Ascend 910B2C、CANN 8.5.0、PyTorch/torch_npu 2.9.0。标准 A2 OPP 随 wheel 安装，NPU 子算子经 Stable ABI 调用。CPU 标杆自检 3/3 通过；完整单测 13/13 通过，覆盖正反向扫描、FP32/BF16 窗口合并、对角更新和共享存储的合法/非法区间。ATK 26.9.8 的 GM 初始化精度套在最终 wheel 上 24/24 通过。确定性套在同一内核实现上 3/3 通过，每例 50 次。设备的原始内存检查日志实际记录了 VdnScan、VdnBridge 两种输出模板和 VdnAddDiagonal 四个二进制入口。

下表为同一张 910B2C 上的端到端同步前向。两个帧数共用同一 87 帧输入前缀，先验全输出，然后交错帧数采样 3 轮，每配置各 96 次。两版都使用 H=7、S=405、D=128、BF16、显式 frame_tile=64。旧版与当前版的中位数可直接比较；Cholesky 旧版的 P90 曾超过 40 ms，尾部波动较大。

| 求解器 | 帧数 | 相对 L2 | 峰值归一化误差 | 旧版 P50 ms | 当前 P10 / P50 / P90 ms | 增量峰值 MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Newton–Schulz | 85 | 2.524e−4 | 4.566e−3 | 4.2130 | 4.1199 / 4.2101 / 4.4163 | 382.22 |
| Newton–Schulz | 87 | 2.514e−4 | 4.566e−3 | 4.2402 | 4.1649 / 4.2388 / 4.3744 | 383.97 |
| Cholesky | 85 | 2.512e−4 | 4.566e−3 | 8.3317 | 8.0956 / 8.1872 / 9.5923 | 382.22 |
| Cholesky | 87 | 2.499e−4 | 4.566e−3 | 8.3394 | 8.1369 / 8.2142 / 9.7381 | 383.97 |

## 包含 K/V 特征卷积的前向

```bash
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 87 --heads 7 --short-conv 27 15 --rule newton_schulz
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 87 --heads 7 --short-conv 27 15 --rule vdn_solve
```

以上命令在同一次公开前向调用内完成 K/V 空间卷积、时间卷积、特征处理和注意力读出。Q 只做特征处理。使用独立固定种子的 K/V 卷积权重、BF16 输入和预计算文本状态。示例按原生 `(高, 宽) = (27, 15)` 运行。下述历史数据使用 `(15, 27)`，复现时请传 `--short-conv 15 27`。省略 `--short-conv` 可复现前面按已完成卷积输入测量的路径。

在 910B2C 上先用独立 CPU PyTorch 标杆检查整个 clip 的 K、V 特征与两个求解器的输出，再预热 3 次并采集 15 次同步前向。下表为优化前后的端到端 P50，时间包含权重布局转换；增量峰值为相对调用前存活张量的 NPU allocated 峰值，包含返回值。

| F / H | 帧块上限 | Newton 旧 → 新 (ms) | vdn_solve 旧 → 新 (ms) | 新增量峰值 (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 85 / 7 | 64 | 9.315 → 8.397 | 13.243 → 12.271 | 382.24 |
| 87 / 7 | 64 | 9.506 → 8.575 | 13.422 → 12.472 | 383.99 |
| 87 / 14 | 32 | 18.707 → 17.143 | 25.891 → 24.420 | 488.48 |

87 帧、7 头用例的 Newton P10/P50/P90 为 8.557/8.575/8.599 ms，直接求解为 12.436/12.472/12.526 ms。相对 CPU 标杆的端到端相对 L2 误差分别为 3.86e−4、3.84e−4，峰值归一化误差均为 5.21e−3。空间恒等核的独立单测逐元素核对 BF16 时间卷积的舍入和跨帧块取值。

在 87 帧 7 头的 Newton 路径上，用同一 NPU stream 的事件对实际调用分段计时。每次先将所有帧块、K 和 V 的同类区段相加，再取 13 次中位数。输入视图准备与 5×5 空间卷积为 2.523 ms，空间输出转为时间核布局及输出分配为 0.311 ms，五点时间卷积与融合的特征处理为 2.173 ms。事件插桩与端到端计时分别运行。

## 从帧均值和已投影的文本输入运行

`frame_mean` 为 FP32 或 BF16 的 `[F, hidden_size]`。传入共享 down 权重、本地 head 对应的 up 权重、逐通道 `dt_bias` 和逐 head 的 `A_log`。连续 BF16 权重在融合 kernel 内转成 FP32，可直接用 checkpoint 中的权重。也支持已转成 FP32 的权重。文本 K/V 的形状为 `[L,H,128]`，文本 beta 为已过 sigmoid 的 `[L,H]` 或 `[L,H,1]`。无文本时可省略三个文本参数。输入的视频 Q/K/V、beta 和 bounds 与原接口相同。

```python
from fla_npu.ops.vdn import vdn_forward_from_features

with torch.inference_mode():
    out = vdn_forward_from_features(
        q, k, v, beta, bounds, frame_mean=frame_mean,
        down_weight=down_weight, up_weight=local_up_weight,
        dt_bias=local_dt_bias, a_log=local_a_log,
        text_k=text_k, text_v=text_v, text_beta=text_beta,
        short_conv=short_conv, frame_size=(27, 15),
    )
```

使用融合路径时，关闭 matmul 和 conv 的 HF32。PyTorch 的确定性开关可保持调用方的设置。首次遇到未预置的形状可能触发 CANN host tiling，计时时请注明是否含首次调用。可用 `test_frontend.py` 验证公开入口、FP32 中间结果及最终输出。

## 910B 动态单核验证

对照为 PR #1394 的 `4b4cb940`。本轮使用 20 AIC / 40 AIV 的 910B3、CANN 9.2.1，关闭 HF32 并开启确定性。核心场景调用 `vdn_forward_from_features`，帧均值宽 5376，包含 α 投影、文本初态、K/V 空间和时间卷积、扫描及读出。原 PR 和候选分别在独立进程中使用同一张卡，同一输入，先与 CPU 标杆对比并核对新旧完整 BF16 输出的 SHA-256，再交替计时。每边预热 8 次、测量 72 次。下表取同一轮测量。

| F | H | S | L | 原 PR P50 / P90 (ms) | 动态版本 P50 / P90 (ms) |
|---:|---:|---:|---:|---:|---:|
| 85 | 7 | 405 | 3797 | 6.127 / 6.512 | 5.684 / 6.911 |
| 87 | 7 | 405 | 3799 | 6.214 / 6.419 | 6.076 / 6.289 |
| 85 | 14 | 405 | 257 | 10.163 / 10.706 | 10.000 / 10.318 |
| 87 | 14 | 405 | 257 | 10.263 / 10.466 | 10.164 / 10.309 |

四组的 CPU 精度均通过，新旧输出逐 bit 一致。第一组在该轮的 P90 上升 6.1%；再次独立交替采样，原 PR / 候选的 P50 为 5.604 / 5.562 ms，P90 为 5.765 / 5.725 ms。未观察到可重复的核心回退。四组使用的设备 ELF 内 AIC 和 AIV 函数指令与原 PR 逐字节相同。24 AIC 的动态设备路径未在本轮实测。

新增的模型几何与文本长度单测检查公开入口的实际分派；`3×2×2048` 的设备 profiler 只记录一个混合计算核。精度覆盖单帧、单 token、F=1024、H=64、非整行的矩形网格、S=65536，以及 L=0、4097、65536。例：F=3、H=2、S=77、L=65536 的不连续投影文本输入，与 CPU 标杆的相对 L2 为 6.03e−4，重复输出逐 bit 一致。与分别预计算 α、初态后再执行视频的结果比较，59136 个 BF16 元素中有 1146 个不同，最大绝对差 0.001953125。该结果不构成所有扩展形状跨实现 bit 一致的保证。

下列扩展规格在相同 910B3 上实测。形状均带 K/V 空间和时间卷积；前端入口另含帧均值和投影文本。单独测视频入口时，新旧版本接收相同的预计算初态。两个入口分别构造输入，不能将其耗时相减来估算前端开销。计时前先验证 CPU golden 和重复执行。峰值按单次调用新增的 allocated 统计，包含输出。

| 入口 | F / H | 网格 / S | L | 原 PR → 动态单核 P50 (ms) | 原 PR → 动态单核峰值 (MiB) |
|---|---:|---:|---:|---:|---:|
| 帧均值及文本 | 85 / 7 | 32×64 / 2048 | 3797 | 203.397 → 43.064 | 779.42 → 1414.81 |
| 预计算初态 | 85 / 7 | 32×64 / 2048 | — | 61.089 → 41.185 | 775.34 → 1414.07 |
| 预计算初态 | 87 / 7 | 23×89 / 2047 | — | 58.439 → 46.979 | 776.76 → 1421.93 |
| 预计算初态 | 87 / 7 | 31×67 / 2077 | — | 65.855 → 52.882 | 786.61 → 1440.43 |

前端入口每边测量 20 次，视频入口每边测量 16 次。完整前端 S=2048 的 CPU 相对 L2 为 3.11e−4，重复运行逐 bit 一致。单独预计算 α、文本初态后的最终读出 SHA-256 与原 PR 的完整前端输出相同。新单核与该对照有 35,677 / 155,975,680 个 BF16 元素不同（0.0229%），最大绝对差 0.0078125。表中三个预计算初态场景均与原 PR 全输出逐 bit 一致。以上结果不能外推到未测形状。新形状默认命中单核，不根据性能测量自动切回通用路径。

本轮最终构建通过本目录 `unittest discover` 全部 26 项，无跳过。覆盖小批 Gram 的逐 bit 对照、旧 405-token 分派、新形状的单核分派、CPU 标杆、长文本、布局与非法输入。额外测试将投影文本 K/V 和 beta 在长度为 1 的维度上的步长设为 2^43，L=1/H=2 与 L=3/H=1 均命中动态单核，输出与普通布局逐 bit 相同。
