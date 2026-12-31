# VDN forward 全融合 Ascend C 算子设计

## 1. 目标

`VdnForward` 从逐帧均值、视频 Q/K/V 和可选的文本投影计算窗口外的注意力结果。
Ascend 910B 和 910C 共用一次混合 AIC/AIV 发射。模型侧计算窗口内注意力，并负责
后续 RMSNorm、门控和输出投影。输入布局、可选参数组合和示例见[接口文档](api.md)。

## 2. A2/A3 共用 arch22 单 kernel 实现

### 2.1 接口、任务域与架构分派

`F` 为帧数，`H` 为本卡头数，`S` 为每帧 token 数，`D = 128` 为单头维度，
`L` 为投影后的文本长度。Q/K/V 视图中元素 `[f,h,s,d]` 相对首元素的字节偏移为
`2 * (((f * S + s) * H + h) * D + d)`。输出按 `[F,H,S,D]` 连续写回。

Host 通过 `ASCENDC_TPL_SEL_PARAM` 选择头维度模板，五个衰减投影输入独立取 BF16 或
FP32，共注册 32 种类型组合。Host 用 `SaveToBuffer` 保存分块、workspace 偏移和
迭代参数，设备端通过 `GET_TILING_DATA` 读取。运行时按
`C = min(AIC, floor(AIV / 2))` 个混合组启动，每组一个 AIC 和两个 AIV。
跨组依赖通过 `SyncAll` 同步，Host 配套设置 `SetScheduleMode(1)`。

每个 BF16 特征区和 FP32 矩阵区的目标预算分别为 512 MiB 和 128 MiB。Host 将预算
折算为帧数，再结合块内寻址上限及调用方的 `frame_tile` 确定分块。

```text
stride   = H * S * D
N        = floor(INT32_MAX / stride)
halo     = 4 if conv else 0
available = F if N >= F else N - halo
capacity = max(1, min(floor(512 MiB / (2 * stride)), floor(128 MiB / (4 * H * D * D))))
limit    = min(available, capacity, frame_tile if frame_tile > 0 else F)
T        = ceil(F / ceil(F / limit))
```

`available < 1` 时无法容纳一帧及必要邻域。开启卷积后，有效帧块 `[a,b)` 读取
`[max(0,a-2), min(F,b+2))`，仅写出有效帧的状态。块内寻址需满足
`min(F,T+halo) * stride <= INT32_MAX`。读出块另按头数分组，
`G = 4 if H <= 8 else 2`，块长为 `min(T, max(1, 4 * floor((F + 2 * G) / (4 * G))))`。

### 2.2 计算与跨阶段生命周期

| 阶段 | 执行单元与实际计算 | 后继依赖与释放条件 |
| --- | --- | --- |
| Stage 0 | AIC 计算两次投影，AIV 生成衰减 α，混合核按头分批求文本初态 | 初态写入双向扫描边界，文本临时区供视频分块复用 |
| Stage 1 | 逐帧块完成可选的 K/V 短卷积、特征变换、Gram 矩阵和更新项 | 时间卷积消费相邻帧的空间卷积结果，Gram 矩阵就绪后启动求逆 |
| Stage 2 | AIC/AIV 协作做 Newton–Schulz 迭代并构造帧间转移 | 保留转移和更新矩阵，临时区可返回 Stage 1 处理下一块 |
| Stage 3 | AIC 按头双向扫描，AIV 并行计算对数衰减前缀和 | 全部帧块完成 Stage 2 后启动，读出依赖两个方向的边界状态 |
| Stage 4 | AIV 合并窗口外状态，AIC 将状态投影到 Q 上 | AIV 准备下一块时 AIC 读上一块，交替复用两组缓冲区 |

#### Stage 0：帧衰减和文本初态

```text
delta = (frame_mean @ down_weight.T) @ up_weight.T + dt_bias
alpha = exp(-exp(a_log) * softplus(delta))
```

投影沿 K 维由负责输出块的同一核做 FP32 累加。文本 K/V 和 sigmoid 后的 beta
按传入步长读取，每个头独立构造下文的 M 和 B，将 `0.5 * (B @ inverse(M))`
作为两个方向的初态。未传入文本时初态为零。

#### Stage 1：卷积、特征和矩阵构造

K 和 V 各做 5×5 逐通道空间卷积，再做长度为 5 的时间卷积。两个方向均在边界补零。
关闭卷积时直接处理视频投影。

- S ≤ 7792 时，AIC 以 16 通道为一组做空间卷积。令 `P = min(C,4)`，
  核 c 处理从 `c % P` 开始、步长为 P 的通道组。每个通道组从第
  `floor(c / P)` 帧开始，按该组实际分得的核数跨帧迭代。20 核和 24 核
  分别形成 5×4 和 6×4 划分。空间卷积按前后两段调度，AIV 在所需的右侧两帧
  就绪后即可做时间卷积，此时 AIC 可继续处理后段、另一路输入或 Gram 矩阵。
- 更大网格的单帧平面超出双缓冲容量，AIV 按行分块并补齐水平邻域。
  同一头相邻像素之间，每次搬运 D/16 个 32 字节块，跳过 (H−1)×D/16 个块。

Q/K 经过 SiLU 后按最后一维做 L2 归一化，分母下限为 1e−6。V 经过 SiLU，
beta 沿通道广播。以下矩阵均按单帧单头表示，文本使用相同的 K/V 变换。

```text
G = K.T @ (beta * K)
M = I + (G + G.T) / 2
B = BF16(BF16(beta * V).T @ K)
```

#### Stage 2：FP32 求逆与帧间转移

视频采用谱界 `σ = S * 33 / 32`，给 BF16 归一化误差留出余量。
文本采用 `σ = L`，L > 4096 时同样放大 33/32。令 `c = 2 / (2 + σ)`，
文本从 `X = c * I` 开始，视频直接构造第一轮结果 `2 * c * I - c² * M`。

```text
P = M @ X
R = 2 * I - P
X = X @ R
```

每个混合组交错处理四个矩阵。第 g 组中第 i 个矩阵的编号为
`core + (4 * g + i) * C`，尾组仅处理有效矩阵。AIC 通过 FIX 写出 P 并发送
标志 i，两个 AIV 各处理 64 行并将 R 写回原地址。MTE3 发送标志 `4 + i` 后，
AIC 才能使用 R 更新 X。组间使用标志 8 同步临时区复用。
视频 S > 1024 或文本 L > 4096 时保留 FP32 残差修正。

#### Stage 3：双向扫描

令 `A[t] = diag(alpha[t]) @ inverse(M[t])`，`J[t] = B[t] @ inverse(M[t])`。
任务编号按核号起步，以 C 为步长遍历 2H 个任务，前 H 个正向，后 H 个反向。
同一头同一方向沿时间递推，AIV 同时以 32 通道为一组计算 U。

```text
Prefix[0]   = Suffix[F] = Seed
Prefix[t+1] = Prefix[t] @ A[t] + J[t]
Suffix[t]   = Suffix[t+1] @ A[t] + J[t]
U[0]        = 0
U[t+1]      = U[t] + log(max(alpha[t], 1e-12))
```

#### Stage 4：合并状态与读出

对帧 t 的排除窗口 `[lo, hi]`，以下衰减因子沿状态矩阵的列作用。
每次最多读出 128 个 token，尾块按有效行数写回。

```text
left   = Prefix[lo] * exp(U[t+1] - U[lo])
right  = Suffix[hi+1] * exp(U[hi+1] - U[t])
state  = BF16(left + right)
out[t] = BF16(Q[t] @ state.T)
```

例如 F=85、H=7、S=405，未限制帧块时 T=85。20 个混合组处理 595 个视频矩阵，
其中 15 组各处理 30 个，另 5 组各处理 29 个。随后有 14 个扫描任务，
读出分为 20、20、20、20、5 帧。

### 2.3 Workspace 结构与搬运

各段采用 64 位字节偏移并按 512 字节对齐，总量另加平台系统 workspace。
下表以 `B = T * H * D²`、`V = max(T * H * S * D, L * D)` 表示元素数。

| GM 区域 | 容量与生命周期 |
| --- | --- |
| Alpha、Logs | FP32，分别保存 F 和 F+1 帧的逐头逐通道衰减和对数前缀和 |
| Trans、Prefix、Suffix | FP32，分别保存 F、F+1、F+1 帧的 H 个 D×D 矩阵 |
| ConvOut、Panel | 开启卷积时各为 `2 * min(F,T+4) * stride` 字节，帧块间复用 |
| Key、Value | 各为 2V 字节，文本、视频特征和分块读出复用 |
| GramA、SystemMatrix、First、Inv | 各为 4B 字节，保留当前块的 Gram、线性系统、初值和逆矩阵 |
| Work | 每个 AIC 使用 6 个 FP32 矩阵，即 384 KiB |
| State、B16 | 各为 2B 字节，读出阶段交替存放合并状态 |

### 2.4 UB、L1、L0 与事件

| 计算 | 片上分配及复用 |
| --- | --- |
| 空间卷积 | L1 双缓冲每份 256 KiB，L0A 感受野分块、L0B 滤波器和 L0C 累加结果分别双缓冲 |
| 求逆 | L1 按 8 份 64 KiB 分配，L0A/L0B 沿 K 维按 32 分块，L0C 双缓冲。AIV 的 UB 按 64 KiB 分别预留 2I、输入和残差区 |
| 扫描 | L1 各用 64 KiB 保存状态和转移矩阵，AIV 前缀和分组受 12 KiB 临时区限制 |
| 读出 | AIV 以两个 32 KiB 区域保存前后向半矩阵，另用 2 KiB 保存权重、16 KiB 保存 BF16 结果。AIC 使用 L1 中的 Q 和状态矩阵做投影 |

生成 gather 索引时，`S_MTE3` 保证标量写入完成后再搬出，`MTE3_S` 保证复用 UB
前最后一次搬出已完成。求逆时 AIV 用 `MTE2_V` 和 `V_MTE3` 约束残差计算的读写顺序。

### 2.5 数值与验证边界

时间卷积逐次乘加保留 BF16 舍入。两种 PyTorch 确定性设置使用同一实现。
不同设备的分核与 FP32 累加顺序可能影响 BF16 末位。

随附单测和基准脚本要求 BF16 输出的相对 L2 误差小于 0.007，最大绝对误差与 CPU 标杆最大绝对值之比小于 0.04。

### 2.6 构建

构建需要 Ascend C 编译器、PTO 头文件和 CATLASS。在仓库根目录按目标设备选择一条命令。

```sh
# Ascend 910B
FLA_NPU_SOC=ascend910b FLA_NPU_OPS=vdn_forward python scripts/build_wheel.py
# Ascend 910C
FLA_NPU_SOC=ascend910_93 FLA_NPU_OPS=vdn_forward python scripts/build_wheel.py
```

### 2.7 精度验证与性能测试

测试从帧均值、α 投影权重和可选的已投影文本 K/V、beta 调用 `vdn_forward_from_features`。CPU 标杆计算 α，独立求解文本和视频线性方程组，并复现 K/V 空间与时间卷积的 BF16 舍入。设备用例通过同一动态入口覆盖每帧 405、810、1620 个 token 及邻近网格，还包括尾帧、长文本、非连续文本视图和 PyTorch 的两种确定性设置。

在仓库根目录运行以下命令。第一条仅检查 CPU 标杆，第二条在安装了对应设备 wheel 的环境中执行完整测试。

```sh
python -m unittest discover -s tests/atk/vdn_forward -p test_reference.py
VDN_TEST_DEVICE=0 python -m unittest discover -s tests/atk/vdn_forward
```

下面三组命令固定 85 帧、7 头和 3797 个文本 token，测量包含 K/V 卷积、帧均值投影和文本初态的完整入口。`--short-conv` 的参数顺序为高、宽。每组计时前都与 CPU 标杆比较。

```sh
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 27 15 --text-length 3797
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 27 30 --text-length 3797
python tests/atk/vdn_forward/scripts/bench_forward.py --device 0 --frames 85 --heads 7 --short-conv 54 30 --text-length 3797
```

添加 `--deterministic` 可测 PyTorch 确定性模式。脚本关闭 matmul 和卷积的 HF32，预热八次，输出同步墙钟耗时分位数和所选卡的显存分配峰值。该耗时包含 Python 调用和同步开销。要查看纯设备耗时和发射次数，可用 profiler 检查 `VdnForward` 记录。

ATK 用例见[测试说明](../../../../../../tests/atk/vdn_forward/README.md)。

```sh
bash tests/atk/run_test_cpu.sh -op=vdn_forward -npu_device_id=0 -scope=accuracy
```
