# RecoverSSM A2 / A3 / A5 开发验证

## 双平台 ATK 内存检测（2026-12-06）

A2 910B3 与 A5 950PR 使用相同的冻结输入验证多层间接寻址和原位写回。逐平台的精度、确定性、内存扫描及融合 kernel 耗时见[算子 ATK 验收记录](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/README.md#a2-与-a5-内存诊断及复测)。

## 950PR FP32 修复复验（2026-12-05）

以同一份 CUDA 输出和原分段容差复测，典型 PCW/PWC 及四组 Group Commit 的状态超差数均为 0，最大绝对误差均为 0；卷积和未写块全部逐位相同。[逐 token 定位、构建与六组复验](validation/a5/V07.md)

## GPU 输出标杆复验（2026-12-05）

以下为修复前的数值基线。

950PR / CANN 9.3.0 在设备 4 上通过公开接口 `kda_recoverssm_commit_compact_fused` 运行。标杆取 CUDA 依次执行 commit、compact 后的实际写回值。以下状态均为 FP32，按[分段容差](api.md#7-标杆与精度)逐元素比较；整个卷积池及未写状态块逐位比较。

| 用例 | 层数 | 状态超差数 / 元素数 | 最大绝对误差 | 卷积 / 未写状态位模式不一致元素数 |
| --- | ---: | ---: | ---: | ---: |
| 典型 PCW | 128 | 29 / 201326592 | 1.49011612e-7 | 0 / 0 |
| 典型 PWC | 128 | 37 / 402653184 | 1.78813934e-7 | 0 / 0 |
| baseline | 2 | 1 / 393216 | 5.96046448e-8 | 0 / 0 |
| all-features | 2 | 0 / 917504 | 5.96046448e-8 | 0 / 0 |
| request-indexed | 2 | 0 / 393216 | 5.96046448e-8 | 0 / 0 |
| aligned | 2 | 5 / 917504 | 5.96046448e-8 | 0 / 0 |

PCW 的首个超差位置为 `(layer,block,head,v,k)=(5,8,0,9,74)`。GPU 为 `6.43132370897e-5`，950PR 为 `6.43173698336e-5`。该元素进入相对误差分支，绝对误差约 `4.13e-9`，允许误差约 `3.93e-9`。PWC 的首个超差位置为 `(1,8,5,65,30)`。六组的最大绝对误差均按全池统计。

典型用例取用户提供的四个 128 层 FP32 NPY。950PR 的输入回读匹配冻结 A2 输入摘要；这批旧 CUDA 文件没有内嵌输入摘要，传到 950PR 后已核对四个输出文件的 SHA256。另对同一 CUDA 标杆离线比较历史 `ascendc_outputs/`，PCW、PWC 的超差数分别为 37、27。四组 Group Commit 的 CUDA 与 NPU 输出均携带匹配冻结文件的输入摘要，卷积为 BF16。全 BF16 典型与 17-token 混合用例待补相同输入的 GPU 转储。生成与复验命令见[测试说明](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/README.md#使用-gpu-输出对照-ascend-c)。

## 非连续视图复验

950PR 使用公开 Python 接口回归逐层状态、correction、卷积、K/G 和请求向量，并通过 ACLNN 验证非连续地址表。910B3 直调验证 FP32 和 BF16 的离散读写。此前以 CPU replay 作对照，按[分段容差](api.md#7-标杆与精度)在 950PR 复测了 128 层典型输入和 17-token 混合精度用例；各布局、dtype 的失败元素计数见[检视报告](operator-review.md)。下文历史记录使用其各自注明的验收口径。

2026-12-05 在 950PR 上通过公开 Python 接口复验了 `baseline`、`all-features`、`request-indexed` 和 `aligned`。Host 从 K/G 视图取得块步长；四组完整状态池和卷积池均与原接口的同输入输出逐字节一致。另将 `baseline`（PWC）和 `all-features`（PCW）的块间步长从 8192 扩为 8256 个元素，首地址偏移 32 个元素，同一份有效输入仍得到逐字节相同的输出。

当前文档契约为单 Stage 融合 KDA replay 与 conv_state compact。公开接口使用 `initial_state`、`conv_state`、`correction` 列表，传入 k/g 视图并从视图描述符读取共享的块步长，并传入五个 INT32 请求数组。`correction`、k 和 g 支持 FP32 或 BF16。A2/A3 每个 `(d,b)` 任务由两个 AIV 各处理 64 行，A5 每个任务由一个 AIV 处理完整状态。A2/A3 每槽处理 16 tokens，A5 每槽处理 8 tokens，均采用双缓冲。

本轮按当前接口重建 `op_host`、A2/A3/A5 融合 kernel 和 Stable-ABI 入口。地址表由 Python 列表适配器从逐层 tensor 提取，设备端直接访问各层 storage。A5 已在 9579 真机上按模型输入采集融合 kernel 耗时，MTE2 与 Vector 的重叠比例仍待单独测量。

A5 跨 head 流水的首次真机复验见 [V02](validation/a5/V02.md)，以 0.7333 ms 为目标的状态读写调优见 [V03](validation/a5/V03.md)。此前请求元数据复用的实验见 [R01](optimization/a5/R01.md)，下节记录其基线版本。

使用 A2 的两组模型输入和 40 个 AIV 在 A5 上复测，PCW、PWC 的融合耗时 P50 分别为 0.953 ms 和 1.435 ms，设备输入及完整输出核对结果见 [V04](validation/a5/V04.md)。

在 32 个 AI Core 的 950DT 上使用全部 64 个 AIV，PCW 和 PWC 的融合耗时 P50 分别为 0.447 ms 和 0.661 ms。32 AIV 对照、精度及原始采样见 [V05](validation/a5/V05.md)。

950PR 上的四组 Verify 与 Group Commit 两层用例均通过完整状态池、卷积池校验，4 个 AIV 的融合耗时 P50 为 19.54–26.80 µs。逐组结果和原始采样见 [V06](validation/a5/V06.md)。

### A5 融合算子定向验证（2026-12-03）

使用 CANN 9.3.0 在 910B3 服务器上为 `Ascend950PR_957d` 交叉编译。四个 dtype 开关的 16 种组合均已实例化并链接为直调库。仿真入口显式构造 tiling，执行同一份融合 kernel。仓库按 `--pkg --soc=ascend950 --ops=recoverssm` 构建 host 和 OPP，核对打包源码包含 arch35 向量函数及最终共享头文件。共享 kernel 头文件 SHA256 为 `cd09b3d796358ac7019190dd1b33649aa749d8cf05bdae1360d3f4333f7c5f62`。

另用 `asc_opc` 编译打包源码中的正式图模式入口，目标为 `Ascend950PR_957d`。生成的 `.o` 和 `.json` 标注为 AIV。910B3 真机回归使用 D=128、B=16、H=6、S=8，PCW 和带边界的 PWC 均通过，状态最大绝对误差分别为 1.34e-7 和 2.09e-7。

**A5 仿真结果**　使用 `msprof op simulator`，K=V=128、H=1、C=3、W=13、S=10。单 AIV 启动，以便覆盖同一 AIV 连续处理多个工作项。验证脚本读回完整状态池和卷积缓存，与 NumPy 逐 token 递推和窗口切片比较。

| 用例 | 覆盖与结果 |
| --- | --- |
| 全 BF16、PCW，D=1、B=3 | 接受长度 [10,0,2]，首请求在第 5 步写边界，末请求无边界、原位整理最终窗口。覆盖 8-token 槽切换、跳过空请求后预取、两种卷积分支。状态、卷积、未写区域逐位一致。本例 g=0，输入为可精确表示的二进制分数。 |
| 全 FP32、PWC，D=2、B=1 | 两层均重放 10 个 token，在第 5 步写边界，使用非零随机 g 和独立的逐层状态地址。跨层预取通过，完整状态池最大绝对误差 4.47e-8，卷积逐位一致。 |

远端验证目录为 `recover-a5-dev/fused.DC6Y0E/prefetch`，保留了构建日志、仿真驱动和参考比较脚本。OPP 包位于同级 `../project/build_out/fla_npu_linux-aarch64.run`，SHA256 为 `ffd29184a354144b9df618bc8d7d75674474eab2090a2d3c815315ec22a51030`。

**仓库静态检视记录**　Host 以 `GetCurNpuArch()` 识别 DAV_3510，kernel 按 `__NPU_ARCH__ == 3510` 选择 arch35 实现。Issue 分类覆盖检查通过（188 项）。直调工程和 OPP 包均引用同一份 kernel。隔离构建树的静态检视记录了以下交付缺口。

| 位置 | 影响及处理 |
| --- | --- |
| `op_host/op_api/aclnn_kda_recoverssm_commit.cpp` 第 61、72 行；`op_host/op_api/kda_recoverssm_commit.cpp` 第 37、42、54 行 | 5 处 `WITHOUT_REPORT` 丢失结构化上下文，其中第 45 行 launcher 路径另有 1 条报错。适配层应按失败阶段及参数使用结构化宏，并补负向用例。 |
| 算子根目录 | 缺少 README，交付时应补入口和运行说明。扫描还发现远端构建树中有两个 Python 缓存文件，提交资产时应排除。 |
| 接口命名 | 已按设计统一为 `kda_recoverssm_commit_compact_fused`。A2/A5 共用新的注册名；仓库的目录级构建筛选参数为 `--ops=recoverssm`。 |

### A2 模型用例定向验证（2026-12-02）

910B3、CANN 9.3.0，Release 直调工程实例化正式 `CommitKernel<0>`（全 FP32）。运行器直接构造 tiling，启动 32 个 AIV。Host tiling 使用仓库现有编译参数单独编译成功。模型尺寸为 D=128、B=16、H=6、K=V=128、S=8，对应满窗 Verify 输入 128 个 token。直调用例从 Verify 后的缓存开始，按请求设 `commit_lens[b] = b % 9`。

测试选用 C=4、W=80，让 73 个历史元素跨过 64 个 FP32 元素的搬运分块。修正后续分块的源偏移，并在搬入、搬出和 UB 槽复用之间配对 MTE2/MTE3 事件。correction 的标量读取等待对应搬运或向量转换完成。

| 场景 | 真机结果 |
| --- | --- |
| PCW，P=16，最终目标为源块，无边界 | 连续两次通过；两次全层状态最大绝对误差均为 1.3411045e-7，卷积池逐元素完全一致 |
| PWC，P=32，最终目标为源块；非空请求另写独立边界块，边界步为 ceil(commit_len/2) | 通过；全层状态最大绝对误差为 2.0861626e-7，卷积池逐元素完全一致 |

比较使用独立 NumPy FP32 递推，状态 atol=rtol=2^-14，卷积比较整个池（含未写位置）。源码 SHA-256 前缀：Kernel 头文件 `46c319507854a5b3`，Host tiling `2beb6e7c7580f364`。本次证据覆盖 FP32 模板的定向直调，公开 ACLNN 调用链及其它 dtype 组合仍待验证。

### A2 与 GPU 共用的模型输入

`benchmark_inputs/pcw.npz` 和 `benchmark_inputs/pwc.npz` 保存从 910B3 融合 kernel 启动前读回的输入。每个文件含第 0 层的 FP32 初态、correction、交错存储的 k/g、物理布局下的卷积状态，以及五个 INT32 请求数组。其它层按该模型的定义展开，层 d 的初态加 d/1024，其余三个张量逐层复制。

设备输入 SHA256 按顺序覆盖五个请求数组，再按层覆盖初态、correction、交错 k/g、卷积存储的全部字节。PCW 为 `9257179a947d24ac329f1441d30e97ce26fa114e50d9e8eef351a65d971d114e`，PWC 为 `4f2785dd77c471c437263b81e2798c71f26569a1776dae3fc8cad4ef0be161ea`。逐层 GM 地址由各设备分配。将两个文件连同脚本复制到 GPU 环境，执行 `python benchmark_gpu_commit.py --case both --input-dir benchmark_inputs`。脚本在第一次 launch 前从 CUDA 设备读回并校验，摘要不同会中止；校验耗时在计时区间之外。A2 导出、重放脚本和日志保存在服务器 `recover-a5-dev/fused.DC6Y0E/shared-inputs.w7kDCJ`。

### GPU 测试输出导出

执行 `python benchmark_gpu_commit.py2 --case both`。脚本读取 `benchmark_inputs/` 中的相同输入，校验 GPU 输入摘要后，从一次串行 commit + compact 的实际设备结果中导出最后一层。PCW 和 PWC 各生成一个 `gpu_outputs/<case>/serial/layer_127.npz`。其中 `state` 为 [P,H,V,K] 的 FP32 状态池，`conv` 保留物理布局 PCW [P,C,W] 或 PWC [P,W,C]，同时保存层号和输入摘要。两组单层张量的原始数据合计约 18 MiB，文件使用无损压缩。

用 `--output-dir` 指定输出位置，`--dump-all-layers` 导出全部 128 层，`--compare-pdl` 将 PDL 运行的输出另存到 `pdl/`。设备读回与写盘均在计时区间外。末层 NumPy 参考检查继续执行。此前的 Ascend C 全量输出保存在 `ascendc_outputs/`，运行 GPU 脚本仅需复制脚本、配套 kernel 源文件和共享输入。

A2 的调度与向量递推见 [R01](optimization/a2/R01.md)，短请求跨 head 流水的最新真机结果见 [V02](validation/a2/V02.md)。

### A2 模型用例 msprof 性能（2026-12-02）

使用上一节的 910B3、CANN 9.3.0、FP32 Kernel 和同一组输入，直调启动 32 个 AIV。每个请求的提交长度为 b % 9，16 个请求合计接受 57 个 token。每次启动前从 Host 恢复所有层的初始状态和卷积历史，启动后同步 stream。每个场景的 msprof op_summary 均包含 12 条 fused / AI_VECTOR_CORE 记录；按启动时间排序，剔除前两次预热，取后十次 Task Duration(us)，P95 使用线性插值。下表只统计设备 Kernel 时间。

| 场景 | 最小 (µs) | P50 (µs) | P95 (µs) | 最大 (µs) |
| --- | ---: | ---: | ---: | ---: |
| PCW，P=16，无边界，最终状态原位写回 | 42734.271 | 43083.840 | 43214.655 | 43215.753 |
| PWC，P=32，非空请求写独立边界块，最终状态原位写回 | 27840.138 | 28031.246 | 28127.935 | 28158.361 |

两组同时改变了物理布局、状态块容量和边界写回行为。原始采集批次为 msprof.TaTkAr，PCW、PWC 分别对应 op_summary_20261202084527.csv 和 op_summary_20261202084541.csv。

### 卷积地址缓存 A/B 对照（910B3，2026-12-02）

以采用 if constexpr 的 Kernel（SHA-256 前缀 1c2e2828aa68）为基线；候选 b1e5919332f8 在每个有效工作项内缓存卷积层基址及三个元素步长。本节沿用上述 FP32 模型输入和设备直调口径。PCW、PWC 的完整卷积池逐元素一致，KDA 状态最大绝对误差分别为 1.3411045e-7、2.0861626e-7。

| 场景 | 基线 P50 / P95 (ms) | 地址缓存 P50 / P95 (ms) |
| --- | ---: | ---: |
| PCW 原位 | 40.652 / 40.997 | 23.127 / 23.139 |
| PWC 原位及边界快照 | 27.932 / 28.163 | 27.976 / 28.192 |

每个场景按基线、候选、候选、基线顺序运行。每轮恢复相同输入并启动 12 次，剔除前 2 次，每版本汇总 20 个 fused 任务的 Task Duration。PCW 两轮候选中位数均约 23.13 ms，PWC 两轮配对差异方向不一致。原始采集批次为 convaddr.kd5O6h。

### 状态和 correction 地址复用（910B3，2026-12-02）

以卷积地址缓存版本 b1e5919332f8 为基线，641f721c0c51 在有效且非空的工作项开始时读取本层状态基址、correction 基址和块步长。FP32 模型 PCW、PWC 全层状态最大绝对误差分别为 1.3411045e-7、2.0861626e-7，卷积池逐元素一致。另以 4 层、各层不同的 correction 值及块尾填充（64、128、192、256 个 FP32 元素）验证 PWC 原位与边界回写，状态最大绝对误差为 7.450581e-8。

沿用上一节 msprof 交替顺序和预热规则，各版本每场景统计 20 个样本。PCW 的 P50 从 23.109 ms 变为 23.089 ms，P95 从 23.227 ms 变为 23.225 ms。PWC 的 P50 从 27.902 ms 变为 27.912 ms，P95 从 28.239 ms 变为 28.202 ms。两组 P50 差异均小于 0.1%。采集批次为 stateaddr.QnWMXj。

### A2 卷积块搬运与首个 head 重放调度（2026-12-02）

910B3 / CANN 9.3.0。对照使用上述相同 FP32 模型、输入恢复、交替顺序和 msprof 统计方法。每个版本每种场景取 20 个有效样本，表中为整核设备耗时。

| 候选对照 | PCW 基线 → 候选 P50 (ms) | PWC 基线 → 候选 P50 (ms) |
| --- | ---: | ---: |
| 时间连续窗口按块搬运（bulktime.JGJYFp） | 23.045 → 19.015 | 27.900 → 27.878 |
| 在以上版本加入 PCW 最终窗口预取，首个 head 重放后写回（overlap.uQKPYD） | 19.017 → 18.926 | 27.942 → 27.944 |
| 独立在块搬运版本上加入 PWC 通道成组搬运（bulkchannels.PVlD2H） | 19.019 → 19.034 | 27.938 → 21.349 |
| 合并版本 83a496cca004 对本轮起点 641f721c0c51（fusedwindows.NNF1A2） | 23.199 → 18.925 | 27.958 → 21.344 |

最终版本 PCW / PWC 的 P95 分别为 18.952 / 21.400 ms，基线分别为 23.244 / 28.220 ms。PCW 的主要收益来自减少搬运指令及逐元素事件次数；预取调度候选另有约 0.09 ms 的整核差异。op_summary 给出整核时间，未测得 MTE2 与 Vector 的重叠比例。

两组模型的完整卷积池逐元素一致，KDA 状态最大绝对误差分别为 1.3411045e-7 和 2.0861626e-7。最终版本另外通过逐层非等步长、边界块与源块重合（C=35，W=156）、大窗口回退（S=33，C=35，W=190）定向直调。Mode 8（仅卷积 BF16）另以 16 位原始载荷验证了 PCW 和 PWC 的完整卷积池。以上是 A2 直调验证。

### A2 向量化状态递推（2026-12-02）

候选 fea61c60dcbd 复用已有 scratch 和边界槽完成行系数广播、外积和状态更新。本轮基线为 83a496cca004。910B3 / CANN 9.3.0 交替 msprof 对照沿用上节模型输入、预热和采样规则，每版每场景 20 个样本。采集批次为 vectorrows.z0D5B6。

| FP32 场景 | 基线 P50 / P95 (ms) | 新版 P50 / P95 (ms) |
| --- | ---: | ---: |
| PCW 原位 | 18.925 / 18.943 | 3.735 / 3.756 |
| PWC 原位与边界 | 21.350 / 21.396 | 6.725 / 6.774 |

与独立 CPU 递推对照，FP32 模型 PCW、PWC 的状态池最大绝对误差分别为 1.3411045e-7、2.0861626e-7，卷积池逐元素一致。非等 correction 块步长、边界块与源重合、S=33 跨 token 槽回归均通过。另验证 mode 6（BF16 correction/k/g、FP32 状态和卷积），PCW 长窗口和 PWC 边界快照的状态最大绝对误差分别为 1.4901161e-7 和 5.9604645e-8，卷积池逐元素一致。

### A2 小型紧密 PWC 整窗搬运（2026-12-02）

910B3 / CANN 9.3.0，最终源码 2ff5eaee70d5，对照基线 fea61c60dcbd。PWC 模型配置 C=4、W=80、S=8，每个 FP32 窗口为 73 × 4 × 4 = 1168 B，最终窗口和边界窗口均能在写回前完整暂存。本轮交替运行基线和新版，预热及有效样本数沿用上节，以下为同批 msprof 整核时间（densehistory.imRAZe）。

| FP32 场景 | 基线 P50 / P95 (ms) | 新版 P50 / P95 (ms) |
| --- | ---: | ---: |
| PCW 原位 | 3.702 / 3.709 | 3.699 / 3.712 |
| PWC 原位与边界 | 6.125 / 6.163 | 4.033 / 4.054 |

两组模型输入的状态池最大绝对误差分别为 1.3411045e-7、2.0861626e-7，完整卷积池逐元素一致。另通过源块与边界块重合、无边界满 4096 B、奇数通道大窗口回退、带填充的时间步长（16400 元素）及 mode 8 的 BF16 卷积原始载荷比较。

独立尝试过按通道片跨时间发多块 DMA：精度通过，但 PWC 同批 P50 从 6.105 ms 增至 6.458 ms。进一步合并 KDA 输入的跨 token 搬运也未显示收益。最终实现保留原有 KDA 输入搬运和大窗口分片路径。

### 本轮 A2 代码开发记录（2026-12-01）

在 910B3、CANN 9.3.0 环境完成 OpenProject OPP 构建，算子 Host、tiling、aclnn 头文件和 Stable-ABI 头文件校验通过。A2 FP32 模板 mode 0 经 `asc_opc`/CCEC 成功生成 kernel object，文件大小 158,792 B。编译过程中修正了 TilingKey 声明未包含到 kernel 编译单元、动态实现生成器未指向 `ascendc/recoverssm` 源码目录，以及 kernel 入口保留框架要求的 ref tensor 参数等问题。

初始真机 `GetWorkspaceSize` smoke 曾因缺少 `TilingParse` compile-info 注册在 `AutoTilingParser` 报错 `compile info not contain [_pattern]`。将空 `CommitCompileInfo` 注册到同一 `IMPL_OP_OPTILING` 链后，parser 与 `GetWorkspaceSize` 通过，kernel 可以入队。首轮 kernel 执行因卷积 compact 的单元素 `DataCopyPad` 使用了非对齐 UB 暂存地址而触发 AIV MTE alignment exception（同步返回 507035）。将每个通道的单元素读写改为复用 256 B 对齐的 UB 槽后，A2 FP32 smoke 连续运行两次通过。

本轮 smoke 覆盖 `D=1,P=3,H=1,K=V=128,S=8,T=2,L=1`、PCW FP32 convolution、final block 1 与 boundary block 2。两次均 `state max error=4.6875e-05`、状态错误元素数为 0、卷积状态 mismatch 为 0，workspace 为 512 B。比较容差为 `2^-14`。这只验证 A2 FP32 mode 0 和该单一请求场景。其余 15 个 dtype 模板、空请求、alias、PWC、BF16、混合 dtype、长 T、A3/A5 和性能均未完成验证。

服务器设备 6 未发现本轮 smoke 进程以外的 NPU 任务。本轮未终止其他用户进程。构建和调试使用的独立 smoke 源码位于服务器 `/tmp/recoverssm_api_smoke.cpp`，临时日志位于 `/tmp/recoverssm-*`。

历史提交为 `ascend910_93` 的 KDA-only Stage 0 开发版本。独立工作项实现参考为 CHUNK_INDEPENDENT V1，来源提交 `a78efa9512dfa64c20b2a58a75e84e88a054d694`，采用独立任务及 grid-stride 分派。工程入口参考本仓 `f644f2f9` 的 RecurrentKda。该实现使用旧 plan 与旧 UB 预算，不满足当前融合设计。

| 验证项 | 实现位置及证据 |
| --- | --- |
| 历史注册、形状与 dtype | `op_host` 下的 def、InferShape、tiling。历史直调时 checkpoint 输入和输出使用同一地址，当前接口尚未接入。 |
| 分组与 UB | `op_kernel/kda_recoverssm_commit_tiling.h` 和 host tiling。静态断言覆盖 V=128/256 的 88640/90688 B 峰值。独立脚本对空计划、多层、多波、奇数核在内的 40 个组合检查每个任务的行覆盖和互斥。 |
| 重放与写回 | `op_kernel/kda_recoverssm_commit.cpp` 实现设备计划过滤、FP32 递推、边界快照和 BF16 最近偶数舍入。空计划在框架入口启动一个无操作 block。 |
| 数值实现差异 | 归一化用 sqrt 后取倒数。softplus 使用稳定形式，sigmoid 的指数入参上限为 80。数学等价性和有限精度误差需通过 CPU 对齐及 A3 数据验证。 |
| 同步 | BF16 暂存读写由 MTE2→V、V→MTE2、V→MTE3 和 MTE3→V 的成对事件保护。标量交换使用 V→S、S→V。A3 编译及运行需确认事件编号、操作指令和连续工作项的实际执行。 |

本机为 Windows，未发现 CANN 编译器、Linux 构建环境或 NPU。待在 A3 完成单算子编译与直调精度，覆盖 V=128/256、两分支、FP32/BF16、T=0/1/8、L=T、原位别名及无效计划。边界和最终输出使用 `atol=rtol=2^-14`，其它块逐位比较。之后按仓库阶段 4 接入 aclnn 与 Stable-ABI 并验证完整调用链。

## 历史结果：旧版 A2 910B3 真机直调

Host 注册和 CMake 已启用 `ascend910b`。CANN 9.3.0 下，仓库构建生成了 32 套 dtype 编译参数。独立 Release 工程用 Ascend C 编译并链接了 910B3 AIV 内核，测试入口显式传入 tiling 数据和模板参数，用同一设备地址绑定 checkpoint 输入和输出。仓库 OPP 构建及 aclnn 调用链尚待验证。

固定随机种子 438，使用 NumPy CPU 参考和 `atol=rtol=2^-14` 对比边界和最终状态。直调覆盖 `K=128`、`V=128/256`、两种门控、`T=0/1/8`、无边界、`L=T`、`src=dst` 和无效边界。BF16 组使用 BF16 checkpoint 与缓存，门控参数使用 FP32。所有未写块通过逐位检查。

| 用例组 | 通过数 | 结果 |
| --- | --- | --- |
| FP32 | 24/24 | 最大绝对误差约 1.19e-7 |
| BF16 | 21/24 | 3 个 V=256 用例共 7 个元素超差，最大绝对误差 0.0009765625 |

超差出现在 softplus 的 `T=1,L=1`、`T=8,L=8,src=dst` 及 sigmoid 的 `T=8,L=3`。将同一份 BF16 输入解码为 FP32 后直调 FP32 内核，再在 CPU 执行 BF16 最近偶数舍入，复现了全部 7 个超差元素。设备与 CPU 的 FP32 计算差异在 BF16 舍入边界处产生相邻的输出值。改用 FP64 诊断参考后，超差位置发生变化。BF16 精度验收未通过。混合 dtype 全覆盖、Host tiling 调用及正式标杆对齐尚待验证。

## 历史结果：旧版 A2 910B3 msprof 性能采集

按 KernelBuildCourse Lab 2 的方式用 `msprof` 包住直调 runner，解析 `mindstudio_profiler_output/task_time_*.csv` 的 `AI_VECTOR_CORE` task_time。设备为 NPU 6。每个配置先预热 200 次，再记录 1000 次，重复 7 轮。输入 HBM 分配和初始化在采集迭代前完成，kernel 内含两个 AIV 的并行工作；不含 H2D/D2H 拷贝，也不含 aclnn/OPP Host tiling 路径。每个配置实际采得 7200 个 AIV task，表中报告 task 时间中位数。

| dtype | V | T | task_time 中位数 | 最小值 | 最大值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 128 | 8 | 40.415 us | 40.315 us | 50.314 us |
| BF16 | 256 | 8 | 79.530 us | 79.310 us | 81.990 us |

这些数据是当前独立直调 kernel 的硬件 task 时间基线。两种配置的 V 和 dtype 同时不同，不能据此归因 V 或 dtype 的单独影响。BF16 结果对应前述精度未通过的当前实现。profiler 原始数据保存在服务器 `recover-a2-direct/prof_output`。

## 历史结果：参考 Verify + Group Commit 用例的旧版 A2 复测

按 [test_kda_recoverssm_verify_and_group_commit](../test_kda.py#L593) 的四组参数，使用 `D=2, B=2, H=4, K=V=128, S=8` 和接受长度 `[2,8]`。NumPy 按种子 20260808 生成同分布输入，CPU Verify 参考生成 FP32 correction 和 BF16 key/gate，checkpoint 和门控参数为 FP32。Host 根据参考用例的目标块构造等价 plan。对齐组在第二条请求重放 4 步时写边界快照。直调固定 `blockDim=32`。

四组边界和最终状态均通过 `atol=rtol=2^-14`，最大绝对误差均为 `8.94e-8`，未写块逐位一致。原 pytest 依赖 vLLM 的 NVIDIA Triton 路径，本轮只在 910B3 执行 Ascend C 状态提交。原 Verify 设备输出、设备端计划生成和卷积状态整理未验证。

每次启动前恢复初始 checkpoint。每组剔除 1 次精度检查和 10 次预热，以之后 100 次的 `msprof task_time(us)` 统计 kernel 耗时。

| 用例 | 状态块容量 | 门控 | 中位数 (µs) | P95 (µs) |
| --- | ---: | --- | ---: | ---: |
| baseline | 3 | softplus | 41.615 | 41.895 |
| all-features | 7 | sigmoid 下界 -5 | 41.805 | 42.035 |
| request-indexed | 3 | sigmoid 下界 -5 | 41.375 | 41.595 |
| aligned | 7 | softplus | 42.095 | 42.295 |

## 历史结果：旧版 A5 开发验证

CANN 9.3.0 使用 `Ascend950PR_957d` 目标交叉编译并链接了独立直调库。直调实例覆盖 V=128/256、两种门控以及 `[FP32, FP32, BF16, FP32, FP32]` 和 `[BF16, BF16, FP32, BF16, BF16]` 两组输入 dtype，字段顺序为 checkpoint、correction、kg、a_log、dt_bias。静态 UB 布局上限为 42,528 B，Host 另外计入 2 KiB guard。当前服务器设备为 910B3，A5 真机精度、同步和性能待验证。仓库 OPP 打包、正式 tiling 调用和完整 dtype 矩阵也待验证。

将兼容引擎移至独立头文件后，在 910B3 重新构建直调库并重跑上述四组 Verify + Group Commit 参考用例。四组均通过 `atol=rtol=2^-14`，最大绝对误差为 `8.94e-8`，未写块逐位一致。
