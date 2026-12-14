# GlmKdaPdVerify · Ascend A5 普通 PD Decode 算子接口

**版本：2026-12-11，H96 / B1–16 已确认接口。** 本文将 A5 从 FLA #1449 的“输入投影到输出投影”入口调整为与 A3 的 17 张量调用形式一致的“投影完成后到门控 RMSNorm”入口。保留同一个 Python 名称、17 个张量参数和 ACLNN 实参顺序；A5 的 `checkpoint` 同时支持 **BF16 / FP32**，这是用户已确认的要求。用户明确要求普通 PD 入口固定 H=96，Batch 泛化范围为 1–16；这是对原 H64 契约的替换。测试与性能结果见 [验收记录](validation.md)。

`npu_glm_kda_pd_verify` 处理 GLM-5.3-Flash 单层的一次普通 RecoverSSM Verify。请求所在 Decode rank 收齐完整 96 个 head 的投影结果后，算子执行 **四抽头因果卷积与 SiLU → RecoverSSM Verify → sigmoid 门控 RMSNorm**，返回连续 BF16 `gated[C,96,128]`。输入投影、输出投影及 TP 通信由模型执行。算法家族为 `linear_attention`，目标架构为 `ascend950`（Ascend 950PR/950DT 系列；实际子型号由开发环境核对）。

配套文档：[A5 实现方案](design.md)。修改基线为 [FLA #1449](https://github.com/flashserve/flash-linear-attention-npu/pull/1449) 的 `a662b815d5df60c84e997bfaa807217eed8b203d`、[vLLM Ascend #23974](https://github.com/vllm-project/vllm-ascend/pull/23974) 的 `a0d43a9d4a3281f7c92b75f16dbdddd179f581c4`。A3 对照为 FLA #1513 的 `118e919` 和模型 #24276 的 `45c239b`。

## 计算范围

| 阶段 | 执行方 | 输入、输出与边界 |
|---|---|---|
| QKV/beta 分片投影与交换，两路门投影 | 模型 | KDA local TP8 每个投影 rank 处理 12 个 head；交换后请求 owner 得到完整 96 个 head。传入 `qkv/g1/beta/g2`，不传投影权重。 |
| 四抽头因果卷积与 SiLU | 融合算子 | 对有效 token 的 Q/K/V 计算，按上一轮接受数选取三行历史，写回原始 QKV 历史。 |
| RecoverSSM Verify | 融合算子 | 只读 checkpoint，计算本窗口输出并写四份候选记录。 |
| sigmoid 门控 RMSNorm | 融合算子 | 保留 Verify 读出的 BF16 边界；返回 `[C,96,128]`，空页输出和容量尾部补零。 |
| O 投影及其通信 | 模型 | `gated.flatten(1)` 得 `[C,12288]`，进入现有 local TP8 O 投影、通信和本地行截取。 |
| 采样后的 Commit | 模型 | 沿用现有 Triton Commit，根据本轮实际接受前缀更新 checkpoint 和整理卷积历史。 |

A3 的 `o_proj` 也在 `GlmKdaPdVerify` 返回后执行。A5 的区别在于本次配置要求 O 投影采用 local TP8；算子内的 checkpoint 矩阵乘不等于模型的输出投影。

## 接口签名

### Python 接口

```python
from fla_npu.ops.ascendc import npu_glm_kda_pd_verify


def npu_glm_kda_pd_verify(
    qkv, g1, beta, g2,
    conv_taps, conv_history, a_log, dt_bias, norm_weight,
    checkpoint, query_start_loc, state_indices, conv_num_accepted,
    correction, key_gate, decay_cache, normalized_key_cache,
    *,
    lower_bound=-5.0,
    norm_eps=1e-6,
):
    # 返回新分配的 BF16 连续张量 gated[C,96,128]
    ...
```

前 17 项都是必传张量，须位于同一 NPU；末两项是仅限关键字的浮点属性。调用方持有并分配历史、checkpoint 和四份记录。`conv_history` 与四份记录原地更新；`checkpoint` 和其它输入只读。该入口用于推理，不提供反向传播。

### ACLNN 两段式调用

与 A3 保持相同符号和参数顺序。Python 包装层去掉 `g1/beta` 的前导单维，将 `norm_weight` 转为连续 FP32，将 `state_indices` 连续化；历史、checkpoint 和四份记录保留原始 shape/stride/storage_offset 描述符；Host 从描述符读取外层 stride，保留现有页数和四个 stride 属性以兼容 ACLNN 调用。**FP32 checkpoint 不降为 BF16，BF16 checkpoint 不展开整个页池为 FP32。**

```c
status = aclnnGlmKdaPdVerifyGetWorkspaceSize(
    qkv, raw_g, raw_beta, output_gate, conv_taps, history,
    a_log, dt_bias, gamma, checkpoint, starts, pages, accepted,
    correction, key_gate, decay_cache, normalized_key,
    slots, history_page_stride, history_row_stride,
    state_page_stride, state_head_stride, lower_bound, norm_eps,
    gated, &workspaceSize, &executor);

status = aclnnGlmKdaPdVerify(
    workspace, workspaceSize, executor, stream);
```

原生 `raw_g` 为 `[C,96,128]`、`raw_beta` 为 `[C,96]`、`gamma` 为 FP32 `[128]`、`slots=P`。属性中 P 和四个 stride 为整数，`lower_bound/norm_eps` 为浮点值。其它张量 dtype 见下表。workspace 由第一段查询，第二段在调用方当前 stream 上执行。PyTorch schema 必须将历史和四份记录标记为可变实参，不把 checkpoint 标为可变。

## 支持范围

### 形状符号与组合约束

| 符号 | 定义 |
|---|---|
| B | 本次 Verify 请求行数，`1≤B≤16`。支持范围内全部整数 Batch 及合法的变长请求批；B=1、12、16 优先验证。B=0 或 B>16 在 Python 和 ACLNN Host 启动前拒绝。 |
| T、C | `T=query_start_loc[B]`，`0≤T≤C`；C 是投影/通信/图的本 rank token 容量，输出始终有 C 行。C 不固定为 192。 |
| N、Dk、Dv、S | 固定 N=96、Dk=Dv=128、窗口容量 S=6。MTP5 的满窗口为一个当前 token 加五个候选 token。 |
| L_b | `starts[b+1]-starts[b]`，每请求本轮长度为 0～6，`T=ΣL_b`。 |
| P | 物理状态页数，`P≥1`。卷积历史与 checkpoint 使用相同页号，页 0 保留为空页。 |
| R | 四份 Verify 记录的请求行容量，`R≥B`。记录按请求行写，容量无需等于 P。 |

所有形状、步长和分配大小必须能够被实现采用的整数类型安全表示，容量计算使用溢出检查。N、D、抽头数、窗口上限不匹配时拒绝此入口；模型在调用前选择兼容路径。用户未为本次接口设置额外 workspace 的字节上限，实际大小按实现方案和 tiling 查询。

### 输入、权重与返回值

| Python 参数 | dtype / 逻辑形状 | 含义 |
|---|---|---|
| `qkv` | BF16 `[C,36864]` | 原始投影，每行依次为 Q、K、V，各占 `96×128=12288` 项。 |
| `g1` | BF16 `[1,C,96,128]` | 原始衰减门投影，尚未加 bias、计算 sigmoid 和 exp。 |
| `beta` | BF16 `[1,C,96]` | 每 token、每 head 的原始更新门，算子内部取 sigmoid。 |
| `g2` | BF16 `[C,96,128]` | 原始输出门，算子内部取 sigmoid。 |
| `conv_taps` | BF16 `[4,36864]` | 模型在加载/更新权重时，将 `conv1d.weight[36864,1,4]` 去掉单维、转置、转 BF16 并连续化，缓存后复用。 |
| `a_log` | FP32 `[96]` | 每个 head 的衰减尺度参数。 |
| `dt_bias` | FP32 `[12288]` | 每个 key 通道的衰减偏置。 |
| `norm_weight` | BF16 或 FP32 `[128]` | 各 head 共用；原生计算使用 FP32。模型优先传加载时缓存的 FP32 权重。 |
| `lower_bound` | 有限浮点数，`-5≤lower_bound<0` | 对数衰减下界，默认 -5.0。 |
| `norm_eps` | 有限正浮点数 | RMSNorm epsilon，默认 1e-6。 |
| 返回 `gated` | BF16 `[C,96,128]`，连续 | 有效输出、空页输出与容量尾部共同组成完整 C 行。 |

### 跨调用状态、Verify 记录与元数据

| Python 参数 | dtype / 逻辑形状 | 访问与语义 |
|---|---|---|
| `conv_history` | BF16 `[P,8,36864]` | 按物理页读写。取窗起点 `a=clamp(conv_num_accepted[b]-1,0,5)`，读取历史第 a～a+2 行。非空有效请求写回所选三行的后两行及本轮 L_b 行原始 QKV，覆盖该页前 `2+L_b` 行。 |
| `checkpoint` | **BF16 或 FP32** `[P,96,128,128]` | 按物理页只读。最后两维为 `[value,key]`。Verify 中间计算升至 FP32，窗口末状态不写回。 |
| `query_start_loc` | INT32 `[B+1]` | 设备上的非降前缀，首项为 0，末项不超过 C，每个差值不超过 6。 |
| `state_indices` | INT32 `[B]` | 页映射；0 表示空页，活动页为 `1…P-1`。允许页表第一列等非连续视图，由包装器连续化。 |
| `conv_num_accepted` | INT32 `[B]` | 上一轮计数，仅用于选旧卷积历史；通过上述 clamp 得到起点。不是本轮 Commit 的接受长度。 |
| `correction` | FP32 `[R,96,6,128]` | 按本轮请求行写修正向量 u，已经乘 sigmoid(beta)。 |
| `key_gate` | BF16 `[R,96,6,256]` | 只写有效步的前 128 项 raw K，即卷积、SiLU 后、归一化前的 K；后 128 项保留原值。 |
| `decay_cache` | BF16 `[R,96,6,128]` | 写单步衰减 d，供现有 Commit 使用。 |
| `normalized_key_cache` | BF16 `[R,96,6,128]` | 写归一化 K，供现有 Commit 使用。 |

例如 `P=8,R=2,B=2,state_indices=[7,3]`，请求 0 读状态页 7、写记录行 0；请求 1 读状态页 3、写记录行 1。活动请求必须独占其可写历史页。四份记录每个请求行槽共 **864 KiB**；整个模型持有 `R×864 KiB`，不计为算子临时 workspace。

### 布局、别名与原生物理视图

`conv_history`、`checkpoint`、`correction`、`key_gate`、`decay_cache`、`normalized_key_cache` 支持外层非连续，末维必须 stride=1；其余张量仍要求连续，页号除外。stride 单位为元素。

| 对象 | 支持的布局 |
|---|---|
| 六个历史/状态/记录张量 | 所有 stride 为正；末维连续；允许外层 padding、切片和轴置换，允许非零 storage_offset；无需 16 元素对齐。每个张量独立使用自己的 stride。 |
| 不重叠条件 | 将 size>1 的轴按 stride 升序排列，extent 初始为 1；每轴须 stride≥extent，再令 extent+=(size−1)×stride。拒绝重叠及不满足此条件的交错 as_strided 布局。 |
| 搬运范围 | history 的行、checkpoint 的 V 行及四份记录的时间步 stride，其 `(stride−128)×元素字节数` 不超过 UINT32_MAX；整个 view 必须位于真实 storage 内且地址计算不溢出。 |
| 页号 | 支持非连续一维视图，包装器显式连续化；准备成本纳入完整调用计时。 |

历史与五份缓存直接使用原始 view 的地址和偏移，原地写回模型持有的存储，不物化连续副本。ACLNN 同时保留旧版一维 history/checkpoint 物理视图：长度分别为 `(P−1)×hp+7×hr+36864` 与 `(P−1)×sp+95×sh+16384`，此兼容路径保持原有对齐约束和 V 行 stride=128。新逻辑 view 的页/行/head 属性须与描述符一致。

各可写实参不得相互重叠，也不得与其它只读输入重叠。调用方须避免同一历史页或记录行被并发流同时更新；Verify 与 Commit、KV 传输之间的顺序由模型 stream/事件保证。

## 边界行为

| 情况 | 行为 |
|---|---|
| 合法 B 下 `C=0` | 先完成静态参数检查，再由 Python 返回 `zeros_like(g2)`；所有状态和记录不变。前缀仍须满足 T=0 的调用方契约。 |
| 非空调用但 `T=0` | 设备跳过所有请求的计算，整个输出置零，状态与记录不变。 |
| `L_b=0` | 跳过该请求的历史、checkpoint 和记录访问；其它请求正常执行。 |
| `state_indices[b]=0` | 对该请求 token 区间输出零；页 0、记录行和历史保持不变。 |
| `T<C` | `[T:C]` 全部输出零；不得读取该区间的投影来参与高风险运算。 |
| 短窗 | 只写 `0…L_b-1` 的记录位置；剩余步及 `key_gate[...,128:]` 保持原内容。历史只覆盖前 `2+L_b` 行。 |
| Q/K 零范数 | 归一化结果为零，不通过除零产生 NaN。 |
| 非法 shape/dtype/device/stride/属性 | 包装层或 Host 在启动前报错；不隐式降精度或静默转入另一种算子语义。 |
| 非法设备元数据 | 负页、越界页、非单调前缀、超容量前缀或重叠活动页不属于合法输入。调用方保证，Host 不为检查数值逐次拷回 CPU；设备防护不能被当作支持契约。 |
| NaN、±Inf、溢出域 | 精度验收针对模型的有限输入域，并要求 FP32 关键中间计算不溢出。不约定非有限值的传播、饱和或替换结果；Host 不扫描张量数值。合法测试域中新出现 NaN/Inf 必须判失败，不能被总体匹配比例掩盖。 |

图回放时允许改变设备上的前缀、页号、上一轮接受数和投影内容；shape、dtype、stride、容量与被捕获地址按图要求保持有效。元数据变化不得依赖 Host `.item()` 或 CPU 分支。输出尾零、空页和短窗行为在 eager 与 graph 中一致。

## 每个参数的设计依据

| 参数组 | 设计依据 |
|---|---|
| `qkv/g1/beta/g2` | 直接接收 TP8 交换后的模型投影，保留模型 BF16 边界和完整 head 顺序；g1 控制 key 列衰减，g2 控制 value 输出，不能混用。 |
| `conv_taps/a_log/dt_bias/norm_weight` | 保留每层固定参数；taps 的转置/转换和 gamma 的 FP32 缓存放在权重加载阶段，避免逐步重排。 |
| `checkpoint` | 从已接受前缀开始验证；BF16 对齐 A3，FP32 保留 #1449 与模型原状态精度。采样前不能把候选状态提交回页池。 |
| `conv_history/conv_num_accepted` | 保留上一窗口的原始 QKV，用上一轮接受计数选择三行历史，再保存本轮供下一次使用。 |
| `query_start_loc/state_indices` | 将 token 区间、请求顺序和长期状态页号解耦；支持变长窗口及同容量图回放。 |
| `correction` | Commit 复用已经计算好的 FP32 u，不重做 value 预测，也不再乘一次 beta。 |
| `key_gate/decay_cache/normalized_key_cache` | 沿用模型记录布局；raw K 保持兼容，Commit 直接读取两份 BF16 派生缓存。两份派生缓存必传。 |
| `gated/C` | 保持图与通信容量，使模型能够继续展平、O 投影及通信；T 只控制有效计算，不改变返回 shape。 |
| 原生 P 与四个 stride | 恢复页池的物理寻址，结合真实描述符支持外层非连续布局，避免以连续副本破坏原地更新语义。 |

## 数值语义

以下固定一个请求、一个 head。对 X∈{Q,K,V}，用所选三行旧历史与当前原始投影构成窗口，四抽头在 FP32 累加，SiLU 后舍入为 BF16。令 `unit(x)=x/||x||₂`，零向量取零；`q=unit(Q)/sqrt(128)`、`k=unit(K)`、`v=FP32(V)`。以输入 checkpoint 升为 FP32 的值初始化窗口内逻辑状态 H，每步执行：

```text
d       = exp(lower_bound * sigmoid(exp(a_log) * (FP32(g1) + dt_bias)))
M       = H * d[None, :]
u       = sigmoid(FP32(beta)) * (v - M @ k)
H       = M + u[:, None] * k[None, :]
y       = BF16(H @ q)
gated   = BF16(FP32(y) * rsqrt(mean(FP32(y)**2) + norm_eps)
               * FP32(norm_weight) * sigmoid(FP32(g2)))
```

`correction` 保存 FP32 u；`decay_cache` 和 `normalized_key_cache` 分别保存 BF16(d)、BF16(k)。**窗内递推使用 FP32 d/k，不把写出的 BF16 记录再读回来计算 Verify。** BF16 checkpoint 只在窗口入口升精度，窗内不逐 token 舍入状态；FP32 checkpoint 全程保持其初值精度。模型 Commit 仍按其现有规则消费 BF16 记录并写回 checkpoint。

实现可将逐 token 状态更新改写为短窗探针矩阵乘与三角前代，但必须保留卷积输出、门前读出、最终 gated 的 BF16 舍入点；不要求不同累加次序逐位一致。正确性使用独立逐 token CPU 标杆；精度阈值在标杆阶段依据模型域和参考结果校准并固定，不使用旧全融合入口的阈值直接代替新契约验收。

## 主 case

本轮用户确认 H=96、B=1–16；每个 Batch 对 FP32/BF16 checkpoint 均单独验收，性能输入 C=6B、L=6。

**来源：用户提供并明确指定。** 128K 上下文，单卡本地 Batch 1–16，优先 B1/B12/B16，MTP5；Decoder DP64、EP64、KDA QKV/O local TP8。用户已确认 checkpoint 同时支持 BF16/FP32，并指定以模型 Triton 路径为性能基线、至少达到 2×。

| 必测项 | B | 每请求 L | T / C | checkpoint | 核心激活 |
|---|---:|---:|---:|---|---|
| 优先 B1 | 1 | 6 | 6 | FP32 / BF16 | BF16；N=96，D=128 |
| 优先 B12 | 12 | 6 | 72 | FP32 / BF16 | 同上 |
| 优先 B16 | 16 | 6 | 96 | FP32 / BF16 | 同上 |
| 全范围 | 1–16 每个整数 | 6 | 6B | FP32 / BF16 | 同上 |

测试输入由独立 fixture 生成，seed=5311，性能场景 P=B+2、R=B+1，采用紧凑 SD 历史和 [V,K] checkpoint；
页号来自 stride=2 的一维视图，完整计时包含必要的连续化。功能测试另覆盖 C192、非零 storage offset、
padded 页/行/head stride、短窗、空页和 C=0。两侧使用相同 fixture；没有采集或运行完整模型权重。
128K 是原部署背景中的历史长度，不是此次 Verify 的 token 数，也不增加公开长度参数。
DP/EP 与 local TP 是不同并行组，不能相乘推算总卡数。算子收齐 96 个 head 后才调用，不能按投影分片缩小接口。

**性能门槛：每个必测项同卡、同 dtype、同输入布局下，原模型等价整段 P50 / 新入口完整调用 P50 ≥ 2.00。** 默认将两个状态 dtype 都纳入该门槛；不能用 B=16 的收益抵消 B=1 未达标，也不能用较低精度替换原路径状态。新入口必须完成全部输出、历史和记录写入。原模型“Triton 基线”在本任务中特指现有模型计算链：AscendC 卷积 + Triton RecoverSSM Verify + Triton gated RMSNorm，以及为得到相同 C 行输出所需的准备/拼回；两侧都排除输入/O 投影与其通信。详细测量口径和证据要求见配套方案。

## 模型接入与兼容性

本 PR 附带固定模型版本的适配补丁，将 A5 普通 PD 分支改为投影完成后的调用，选择条件包含：A5、RecoverSSM 已开启、FLA Verify 后端、纯 speculative Decode、MTP5、完整 96 head、1≤B≤16、兼容 dtype/stride；保留模型 TP1/PCP1 与 KDA local TP8 配置的适用性检查，以及既有 LoRA/并行约束。混有 prefill、普通 decode 或不兼容布局时沿用模型原路径，不静默丢弃其它子批。

模型保持 KV connector 的等待、开始/完成通知和保存顺序，调用新入口后执行：

```python
output = self.o_proj(gated.flatten(1))[0][:local_num_tokens]
```

`self.o_proj` 由模型现有配置选择 local TP8 计算及通信；不能在融合算子里重复计算或归约。采样与 Commit 沿用现有 Triton 代码。

| #1449 原接口 | 本次调整 |
|---|---|
| 从 hidden 和投影权重进入，输出 hidden 维结果 | 新普通 PD 入口从 qkv/g1/beta/g2 进入，返回 gated。 |
| 包含输入、两路门的升维和输出投影 | 投影留在模型，适配 QKV/O local TP8。 |
| 支持 pending、record_rows、可选派生记录等组合 | 新入口固定普通 Verify，无延迟提交、无记录行重映射，两份派生缓存必传。 |
| 原 RecoverSsm / V2 / Prepared ABI | 保留原符号和行为；新入口独立导出，不修改旧 ABI 的实参含义。 |
| 旧全融合性能与验收结果 | 作为历史实现证据保存；不作为新融合边界的精度或 2× 性能验收结果。 |

## 参考资料

- A3 的 17 张量调用形式、用户提供的 A3 profiling 与模型计算流对照、用户提供的 A3 Cube/Vector 流水与公式。
- [#1449 原接口](fla-pr1449/fla/ops/ascendc/kda/glm_kda_recover_ssm/docs/api.md)及[原设计](fla-pr1449/fla/ops/ascendc/kda/glm_kda_recover_ssm/docs/design.md)。
- [模型 Triton Verify/Commit 固定版本](https://github.com/vllm-project/vllm-ascend/blob/18e64988e64822efdbaa2fb8eec531ac1632e38f/vllm_ascend/ops/triton/kda/recoverssm.py)、[模型 KDA 路由](https://github.com/vllm-project/vllm-ascend/blob/18e64988e64822efdbaa2fb8eec531ac1632e38f/vllm_ascend/models/glm5next/kda.py)。该版本为前序分析已核对的 main 快照，性能运行时还须绑定实际 checkout SHA。
- [CATLASS 接口确认工作流](https://gitcode.com/cann/cannbot-skills/blob/master/ops/catlass-op-interface/SKILL.md)，本次读取 blob `35baa759a8ce89e5766660d1197631d4abfa81af`。
