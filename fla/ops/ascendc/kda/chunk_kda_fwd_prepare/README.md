# ChunkKdaFwdPrepare

[A5设计文档](docs/design.md) | [A2设计文档](docs/design_a2.md) | [API 文档](docs/api.md)

## 功能

`ChunkKdaFwdPrepare` 完成 KDA 前向中的 Q/K 归一化、gate 前缀和、chunk 内三角系统准备和
W/U 求解（Post-WU）及相关中间量的生成。它只负责 Prepare 边界，不计算 chunk 间状态递推和最终 attention 输出。

以下为稳定 Python 入口的调用示例。`scale` 为必传参数，`layout` 和 `use_exp2` 分别默认为 `"BSND"` 和 `True`。

```python
from fla_npu.ops.ascendc import chunk_kda_fwd_prepare

outputs = chunk_kda_fwd_prepare(
    q,
    k,
    v,
    g,
    beta,
    scale=1.0,
    layout="BSND",
    chunk_size=64,
    epsilon=1e-6,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    lower_bound=-5.0,
    use_exp2=True,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    chunk_indices=None,
    backward_mode="save",
)
```

该入口经 Stable-ABI 适配层调用 `aclnnChunkKdaFwdPrepare`，不注册 legacy `torch.ops.npu` 接口。

`backward_mode` 决定 7 个可选输出槽位的分配与写回，6 个正向必需输出始终导出。各档位
见[输出保留策略](#输出保留策略)。默认值 `"save"` 导出全部 13 项，未选中的槽位在 Python 返回
`None`，在 L2 层传 `nullptr`。

`ND`、`NCHW`、`NCL`、`NHWC` 等非私有格式均可传入。L2 会将非连续输入转为连续张量。
输出由 kernel 直接写入，必须连续。

## 支持范围

| 产品 | `--soc` | 平台档位 | head 并行铺排 |
| --- | --- | --- | --- |
| A2 | `ascend910b` | Arch22（DAV_2201） | 4 head / AIC，双 AIV 各 2 head |
| A3 | `ascend910_93` | Arch22（DAV_2201） | 4 head / AIC，双 AIV 各 2 head |
| A5 | `ascend950` | Arch35（DAV_3510） | 4 head / AIC，双 AIV 各 2 head，4 个 workspace 槽 |
| A6 | `ascend960dt` | Arch92（DAV_9201，`__NPU_ARCH__=9201`） | 3 head / AIC，单 AIV 搬 3 head，3 个 workspace 槽 |

`q/k/v` 固定 BF16，K/V 维固定 128，`chunk_size` 固定 64；不支持的 SoC 在
tiling 阶段直接返回失败，不会退化成其他平台档位。

## 输入输出

`q/k/v` 固定为 BF16，K/V 维固定为 128，`chunk_size` 固定为 64。`g/beta` 支持
BF16 或 FP32，`A_log` 和 `dt_bias` 为 FP32。公式中的 `a_log` 对应 Python 参数 `A_log`。

| 输入 | dense shape | 无 batch shape | 说明 |
| --- | --- | --- | --- |
| `q/k` | BNSD `[B,HK,T,128]`；BSND `[B,T,HK,128]` | NTD `[HK,T,128]`；TND `[T,HK,128]` | BF16 |
| `v` | BNSD `[B,HV,T,128]`；BSND `[B,T,HV,128]` | NTD `[HV,T,128]`；TND `[T,HV,128]` | BF16 |
| `g` | BNSD `[B,HV,T,128]`；BSND `[B,T,HV,128]` | NTD `[HV,T,128]`；TND `[T,HV,128]` | BF16/FP32，跟随 layout |
| `beta` | BNSD `[B,HV,T]`；BSND `[B,T,HV]` | NTD `[HV,T]`；TND `[T,HV]` | BF16/FP32，跟随 layout |
| `A_log` | `[HV]` | `[HV]` | 启用 kernel 内 gate 计算时必传 |
| `dt_bias` | `[HV*128]` | `[HV*128]` | 启用 kernel 内 gate 计算时可选。传入时须把 `[HV,128]` 按 head 展平为一维 |

`cu_seqlens` 和 `chunk_indices` 是可选 host int array，不是 tensor。前者 shape 为
`[sequence_count+1]`；后者若提供，扁平长度必须为 `2*total_chunks`。

## 支持范围

A2 实现的合同范围为：

- `q/k/v` 为 BF16，`K=V=128`，`chunk_size=64`；
- `g` 和 `beta` 各自支持 BF16/FP32，四种组合独立选择正确的输入加载；其余 dtype 由 host 拒绝；
- 布局为 BNSD、BSND、NTD 或 TND。变长输入使用 `cu_seqlens`，rank-4 变长容器要求 `B=1`；
- GVA 要求 `0 < HK <= HV` 且 `HV % HK == 0`；
- A2 支持 `use_exp2=false/true`，按原接口选择自然对数域或 log2 域；A5 保留原 arch35 入口和原有属性合同；
- `backward_mode` 为 `none`、`forward`、`recompute` 或 `save`，13 个输出槽位及其返回顺序不变。

不在上述范围内的组合必须在 host 侧返回参数错误，不会静默落入 A2 流水。A2 的通用 key 由
`normMode × gateMode` 组成六个实际实例；beta 模式、输出模式和 Exp2 通过本次调用内不可变的 tiling
字段传入。四个 dtype 对象各包含相同六个 key，不增加数学模式的笛卡尔积。
实现位于 `op_kernel/arch22/`；A2 只有统一 BF16 resident relay，不再保留 Target/GeneralVec 或 FP32 relay 分支。
关闭的公开输出不能作为 scratch。完整数学、平台和工具验收以对应的独立报告为准。

## 已知限制

本次优化的设备验收范围为 A2；A3 需要独立编译和设备 smoke 验证。GVA 的 `chunk_size=32` 不在支持范围内。
Issue 672 针对 `chunk_kda_bwd_prepare`，本算子是前向 Prepare，不能用本 README 或本 PR 声称关闭该 issue。

`B/T/HK/HV` 必须为正数且可由 `uint32_t` 表示；GVA 要求 `0 < HK <= HV` 且
`HV % HK == 0`。所有输出固定为 head-major：

`layout` 同时描述 q/k/v/g/beta。仅 BSND/TND 的跨 head DMA 要求
`(HK-1)*128*2`、`(HV-1)*128*2`、`(HV-1)*128*sizeof(g)` 和
`(HV-1)*sizeof(beta)` 不超过 `UINT32_MAX`；BNSD/NTD 按 head 连续读取。
不根据 shape 猜测或自动切换布局语义，也不增加整张输入的布局转置。

| 输出 | dense shape | 无 batch shape | dtype |
| --- | --- | --- | --- |
| `gk` | `[B,HV,T,128]` | `[HV,T,128]` | FP32 |
| `Aqk/Akk` | `[B,HV,T,64]` | `[HV,T,64]` | BF16 |
| `w/u/qg/kg/qg_scaled` | `[B,HV,T,128]` | `[HV,T,128]` | BF16 |
| `q_hat/k_hat` | `[B,HK,T,128]` | `[HK,T,128]` | BF16 |
| `q_rstd/k_rstd` | `[B,HK,T]` | `[HK,T]` | FP32 |
| `beta_eff` | `[B,HV,T]` | `[HV,T]` | FP32 |

返回顺序固定为 13 个槽位。未按当前档位保留的槽位返回 `None`。

```text
gk, Aqk, Akk, w, u, qg, kg, qg_scaled,
q_hat, k_hat, q_rstd, k_rstd, beta_eff
```

算子 IR 和 kernel ABI 中这 13 个输出全部声明为 `REQUIRED`，因此输出编号以及 workspace、
tiling 参数位置固定。L2 接口允许未保留的可选输出传 `nullptr`。L0 在交给 launcher
前为这些槽位补充不会被 kernel 写入的 descriptor，保留后续参数位置。

下表列出各项数据的消费方。同一输出可同时用于正向和反向。

| 类别 | 数据 | 消费方 |
| --- | --- | --- |
| 后续正向使用 | `gk/w/u/kg`；`Aqk/qg_scaled` | FwdH；Finalize |
| 反向使用或保存 | `q_hat/k_hat/q_rstd/k_rstd/beta_eff/Aqk/Akk/gk/w/qg/kg` | KDA backward 或重计算策略 |
| 后续算子的可选状态结果 | `h/final_state` | 由 FwdH 产生，不属于 Prepare 的 13 个输出 |

`qg_scaled` 用于正向 Finalize，`u` 用于 FwdH。`Akk` 和 `qg` 可供反向使用，其正向消费
在 Prepare 内完成。`gk/Aqk/w/u/kg/qg_scaled` 在所有档位中均为正向必需输出。

### 输出保留策略

`backward_mode` 支持以下四档，控制可选输出槽位的分配和 GM 写回。

| `backward_mode` | 场景 | 13 个返回槽位中非空的数据 |
| --- | --- | --- |
| `"none"` | 完全不需要反向 | `gk/Aqk/w/u/kg/qg_scaled` |
| `"forward"` | 需要额外导出 `Akk` 的前向调用 | `none` 的六项 + `Akk` |
| `"recompute"` | 有反向，允许重计算 chunk-local 中间量 | `none` 的六项 + `Akk/q_hat/k_hat/q_rstd/k_rstd/beta_eff` |
| `"save"` | 有反向，不重计算 | 全部 13 项；相对 `recompute` 额外保存 `qg` |

各档采用相同的前向数学计算、UB、L1 和 workspace 布局及跨核同步协议。`Akk` 和 `qg`
仍按算子内部的计算和 BF16 舍入规则使用。A2/A3 通过调用时确定的 tiling `outputMode`
选择档位，A5 通过编译期策略控制可选输出写回。临时数据使用内部缓冲区。

完整 forward 的 `output_final_state` 与 `return_intermediate_states` 是和
`backward_mode` 正交的用户输出开关，只控制 `final_state/h`。这两个数据由 FwdH/完整
forward 产生，不属于 Prepare 的 13 个输出，也不会进入 Prepare 的 tiling 或 kernel 分支。

## 模式

- `use_qk_l2norm_in_kernel=false`：`q_hat=q`、`k_hat=k`，有效 token 的 rstd 为 1。
- `use_gate_in_kernel=false`：`g` 是自然对数域的单 token gate step；算子仍执行 cumsum。
- `use_gate_in_kernel=true`：由 `g + dt_bias` 和 `a_log` 计算 Softplus 或 SafeSigmoid gate。
- `use_beta_sigmoid_in_kernel=false`：`beta_eff=fp32(beta)`。
- `use_beta_sigmoid_in_kernel=true`：`beta_eff=sigmoid(beta)`；启用
  `allow_neg_eigval` 时为 `2*sigmoid(beta)`。
- `use_exp2=false/true`：分别在自然对数域或 log2 域保存累计 gate，数学语义等价。

`safe_gate=true` 只允许和 `use_gate_in_kernel=true` 一起使用，此时 `lower_bound` 必须位于
`[-5,0)`。`allow_neg_eigval=true` 必须同时启用 `use_beta_sigmoid_in_kernel`。

## 变长序列

`cu_seqlens` 是 host int array，必须从 0 开始、以总 token 数结束并单调不减。
`chunk_indices` 若提供，必须严格等于按 `chunk_size=64` 生成的
sequence-major `(sequence_id, local_chunk_id)` 序列。rank-4 变长容器要求 `B=1`。

## 实现

各平台共用公开接口，内部调度分别实现。

A2/A3 的每个 AIC 工作组一轮最多处理 4 个 value head，分两轮 pair 调度。AIV0 依次处理
组内 head 0、2，AIV1 依次处理 1、3。两条 lane 映射到不同 Q/K head 时分别准备 Q/K，
尾部不足一对时，空闲 lane 仍参与同步。
六个 Norm/Gate key 共用 BF16 resident relay、W/U inverse 复用、paired L0 和两代 GM workspace。
普通/GVA、四布局及变长尾块使用同一计算流水。具体资源和事件见 [A2 设计](docs/design_a2.md)。

A5 保留原有 MIX AIC/AIV 八阶段流水及 [A5 设计](docs/design.md)：

```text
V0 -> V1 -> C2 -> V3 -> C4 -> C5 -> V6 -> C7
```

A5 优先按 chunk 分核，chunk 数不足时按共享同一 Q/K head 的完整 GVA value-head 组切分，
每组包含 `HV/HK` 个 value head。C2 按四个 16 行 query band 生成因果 score。`S=4` 表示
band 的数量，每个 band 取有效行范围的中点作为参考行。A5 用 Mutex 同步各 pipe 对静态本地
缓冲区的访问。A2/A3 和 A5 均通过跨核 ready/free 握手，在消费方释放槽位后复用。

生产实现位于 `op_kernel/`。

## 验证记录

原布局合同的源码 `d83844f2f597b1690e363b121254849711f4a652` 通过原生双标杆
32/32 模型、416/416 输出和 200/200 通用用例、2096/2096 输出。
随后 `39e32e6b754af9ee6e45f3da659b9c0f61eb6894` 撤回共享 Host 的无关诊断重构；
四个 device 对象重新编译后与前者逐位一致，该新包的六 key、四布局及直接 Host 拒绝检查通过。
更大范围的新包复测仍按实际包身份记录。
当前 Precomputed 两个 key 在 UB 内完成64阶 FP32 求逆，再统一交接 BF16 完整逆；
该精度修复后的新包重新验收，不能继承前述源码的通过标签。

32 模型和 20 个同规模组合已完成同输入 ABBA；warmup5/repeat50/3groups，Task 与 Event 分列。
相对布局恢复前候选，Task 分别变化 −0.36%～−0.05% 和 −0.50%～+0.30%；
这不代表此前 Precomputed 精度修复的成本已消除。哈希匹配的 A5 对比中，30/32 模型达到
A5/A2≥0.5，case1/case3 分别为 0.4884/0.4937，整体性能目标尚未全部达到。

六 key DC50 通过。MSS 四工具零 ERROR；memcheck 的 56,460 条跨核 ownership WARNING
均映射至实际 Akk 内，36 个输出 redzone 探针完整。synccheck 另有 6,340 条冗余等待 WARNING；
不宣称零警告验收。逐例数据、源码/包身份及运行命令维护在
[独立 ATK 交付件](https://gitcode.com/chen-linxin4/work_tool/pull/32)，不在本 PR 重复提交测试工程。
