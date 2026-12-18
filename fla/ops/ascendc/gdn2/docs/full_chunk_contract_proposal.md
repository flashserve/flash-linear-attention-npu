# GDN2 Chunk 前向功能接口确认稿

开发基点为 `gdn2-forward-a3-opt` 的 `826e48f3bd2a8c09df5e6f98a94926a13263d9f0`。对照验收材料 `GDN2支持功能清单.csv` 的 29 项及固定版本 FLA `59413e6ff8d1a5065ba678c39573d839f02498b1` 的 [Chunk 接口](https://github.com/fla-org/flash-linear-attention/blob/59413e6ff8d1a5065ba678c39573d839f02498b1/fla/ops/gdn2/chunk.py)和 [GDN2 测试](https://github.com/fla-org/flash-linear-attention/blob/59413e6ff8d1a5065ba678c39573d839f02498b1/tests/ops/test_gdn2.py)。当前产品接口见 [api.md](api.md)。本稿保留已确认的目标契约；新增功能的 A3 诊断、CT 覆盖范围和 A5 待验证项见 [validation.md](validation.md) 与 [A5_HANDOFF.md](A5_HANDOFF.md)。

使用 CANNBot Skills `c1dd98ef7f1762fc024d3b20d04a6c017d3282ff` 的 `ops-spec-gen`、`ascendc-tiling-design`、`ascendc-st-design` 方法整理规格、tiling 约束和测试因子。仓库按 [01 接口确认](../../../../../docs/agents/01-接口确认.md) → 02 标杆 → 03 设计 → 04 开发 → 05 测试推进，接口确认以后归档至 `api.md`。

## 沿用现有前向接口

使用 `fla_npu.ops.ascendc.npu_chunk_gdn2_fwd` 的现有 12 槽返回约定、四种 qkv 布局和 C++ Stable 适配。清单主要要求扩展参数取值、数学和边界行为。完整复刻 FLA 的高层调用签名及二元组或三元组返回属于另一个接口需求。此前拟新增的 `chunk_gdn2` 入口从本次方案撤下。

Python 参数差异集中在 `scale` 的默认值和可选 `cu_seqlens_cpu`。在现有入口接受 `scale=None`，按 q/k 的逻辑 K 算默认值，随后沿现有 float 参数传到 Stable。新增 `cu_seqlens_cpu=None` 作为仅关键字参数。沿 KDA 的做法，调用方提供镜像时，使用它生成同一份 Host cu 和 canonical chunk indices，沿现有 Stable schema 下传。镜像须和设备 cu 表达相同边界。核对 CPU 镜像自身的 dtype、形状和边界，设备值一致性作为调用契约，以免逐次同步读取设备值。默认仍沿用现有 `cu_seqlens`，gate 布局也沿用是否传入 `cu_seqlens` 的约定。[KDA 适配器](../../../../../torch_custom/fla_npu/fla_npu/adapters/triton_ascend_kda.py#L178)

2026-12-10 用户确认，raw safe gate 的下界默认值沿用 KDA。省略 `lower_bound` 或传 `None` 等价于显式传 `-5.0`。这是项目对清单中「必须显式传下界」的调整。

当前可同时开启 `disable_recompute` 与 `return_intermediate_states`，代表矩阵的采数脚本也使用了这一组合。按清单约束，分别用 `disable_recompute=True` 验证前向缓存导出，以及在 inference mode 用 `return_intermediate_states=True, disable_recompute=False` 验证推理导出，并覆盖非法组合报错。

## 对照清单的目标规格

| 清单序号 | 目标和验收边界 |
| --- | --- |
| 1–5 | q/k/v 和门控支持清单列出的 dtype 与混合组合，注意力输出使用 q dtype。FP32 qkv 需要保留 FP32 输入精度。K/V 分开校验，逐项覆盖 32/32、64/64、128/128、256/256、48/32、32/48、128/64、64/128、64/32、128/256。覆盖六输入 B/T/H 一致的情形，q/k/g/b 的内维为 K，v/w 的内维为 V。 |
| 6–8 | 覆盖多 batch、多 head、奇数 head、单 token、短序列、跨块和尾块。按逻辑序列独立切 chunk，大小固定为 64。scale 缺省按逻辑 K 计算，显式 0 保持 0。 |
| 9–10 | Q/K L2Norm 开关均可用，验证归一化后的前向结果。预激活 g 使用自然对数域。raw g 支持两类激活，见下。 |
| 11–14 | raw g 的 `A_log` 和 `dt_bias` 分别采用 FP32 `[H]` 与 `[H*K]`。偏置缺省等价于零。softplus 要求 A_log，bounded 模式允许省略 A_log。raw + safe 的有效下界须在 `[-5,0)`，`None` 按 KDA 取 `-5.0`。 |
| 15–16 | 验证零衰减、强衰减、混合 gate、饱和和 `-1000` reset 的有效输出及状态有限性。b 在 K 维擦除，w 在 V 维写入。 |
| 17–19 | h0 可为 None 或 FP32，None 表示零初态。ht 可选，启用时为 FP32，每条逻辑序列返回一个状态。状态末两轴在 KV/VK 间一致切换，覆盖 h0、ht 和 h。 |
| 20 | 验证 `disable_recompute` 的前向输出行为。True 导出 w/u/qg/kg/v_new/h，且导出 gk。False 时 w/u/qg/kg/v_new 为 None，h 依赖推理导出开关，预激活 g 仍导出 gk，Aqk/Akk 始终导出。开关不改变 attn_out 或 final_state 的数学语义。反向重算不属前向验收。 |
| 21–22 | 主输入梯度、状态和参数梯度，以及 dht 对梯度的贡献均属反向，不适用。 |
| 23–26 | dense 与 packed，packed 的物理 B=1。可选 CPU 边界镜像用于 Host/chunk 元数据。cu 非降，从 0 开始，末值不超过存储 token 维。重复边界的序列零 chunk，最终状态保留 h0。有效末值之后的存储不参与有效输出和状态计算。覆盖 `[0,16,64]` 和首、中、尾空段。 |
| 27 | 通过现有 h 槽导出每 chunk 更新前的状态，dtype 与 k 一致，支持 KV/VK。清单要求 inference mode 且 `disable_recompute=False`，与第 20 项缓存导出分别验证。 |
| 28–29 | 对非法 shape/dtype/K/chunk/状态/cu/互斥选项报错。以改变未来 token 的成对输入验证前缀输出因果性。前缀 loss 梯度不属前向验收。 |

raw g 的数学约定如下。令 x 为 g 加可选偏置。先确定有效下界，`safe_gate=True` 且 `lower_bound=None` 时取 `-5.0`。有效下界为 None 时采用 `-exp(A_log) * softplus(x)`。有效下界为 L 时采用 `L * sigmoid(a * x)`，其中有 A_log 时 `a=exp(A_log)`，否则 `a=1`。`safe_gate=False` 且显式传下界时仍使用 bounded 激活。safe_gate 控制安全计算路径和相应校验。

## 实现和验证边界

- K 与 V 进入不同矩阵维、地址步长、状态 shape 和 workspace 计算。现有 tiling 和两个后继算子需要一起核对。若采用内部 padding，默认 scale、归一化和有效输出仍按逻辑形状定义。
- 分开处理存储容量、有效 token 数、逻辑序列数和每条序列 chunk 数。验证空序列的 ht、非整齐边界及 poison 尾区对有效输出和状态的隔离。
- 用独立 CPU FP64 递推与固定 FLA 作前向双标杆。为极端衰减和短序列补专门值域。已留存的 27 例作旧范围回归。
- 以 dtype、K/V、状态布局、序列边界、raw gate 参数组合、缓存策略和输出开关建立测试因子。先通过小用例检查逻辑，再扩至指定矩阵。各 SoC 分别记录构建和实机证据。
