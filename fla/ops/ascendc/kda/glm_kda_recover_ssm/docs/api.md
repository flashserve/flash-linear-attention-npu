# GlmKdaRecoverSsm · Ascend 950 算子接口

该算子处理一层 GLM-5.3-Flash 的投机验证，从 BF16 `hidden_states[T,H]` 的输入投影到本 TP rank 的 BF16 输出投影 `out[T,H]`。整层以 vLLM #66551 为基础，A5 Verify 记录对齐 vLLM-Ascend #22516 的合入版本 `1db05aa`。[A5 记录读写](https://github.com/vllm-project/vllm-ascend/blob/1db05aa0fa7a17bcca953f2aaea28b39d17e169c/vllm_ascend/ops/triton/kda/recoverssm.py#L250-L280) · [GLM forward](https://github.com/gcanlin/vllm/blob/a0290b7bd6453923005b46b09d67d1dc099a9eb9/vllm/models/glm5next/common/kda.py#L647-L694)

## 计算范围

合并输入投影 → Q/K/V 因果卷积与 SiLU、两路低秩投影的第二级 → 逐 token KDA 递推并写 Verify 记录 → 按 head 做 sigmoid 门控 RMSNorm → 输出投影。递推沿用上游 Q/K 的 L2 归一化、Q 的 `D^-0.5` 缩放、sigmoid(β) 和有界衰减。投影级间、卷积输出、递推结果进 RMSNorm 及 gated 结果进输出投影处保留模型的 BF16 精度边界。采样与 TP 通信由模型负责。

## ACLNN 签名

A5 派生记录使用 V2 两段式调用。原 ACLNN 符号继续支持原始记录。带 Optional 后缀的张量允许传空指针。大写形状符号仅用于文档，不另设标量入参。

```c
aclnnStatus aclnnGlmKdaRecoverSsmV2GetWorkspaceSize(
    const aclTensor *hiddenStates,
    const aclTensor *inProjWeight,
    const aclTensor *decayBWeight,
    const aclTensor *outputGateBWeight,
    const aclTensor *convWeight,
    const aclTensor *aLog,
    const aclTensor *dtBias,
    const aclTensor *normWeight,
    const aclTensor *outProjWeight,
    aclTensor *convState,
    aclTensor *checkpointState,
    aclTensor *correction,
    aclTensor *keyGate,
    const aclTensor *queryStartLoc,
    const aclTensor *stateIndices,
    const aclTensor *convNumAcceptedOptional,
    const aclTensor *recordRowsOptional,
    const aclTensor *pendingOptional,
    double lowerBound,
    double normEps,
    aclTensor *decayCacheOptional,
    aclTensor *normalizedKeyCacheOptional,
    bool storeRawGate,
    aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnGlmKdaRecoverSsmV2(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

### 激活、每层权重和输出

`T` 为 Verify 子批的 token 总数，`H` 为隐藏维，`N` 为本 TP rank 的 head 数，`D=128`，`P=N×D`。以下为逻辑 ND 形状。按上游 GLM KDA 的 BF16 投影接入。

| 参数 | dtype 和 shape | 直接对应的模型数据 |
|---|---|---|
| hiddenStates / out | BF16 [T,H] | 传入本层输入；out 写本 rank 的输出投影结果 |
| inProjWeight | BF16 [3P+N+2D,H] | `in_proj_qkvbfg_a.weight`，按 Q、K、V、β、f_a、g_a 排列，宽度为 P、P、P、N、D、D。TP 下 f_a、g_a 各保留完整 D |
| decayBWeight | BF16 [P,D] | `f_b_proj.weight`，f_a 乘这份权重得到衰减用的 raw_g |
| outputGateBWeight | BF16 [P,D] | `g_b_proj.weight`，g_a 乘这份权重得到输出门控 g2 |
| convWeight | FP32 [3P,1,4] | 模型原始 `conv1d.weight`，Q/K/V 分通道四抽头，无 bias |
| aLog / dtBias | FP32 [N] / [P] | 模型的 `A_log[1,1,N,1]` 可直接传零拷贝视图；dt_bias 保持模型布局 |
| normWeight / outProjWeight | BF16 或 FP32 [D] / BF16 [H,P] | `o_norm.weight` 按原值以 FP32 运算；`o_proj.weight` 为本 rank 切片 |
| lowerBound / normEps | 标量 | 直接取 `kda_lower_bound` 和 `o_norm.eps` |

例如本 rank 有 64 个 head、H=4096 时，P=8192。合并输入权重为 [24896,4096]，两份 B 权重各为 [8192,128]，输出投影权重为 [4096,8192]。[上游参数定义](https://github.com/gcanlin/vllm/blob/a0290b7bd6453923005b46b09d67d1dc099a9eb9/vllm/models/glm5next/common/kda.py#L259-L350) · [卷积参数](https://github.com/gcanlin/vllm/blob/a0290b7bd6453923005b46b09d67d1dc099a9eb9/vllm/models/glm5next/common/kda.py#L179-L196)

### 跨调用状态、记录和本轮索引

`B` 为 Verify 请求数，`Q=1+num_spec` 为记录窗口容量，`R` 为每层记录行容量，`M` 为物理状态页数。调用方预分配下表缓冲区。索引和计数均在设备上。

| 参数 | dtype 和 shape | 读写 |
|---|---|---|
| convState | GLM 标准 BF16，逻辑 [M,3P,L] | 读写卷积历史。按实际 stride 接通道优先和时间优先两种上游布局，L 覆盖历史与验证窗口，四抽头时至少 Q+2 |
| checkpointState | FP32 或 BF16 [M,N,D,D] | 最后两维为 V 行、K 列。普通 Verify 只读；延迟模式仅将上一轮已经接受的前缀写回 FP32 checkpoint |
| correction | FP32 [R,N,Q,D] | 本轮原地写修正量 u，已乘 sigmoid(β)。延迟模式先读上轮接受部分 |
| keyGate | BF16 [R,N,Q,2D] | 前 D 始终写卷积与 SiLU 后的原始 K。有 decayCache 且关闭 storeRawGate 时，后 D 保持原值，其余情况写 raw_g |
| decayCache / normalizedKeyCache | 各为连续 BF16 [R,N,Q,D] | 由调用方按层分配，使用与 correction 相同的记录行。分别存 FP32 算出的 `exp(gate)` 和归一化 K，各在写回时舍入一次。normalizedKeyCache 依赖 decayCache |
| queryStartLoc | INT32 [B+1] | 当前 Verify 子批的 token 前缀。普通路径每条按实际长度执行，延迟路径对齐上游等长窗口 |
| stateIndices | INT32 [B] | checkpoint 与卷积页号。接收 `spec_state_indices_tensor[:B,0]` 的带 stride 视图 |
| convNumAcceptedOptional | INT32 [B] | 普通 Verify 传模型交给本轮卷积的计数。延迟入口由 pending 推导历史偏移，该参数可省 |
| recordRowsOptional | INT32 [B] | 普通模式默认按当前 Verify 子批行 b 写记录，显式给出时按映射写。延迟模式必传稳定的请求槽。无效行不能破坏其它请求 |
| pendingOptional | INT32 [R] | 每个请求槽上一轮已接受、尚未折入 checkpoint 的 token 数。所有层共读，单层不清零 |

D=128 时，correction 和 keyGate 合计每层每 head、每个 token 槽 1024 B。启用两块派生缓存后额外占 512 B，共 1536 B。实际分配按 R×N×Q 计，另计对齐与可能的 padding 行。workspace 单独由 GetWorkspaceSize 根据实现计算。[普通 Verify 输入和记录行](https://github.com/gcanlin/vllm/blob/a0290b7bd6453923005b46b09d67d1dc099a9eb9/vllm/models/kimi_k3/nvidia/ops/recoverssm.py#L667-L746) · [延迟记录和 checkpoint](https://github.com/gcanlin/vllm/blob/a0290b7bd6453923005b46b09d67d1dc099a9eb9/vllm/models/glm5next/nvidia/recoverssm/deferred/verify.py#L104-L146)

## 一个入口如何接两种 Verify

| 设备调用 | 本次负责的写入 | 采样后由运行时负责 |
|---|---|---|
| 普通 Verify，pendingOptional 传空 | 从已提交的 checkpoint 逐 token 验证。写 out、卷积窗口及启用的 Verify 记录。checkpoint 内容保持原值 | 按本轮实际接受数执行原 Commit，更新接受态和卷积历史。已有延迟记录时，切回普通路径前由运行时统一 flush |
| 延迟 Verify，传 recordRowsOptional 和 pendingOptional | 先按记录槽读旧记录，将上轮接受前缀折入 checkpoint，选取对应卷积历史，再验证本轮并写新记录。pending 为 0 时无上轮状态要折入 | 普通请求登记本轮 pending；前缀缓存边界按上游计划即时提交。请求槽的重用和清零归运行时 |

PyTorch 包装应声明 convState、checkpointState、correction、keyGate、启用的两块派生记录和 out 的可能写入，普通模式额外约定 checkpoint 字节保持不变。模型的普通 Triton 路径只需第一行。延迟路径按 PR 的有效条件选择，如 FP32 checkpoint、等长 Q=2–8；不使用上游 GPU 专属的 chunk 计算作为 Ascend 的数值实现。无效状态页遵循上游占位语义。[上游状态恢复](https://github.com/gcanlin/vllm/blob/a0290b7bd6453923005b46b09d67d1dc099a9eb9/vllm/models/glm5next/nvidia/recoverssm/deferred/fused.py#L3-L30) · [运行时 Commit 与 flush](https://github.com/gcanlin/vllm/blob/a0290b7bd6453923005b46b09d67d1dc099a9eb9/vllm/models/kimi_k3/nvidia/ops/recoverssm.py#L978-L1009)

## 普通 Verify 的显式权重准备入口

原 `aclnnGlmKdaRecoverSsm`、`aclnnGlmKdaRecoverSsmV2` 和
`npu_glm_kda_recover_ssm` 继续接收二维 ND 权重。新增
`aclnnGlmKdaRecoverSsmPreparedV2GetWorkspaceSize` / `aclnnGlmKdaRecoverSsmPreparedV2`
及 `npu_glm_kda_recover_ssm_prepared`，供调用方显式准备 Wi/Wo 后使用。
PreparedV2 与 V2 的参数顺序、两段式返回和七项输出语义相同，仅两份投影权重采用下述布局；
Python Prepared 包装的 `store_raw_gate` 默认值为 `False`。它仍执行普通非延迟 Verify。

当前 Prepared 支持 Ascend 950 的 32 Cube 配置，B=1～5、T=6B、H=4096、N=64、D=128、Q=6；
checkpoint、卷积权重和 RMSNorm 权重为 FP32，其余 dtype 沿用上表。
`pending`、`record_rows` 必须为空，`conv_num_accepted` 和两块派生缓存必须非空，
`store_raw_gate=False`。普通 ND 入口的主形状优化覆盖 B=1～50，其它原有合法组合继续按原路径处理。
Prepared 入口不会根据形状自动转换权重或回退到 ND；不满足其契约时返回参数错误。

对逻辑权重 `W[Nout,K]`，布局版本 1 定义为
`packed[k//16,n//16,n%16,k%16] = W[n,k]`，四个轴依次为 K1、N1、N0、K0：

| 权重 | BF16 shape | 连续 stride（元素） |
|---|---|---|
| Wi | [256,1556,16,16] | [398336,256,16,1] |
| Wo | [512,256,16,16] | [65536,256,16,1] |

四维张量以 **物理 FORMAT_ND（2）** 保存显式分块数据，不能再叠加框架私有格式转换。
有效数据地址至少按 32 B 对齐。两份权重须位于调用设备，实际存储大小须覆盖上述连续张量。
该操作只重排 BF16 位，不改变权重数值，也不改变 FP32 卷积或 RMSNorm 权重。
基础必需张量及 `workspaceSize` / `executor` 为空时返回 `ACLNN_ERR_PARAM_NULLPTR`；
缺少派生缓存、布局、dtype 或支持条件不符时返回 `ACLNN_ERR_PARAM_INVALID`。
设备索引的合法性和独立状态页约束仍由调用方保证。

```python
from fla_npu.ops.ascendc import npu_glm_kda_recover_ssm_prepared
from fla_npu.ops.ascendc.glm_prepared import prepare_glm_kda_weights

# 模型加载或权重重载时执行，位于图捕获和逐次推理计时之外。
wi_prepared, wo_prepared = prepare_glm_kda_weights(wi_nd, wo_nd)
out = npu_glm_kda_recover_ssm_prepared(
    hidden_states, wi_prepared, f_b_proj_weight, g_b_proj_weight,
    conv1d_weight, a_log, dt_bias, o_norm_weight, wo_prepared,
    conv_state, checkpoint, correction, key_gate, query_start_loc, state_indices,
    conv_num_accepted=conv_num_accepted, lower_bound=lower_bound, norm_eps=norm_eps,
    decay_cache=decay_cache, normalized_key_cache=normalized_key_cache,
    store_raw_gate=False, out=rank_local_output,
)
```

准备函数要求两份输入为同设备、连续、无梯度的 BF16 主形状权重，返回独立分配。
支持 CPU 准备后显式传到设备，也支持直接在 NPU 准备；后者确保输出物理格式为 ND。
在其它 stream 使用时，由调用方建立完成依赖。两份 prepared 权重由调用方持有且保持不可变，
直到所有异步调用和图重放结束。权重重载时先完成旧读者，再重新准备并重新绑定调用；
引用旧地址的图必须重新捕获。接口不按指针缓存、不检测外部写入，也不实现模型运行时的热更新管理。

保留原 ND 权重时，两份 prepared 权重额外占用 258.5 MiB（Wi 194.5 MiB、Wo 64 MiB），
属于调用方持久输入存储，不属于每次调用 workspace。准备耗时和准备期间的临时存储另计；
该入口的性能结论须与准备成本分别报告。B>5 或其它组合由调用方显式选择原 ND 入口。

## 模型接入与验收

Ascend 950 构建环境需要提供含 DirectInvoke 接口的 CANN 和带 `catlass.tla` 的 CATLASS DSL 编译器。选择 `FLA_NPU_SOC=ascend950 FLA_NPU_OPS=glm_kda_recover_ssm` 后执行仓库的 wheel 构建。DSL 只在构建时使用。下例中的张量已在目标设备，`state_indices` 可以直接传页表的第一列视图。

```python
from fla_npu.ops.ascendc import npu_glm_kda_recover_ssm

out = npu_glm_kda_recover_ssm(
    hidden_states, in_proj_qkvbfg_a_weight, f_b_proj_weight, g_b_proj_weight,
    conv1d_weight, a_log.reshape(-1), dt_bias.reshape(-1), o_norm_weight,
    o_proj_weight, conv_state, checkpoint, correction, key_gate, query_start_loc,
    state_indices, conv_num_accepted=conv_num_accepted, lower_bound=lower_bound,
    norm_eps=norm_eps, out=rank_local_output,
    decay_cache=records.decay_cache, normalized_key_cache=records.normalized_key_cache,
    store_raw_gate=records.decay_cache is None,
)
```

当本次 Commit 计划的所有层均有 decay 缓存时，调用方可传 `store_raw_gate=False`。按层持有两块缓存，每层新增 `4 × R × N × Q × D` 字节，单次调用的用户 workspace 增量为 0。Verify 本轮递推使用 FP32 中间值。下一轮 Commit 从接受前缀读取 BF16 记录，提升至 FP32 后更新 checkpoint。切换记录格式前先提交仍待处理的旧记录，新一轮 Verify 开始填充新格式。仅传 decay 缓存时，Commit 从原始 K 计算归一化 K。A5 派生记录路径按 #22516 对 Q/K 使用 L2 范数，平方和为零时分母取 1。旧入口沿用原标杆的 `sum_sq + 1e-6`。

延迟 Verify 将上述关键字 `conv_num_accepted` 替换为 `record_rows=stable_request_slots, pending=pending_accepted_counts`。同一请求在两轮之间可换 batch 位置，`stable_request_slots` 必须仍指向它上轮写入的记录。函数返回本 rank 的输出，并原地更新对应状态。

在纯 Verify 批次，模型在整层输入投影前调用此算子，之后仅执行原输出投影对应的 TP 通信。TP=1 时 out 就是该层结果。混有 prefill 的批次由模型分流；首版可沿用整批原路径，避免已执行共享投影的行再进入本算子。支持两种 Verify 调用契约并不意味着替换 prefill 或采样后的 Commit 内核。

用同权重、同 checkpoint、同输入核对整层输出、卷积历史、correction、keyGate 和启用的两块派生记录。普通模式还检查 checkpoint 字节不变，并将新记录交原 Commit 后比较下一轮输出。覆盖接受 0/1/部分/全部、Q=6/8、请求重排、状态页与记录行不同、未活动槽、前缀缓存边界和两轮延迟提交。TP 再比较本地输出投影与归约后输出；性能按包含输出投影的相同边界测量。[上游对照测试](https://github.com/gcanlin/vllm/blob/a0290b7bd6453923005b46b09d67d1dc099a9eb9/tests/models/glm5next/test_kda_recoverssm.py#L30-L51)
