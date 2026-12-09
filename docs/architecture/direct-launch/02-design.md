# KDA / GDN `<<<>>>` 调用方式整改详细设计

> **接口先行：**先阅读 [01-interface.md：四个完整签名、默认值、返回槽位及内部 C ABI](01-interface.md)。
> 本文引用该契约，不维护第二份公开签名或支持范围表。
>
> 方案设计规则版本：`V2`，对应 [03-方案设计.md][design-rules]；参考仓内
> [operator-review skill][review-skill] 的工程样例和文档规则，按“目标 / Stage 完整详设”组织。
>
> 实现依据：`1a190a7d1f58fcc49bf41b6eba9cc03817125b29`；公开接口兼容源码基线：
> `da487f99bcdcc73a65ffb61773eb45d41d2a91c2`。本次文档补充不改变算法或阈值。
> 设备结果截至 2026-12-09，以 [validation.md 第 8 节][validation] 和
> [regression-results.json][results] 为准。四项 issue 尚未完成全部验收。

## 1. 目标

### 1.1 需求与实现边界

本次将已有 KDA/GDN 大融合公开接口接入 `<<<>>>`，保留 Python 调用形状和生产计算链。

| Issue | 公开入口 | 直接启动链 | 当前主要缺口 |
| --- | --- | --- | --- |
| [#675](https://github.com/flashserve/flash-linear-attention-npu/issues/675) | `chunk_kda_fwd` | 原融合 V1，或 Prepare → FwdH → Finalize 的 V2 | 性能、完整发布覆盖与回归 |
| [#676](https://github.com/flashserve/flash-linear-attention-npu/issues/676) | `chunk_kda_bwd` | Prepare → Dhu → Finalize；重算时先 Recompute → FwdH | HK/HV 分离、模型例 R=2、性能与回归 |
| [#677](https://github.com/flashserve/flash-linear-attention-npu/issues/677) | `chunk_gated_delta_rule_fwd` | Prepare → FwdH → FwdO | 平台选项差异、性能与完整回归 |
| [#678](https://github.com/flashserve/flash-linear-attention-npu/issues/678) | `chunk_gated_delta_rule_bwd` | Intra → FwdH → Dhu → Finalize | A5 V1 额外显存、性能与完整回归 |

调用方继续使用原函数及 `npu_` 别名；后端由进程配置
`FLA_NPU_KERNEL_LAUNCH=aclnn/direct` 选择，默认 ACLNN。不增加公开 `backend` 参数，
不新增返回槽，不修改 Stable schema 或公共 ACLNN 签名。KDA/GDN forward 分别保持
12/10 个返回槽，两个 backward 各 8 槽，详细含义见接口文档。

交付包含内部 Python 调度、CANN-only tiling 桥、由原设备入口生成的 launcher、显式实例
bundle、公开入口对照及文档。Python 仍依赖原 wheel、torch_npu 和生产 OPP；CANN-only
指新增 native 边界不链接 ATen、torch_npu C++ ABI 或 CPython，不表示 Python 包已完全
脱离原运行环境。与共享运行时的关系见 [解耦架构说明][architecture]。

### 1.2 数学边界和修改项

归一化、gate/beta 激活、chunk 内求逆、WY 变换、状态扫描和梯度规约复用原 kernel。
direct 保留路由、布局、输出模式、cast 次序和模板选择。一个公开大融合调用可以提交多个
物理 kernel；本次沿用已有融合边界，不为只保留一次 `<<<>>>` 另造计算方案。

本分支还包含 GDN 数学修复：FwdO 和 A2 backward Finalize 中，合法因果位置的正 gate
差值不能截成 0；无效位置在指数运算前安全化、之后清零。它与启动迁移分开验证：
两后端使用同一修复版本做迁移对照，独立 CPU/ATK 继续保留。ACLNN/direct 相等只能
证明两条提交路径一致，不能单独证明共同公式正确。

### 1.3 模型 case、目标和测量口径

模型范围来自四项 issue。本轮把“变长、平均序列 1K”具体化为 64 条长度 1024 的序列，
保留完整边界；不能用一条长度 65536 的序列替代。

| Case | 固定测试参数 | 平台 / 对比基线 | 目标 |
| --- | --- | --- | --- |
| F1 | B=1、HK=16、HV=32、T=11264、K=V=128、C=64，定长 | A2 / DAV_2201、A5 / DAV_3510；同环境原 ACLNN 公开入口 | 输出一致、性能不劣化、额外显存不超过 issue 的 200M 要求 |
| V1 | packed TND、T=65536、HK=16、HV=32、K=V=128、C=64；`cu=[0,1024,…,65536]` | 同上；两后端相同 seed、输入哈希和缓存 | 同上，序列间状态隔离 |

模型例使用 BF16 QKV、FP32 g/beta，保存反向缓存和 h，不请求 final state，无初态。
这是固定保存策略的测量，不代表全部输出组合已验收。KDA backward 的 F1/V1 原公开
路径拒绝 R=2，记录 `BASELINE_ERROR`；不能改成等头数后宣称模型例通过。

正式性能统一采用 `msprof op_summary` 的 `Task Duration(us)`。一次公开调用包含多个
kernel 时，固定统计调用内全部目标计算 kernel 的 Duration 之和：KDA V1 split 包含四段，
重算 backward 包含 Recompute/FwdH；必要的转置、cast、copy 对两后端采用同一统计边界。
保存目标 kernel 清单和原始 op_summary，不只选择最快子核。多 stream 重叠收益另测。

当前完成的是 warmup=3、repeat=10 的 wall/event 中位数和 Torch allocated 峰值观察，
结果为 `MEASURED`，尚非正式性能 PASS。待执行 profiling 命令与解析要求见 2.14。

### 1.4 可达性与当前判断

原融合边界和主要 GEMM 数量不变，潜在收益来自提交链；新增成本包括逐 stage Host tiling、
ctypes、tiling 上传、workspace 分配及布局整理。当前每 stage 重新 tiling，没有 tiling cache
或跨调用 workspace pool，不能仅凭 `<<<>>>` 语法推导端到端加速。

| 模型 / 接口 | 预计关键路径、空间与搬运 | 当前结论 |
| --- | --- | --- |
| F1 / KDA fwd | `HV*Nc=5632`，走 V2；Prepare、状态扫描、Finalize，以及检查点写出 | 精确对照通过；两平台 wall 回退，性能未达标 |
| V1 / KDA fwd | `HV*Nc=32768`，走 V2；全序列 gk、多个 K/V Tensor 和 chunk 状态 | 同上；全量 workspace 按实际峰值核算 |
| F1、V1 / KDA bwd | 原总接口 R=2 guard 在 direct 前拒绝 | 尚不可执行，先补 HK/HV 分离与梯度规约 |
| F1、V1 / GDN fwd | Prepare → H → O；H 沿序列串行 | 精确对照通过；wall 回退，待 profiling 区分 Host 与设备成本 |
| F1、V1 / GDN bwd | Intra → H → Dhu → Finalize；两次状态遍历，多组全序列量 | 精确对照通过；A5 V1 显存增量超限，性能未达标 |

每个 C64/KV128 的 BF16 `[C,K]` tile 为 16 KiB，状态 `[K,V]` 为 32 KiB。
仅 FwdH 的 `W @ H` 和 `K.T @ right` 两个满块 GEMM 就约为
`4*C*K*V=4,194,304` FLOP/head/chunk；F1 全部 head 约 23.62 GFLOP，V1 约 137.44 GFLOP。
这不含 Prepare/O/Finalize 和搬运，不能当作完整耗时预测。访存和同步量见 2.10–2.11。
当前缺少同口径 Task Duration、实测带宽/算力下界，不填写虚构微秒数，也不声称已通过
V2 性能可达性门禁。

后续先用 profiling 区分 Host 提交、搬运和设备计算，再一次只改变一个主要变量，评估
tiling cache、生命周期收缩或 workspace 复用。缓存必须完整编码 dtype、layout、optional、
属性、序列边界和设备能力；这些为待测候选，当前尚未采用。

## 2. Stage 0–N 完整详设

### 2.1 符号、任务域和索引

模型 shape 符号沿用 [KDA][kda-model] / [GDN][gdn-model] 符号表；这里补充调度量。
容量默认单位 byte，KiB=1024 byte、MiB=1024² byte，地址为半开区间。

| 符号 | 定义 |
| --- | --- |
| R | `HV/HK`；value head hv 读取 `hk=floor(hv/R)` 的 Q/K |
| `L_s`、`M_c` | 序列长度、当前 chunk 有效 token 数，`0<M_c<=C` |
| Nseq | dense 为 B；packed 为 `len(cu_seqlens)-1` |
| Nc | dense 每 batch 的 `ceil(T/C)`；packed 为 `sum_s ceil(L_s/C)` |
| Nchunk | 全调用 chunk 总数：dense 为 B*Nc；packed 为 Nc |
| CG | 原 kernel 每 work 的连续 value-head 数，由原 tiler/模板决定 |
| Nbase | 无 chunk 依赖时为 Nchunk；正/反向状态扫描为 Nseq |
| Nwork | 按 HV 分组的 kernel 为 `Nbase*ceil(HV/CG)`；具体以原 kernel 映射为准 |
| AIC | 当前平台可用 AIC 数；blockDim 取原 tiler 返回值 |
| E(x) | use_exp2 时为 exp2，否则 exp；g/gk 的累计域必须匹配 |

CG=4 的代入示例：F1 的 Nchunk=176、Nseq=1，无依赖阶段 Nwork=1408，状态扫描为 8；
V1 的 Nchunk=1024、Nseq=64，两类 Nwork 分别为 8192、512。
采用该分组的原 kernel 取 `blockDim=min(AIC,Nwork)`，核 p 按 `work=p+j*blockDim`
遍历，任务数为 `max(0,ceil((Nwork-p)/blockDim))`，wave 为 `ceil(Nwork/blockDim)`。
例如 AIC=24 时，F1 无依赖阶段为 59 wave，尾 wave 16 项；8 核各 59 项、16 核各 58 项。
24 核仅为公式示例，实际以 tiler 为准。

CG=3 时，F1/V1 无依赖工作量分别为 1936/11264，状态工作量为 11/704，尾组 2 个有效
head。比较 CG 还须核对共享 Q/K、资源容量和流水，不能只选任务最少者。direct 本次不重选
CG，也不把已有 Prepare 的 chunk-first、head partition 或成对 head 调度强改成统一 CG4。

计算层连续 head-major 索引如下，D 按用途取 K 或 V：

```text
Q/K:    (((b*HK+hk)*T+t)*K+d)
V/W/U:  (((b*HV+hv)*T+t)*D+d)
A:      (((b*HV+hv)*T+t)*C+j)
H:      ((((b*Nc+c)*HV+hv)*K+k)*V+v)
H_svf:  ((((b*Nc+c)*HV+hv)*V+v)*K+k)
packed: b=0，t 为 packed token 下标，c 为 canonical global chunk 下标
```

H 表示本次 FwdH/Finalize 的 chunk-major 状态，不据此推断 Dhu 内部 dh workspace 排列。
dh 的真实访问继续由 Dhu/Finalize 原协议解释。packed 保留 `(seq,local_chunk)` canonical
索引，不允许跨 cu 边界。空序列/空任务由原公开策略和 tiler 决定，KDA V2 要求 cu 严格递增。

### 2.2 分层、Stage 结果和代码归属

P0–P3 是新增调用层阶段，KF/KB/GF/GB 是已有物理 kernel 调用。一个物理 kernel 可以含
多个 Cube/Vector Stage，不将整个复合 kernel 标成单一 Cube 或 Vector 来冒充 R01 设计。
原片上地址、事件和分核通过 2.12 的设计及源码追溯。

```mermaid
flowchart TD
    API[原 Python 接口与参数整理] --> SELECT{_stable._op 进程配置}
    SELECT -->|aclnn 默认| OLD[原 Stable / ACLNN]
    SELECT -->|direct| P0[P0 调度与 Tensor 准备]
    P0 --> P1[P1 原生产 Host tiler]
    P1 --> META[真实 blockDim / key / tiling / workspace]
    META --> P2[P2 manifest 精确选择与上传]
    P2 --> P3[P3 CANN C ABI / 原设备入口]
    P3 --> DEVICE[原计算与跨阶段 GM 数据]
    DEVICE --> RET[原 tuple 与别名]
    OLD --> RET
```

| 层 | 实现 | 职责 |
| --- | --- | --- |
| 路由 | [`_stable.py`][stable] | `_op` 在缓存查找前识别四操作，direct 时延迟导入 |
| 调度 | [`_direct_ops.py`][direct-ops]、[`_direct_kda.py`][direct-kda] | 原链路布局、分配、参数顺序、optional、返回组装 |
| runtime | [`_direct_runtime.py`][runtime] | ctypes 元数据、tiling、实例选择、stream、生命周期 |
| Host 桥 | [`tiling_api.h`][tiling-api]、[`tiling_api.cpp`][tiling-impl] | ContextBuilder 接原生产 tiler，返回真实规划 |
| launcher | [`stage_api.h`][stage-api]、[`generate.py`][generate] | envelope/key 检查，复用原入口并 `<<<>>>` 提交 |
| 构建 | [`build.py`][build]、[`build_bundle.py`][bundle] | native 编译、wire ABI、manifest 与 SHA256 |
| 对照 | [`compare_aclnn.py`][compare]、[`benchmark_aclnn.py`][benchmark] | 完整输出比较和性能/内存观察 |

### 2.3 P0：Host / Tensor 准备与契约保持

输入是原 wrapper 整理后的参数；保留默认值、scale、chunk metadata、V1/V2 能力选择及
当前公开策略报错。direct 不新增另一套 Python 支持范围，也不绕开现有 guard。
返回继续由原 wrapper 补齐，例如 KDA fwd 内部 11 项加原 initial_state 成为公开 12 项。
None、q/k 透传别名、调用方输出缓存及输入更新全部进入对照。

Python/Torch 拥有输入输出、阶段间 GM Tensor、tiling、workspace。native 仅借用原始地址，
不创建 Tensor、不分配或释放调用方内存。布局只有真实需要才物化，保留原路径的舍入与累加。

| 数据 | 处理 | 不可破坏的约束 |
| --- | --- | --- |
| dense Q/K/V | 按显式 layout；KDA V1 保留原 BSND/BNSD | 不能按同形维度猜 H/T；提前转置可能改变矩阵路径 |
| packed Q/K/V | 必要时 TND→NTD、增加 B=1；返回按原槽去 singleton B | cu/ci 不变，不将所有 token 当同一序列 |
| g/beta/dO | GDN token-major→head-major；KDA bwd 遵守混合布局 | 缓存、原输入及梯度不能套同一转置规则 |
| norm 缓存 | KDA bwd 有成对 rstd 时 q/k 已为 head-major q_hat/k_hat | 不按原 model layout 再转一次 |
| state | 仅在原链需要的位置转换 K-first/V-first | svf 只改存储方向，不改 head/sequence 归属 |
| 不请求的输出 | 按原 tiler 使用占位或 None | 不压缩设备参数序号，不增加公开返回项 |

### 2.4 P1：Host / 生产 tiling 桥

P1 调用 `FlaDirectTile`，只读 descriptor 和 CPU metadata；`host_values` 仅来自 CPU Tensor，
设备数据地址不作为 Host 常量。执行顺序如下。

1. 检查 envelope、计数≤64、capacity 非零且≤1 MiB；按实现校验 present、rank≤8、
   reserved=0、非负维度等。
2. 保护当前 bundle 的 BF16 主输入和 C64。旧 numeric key 不一定编码 QKV dtype，必须
   在选择 BF16 二进制前拒绝不匹配；K/V 等其余业务约束沿用生产 tiler。
3. 获取 `registryMutex`，加载实际生产 `libcust_opmaster_rt2.0.so` 并取原 tiling 函数，
   不能用缺少生产函数的注册 stub 替代。
4. 用 `IrInstanceNum` 表示 logical optional 槽；physical 输入序号仅对 present 项递增，
   逻辑索引由 IR 映射保留，None 不导致后续逻辑位置移动。
5. 按原顺序添加输入输出和属性；对所有 `MutableOutputTdInfo(i)` 再设置 dtype，修正
   CANN 9.2 builder 可能遗漏非首个输出 dtype 的行为。
6. 创建 platform/context、执行原 tiler，取 blockDim/key/raw tiling/完整 workspace，复制
   tiling 至调用方 Host buffer 后释放锁。P1 不提交设备任务。

Attr kind 为 int64=0、bool=1、float=2、double=3、string=4、int64[]=5。GDN double scale
与 KDA Prepare float scale 不可互换。CANN 9.2 builder 无 double overload，kind=3 通过
memcpy 将 double 原 8 byte payload 放入 int64 属性槽，供原 tiler 的
`GetAttrPointer<double>` 读取，不是数值 cast。字符串/list backing 保留到 P1 返回。

`aclrtGetSocName()` 仅用于 CANN platform 实例创建；路由使用
`GetCurNpuArch()==DAV_2201/DAV_3510`，device 使用原 `__NPU_ARCH__`。
桥仅返回 2201/3510；A3 没有独立实机结论，其他架构没有本次支持声明。

#### Host wire 布局与生命周期

以下为已验证的 64-bit ABI，偏移按 byte，不做 packed 重排。

| 结构 | 字段半开区间 `[offset,end)` | 大小 / 所有权 |
| --- | --- | --- |
| TensorDesc | present `[0,4)`；dtype `[4,8)`；rank `[8,12)`；reserved `[12,16)`；shape[8] `[16,80)`；host_values `[80,88)` | 88 byte；ctypes 数组及 CPU backing 保活到 P1 返回 |
| Attr | name `[0,8)`；kind `[8,12)`；count `[12,16)`；integer `[16,24)`；real `[24,32)`；data `[32,40)` | 40 byte；字符串/list 同期保活 |
| TilingInfo | blockDim `[0,4)`；arch `[4,8)`；key `[8,16)`；workspace bytes `[16,24)`；tiling bytes `[24,32)` | 32 byte；仅成功后结果有效 |
| Host tiling buffer | capacity `[0,65536)`；有效区 `[0,tiling_bytes)` | Python 固定 64 KiB，区别于 bridge 上限 1 MiB；上传后 Host 副本可释放 |

registry/已加载库集合是进程共享，mutex 串行保护 ContextBuilder 和 tiler；设备启动仍异步。
lastError 为 thread_local，字符串借用到同线程下一次 tiling 改写；Python 立即 decode。
这个锁不等于完整 Python runtime 已线程安全。

### 2.5 P2/P3：实例选择与直接启动

#### P2：Host / manifest、上传和设备地址

runtime 首次从 `FLA_NPU_DIRECT_LIBRARY_PATH` 读取 manifest，缺省为包内 direct 目录。
tiler 库优先取 `FLA_NPU_DIRECT_TILING_LIBRARY`，否则取 manifest。每个物理 stage 先 P1，
再精确查 identity：

```text
stage_name : npu_arch : actual_tiling_key : beta_compile_dtype : raw_g_compile_dtype
```

key 来自本次真实 tiler，不猜测；dtype 后缀补旧 numeric key 的编译差异。缺失 identity
明确报错，不静默回退 ACLNN、其他架构或相邻 key。只缓存 CDLL 句柄，不缓存 tiling。

CPU metadata 按设备入口需要复制到 NPU，raw tiling 作为 uint8 Tensor 上传，workspace
分配 `max(1,workspace_bytes)`。Host descriptor 与设备地址列表可不同：FwdH 不请求末态时
Host 不增加 final descriptor，但设备参数保留 nullptr 槽，以显式 `values` 指定。

#### P3：CANN launcher / 提交边界

FlaDirectStage 为 56 byte：struct_size `[0,4)`、blockDim `[4,8)`、key `[8,16)`、
argument_count `[16,20)`、reserved `[20,24)`、arguments `[24,32)`、workspace `[32,40)`、
tiling `[40,48)`、stream `[48,56)`。arguments 指向 Host 数组，元素为设备地址或允许的 None。
envelope/数组活到函数返回，设备内存活到 stream 消费完毕。

launcher 检查固定参数个数、非零 blockDim、必要指针、envelope 和 key，然后执行：

```cpp
fla_direct_kernel<<<stage->block_dim, nullptr, stage->stream>>>(
    /* 原设备入口顺序的地址 */, stage->workspace, stage->tiling);
```

不分配、不拷贝、不做 Tensor 转换或设备同步。返回 0 仅表示 wrapper 校验通过并执行了
提交表达式，不代表设备已成功完成。异步错误仍在后续同步检查。原函数体的系统 workspace
初始化保留，传入空间包括生产 tiler 的系统前缀。

### 2.6 KF：KDA forward 逐阶段详设

#### 路由与 Stage 结果

V2 场景要求 BF16 Q、K=V128、C64、packed cu 严格递增；在此范围内命中
`epsilon!=1e-6`、norm、sigmoid、negative、`not use_exp2` 或 `HV*Nc>=4096` 才选 V2，
否则走 V1。维度从原 shape 读取，不先创建随后无消费者的全量 Q/K/V/G 布局副本。

| Stage | 执行单元 / 输入 | 计算与 GM 输出 | 消费 / 释放 |
| --- | --- | --- | --- |
| KF-V1 | 原融合 Cube/Vector；原 Q/K/V/G、head-major beta、gate 参数/初态 | `stage=-1` 或 A5 四次 split；O、检查点和状态 | wrapper 组装，返回 Tensor 由调用者持有 |
| KF0 | 原 Prepare Cube/Vector；原布局输入 | gk、Aqk/Akk、w/u/qg/kg/qg_scaled、norm/beta 保存量 | H 消费 w/u/kg/gk；Finalize 消费 qg_scaled/Aqk |
| KF1 | 原 FwdH Cube/Vector；KF0、initial、cu/ci | h、v_new、按需 final_state | KF2；h/v_new 也可能公开保存 |
| KF2 | 原 Finalize Cube/Vector；qg_scaled/Aqk、h/v_new | 公开 token-major O | 按接口组装返回并处理 svf |

#### KF-V1：布局、split 与占位

dense 直接传 BSND/BNSD Q/K/V/G，只有 packed 才转 NTD 并增加 B=1；beta 按原路径
head-major。svf 初态转 K-first，kernel 内传 false，final/h 按原规则转回。dense BSND
提前转成 BNSD 会改变 tiler/矩阵路径，不能作为无害的统一布局处理。

A5 且 `Nc>1`，同时有 varlen 或 `T%C!=0` 时，同组地址依次提交 stage=0/1/2/3；否则
stage=-1。split 需要完整 state_out、qg_scaled/u_seed，非 split 后两者为原 `(1,)` 占位。
不保存且不 split 时 w/u/qg/kg/v_new 等按原规则占位，当前实例不得写完整矩阵。
这些占位不增加公开输出；四段设备职责和内部同步继续以原融合源码为准。

#### KF0：Prepare 数学和输出档位

Vector norm 使用 FP32 `rstd=rsqrt(sum(q*q)+epsilon)`，q*rstd 转 BF16；关闭时沿用原 Q/K。
gate 的 softplus/safe sigmoid、beta sigmoid/negative、prefix sum 和 exp2 域处理均按原模板。
gk 以 FP32 逐 K 保存累计量。

矩阵乘、叶块求逆和跨叶修正复用 [Prepare 详设][kda-prepare-design]，BF16 输入、FP32
累加；生成 Aqk/Akk 后，`W=Akk @ K_beta_g`、`U=Akk @ V_beta`。qg_scaled 从已舍入的
BF16 qg 乘 scale 生成，不能移动 cast 点。缓存按原 head-major 协议保存。

代码取 output_mode=2（save 或显式 aux output），否则 3；13 个设备位置固定。关闭的项
用当前模板不会写入的合法 placeholder，不能按是否返回 h 猜 Prepare 档位。当前 Python
仍建立部分最终不用的全形状 aux Tensor，是后续优化候选；“模板不写出”不等于完全不分配。

#### KF1/KF2：状态扫描和输出

```text
H_c    = cast_BF16(R_c)                         [K,V]
Pacc   = W_c @ H_c                             [M,K] @ [K,V] -> [M,V]，FP32 累加
P      = cast_PType(Pacc)                       PType 由原平台/状态路径选择
Vnew32 = fp32(U_c) - fp32(P)
Vnew   = cast_BF16(Vnew32)
D      = KG_c.T @ Vnew                         [K,M] @ [M,V]，FP32 累加
R_next = E(gk_last)[:,None]*R_c + D
O_c    = QG_scaled_c @ H_c + Aqk_c @ Vnew       两路 cast/Fixpipe 沿用 Finalize
```

同一 `(seq,hv)` 的 chunk 正序递推，序列间独立；不请求末态时可跳过末 chunk 后的更新。
h 为 BF16 chunk-major，v_new 为 BF16 head-major，公开 final 为 FP32；packed O 为 TND、
dense O 为 BSND。公开缓存、None 和 initial_state 透传按接口组装。

### 2.7 KB：KDA backward 逐阶段详设

接入当前总接口的分阶段生产路径。catalog 中历史 kda_bwd/kda_gate_bwd_post 供诊断，
不能用旧融合小例代替公开入口验收。现有 R>1 guard 在 direct 前拒绝；initial/dht、
safe_gate、exp2 等限制继续由当前总接口策略决定。

| Stage | 执行单元 / 输入 | 输出与职责 | 布局、依赖和存活 |
| --- | --- | --- | --- |
| KB-R0，可选 | 原 Recompute Cube/Vector；Q/K/V、raw_g/beta/Akk、A_log/dt_bias | w/u/qg/kg/gk | 不保存模式重建；保存模式借用同一 ACLNN forward 缓存 |
| KB-R1，可选 | 原 FwdH；KB-R0 | h/v_new | 当前链不额外扩展 initial/dht 能力 |
| KB0 | 原 Prepare Cube/Vector；Aqk/v_new/dO/h | FP32 dAqk/dq_raw、BF16 dv_local | Dhu/Finalize 消费；packed raw layout 为 NTD |
| KB1 | 原 Dhu Cube/Vector；qg/kg/w/dO/dv_local/gk | BF16 dh/dv_scanned、dh0 占位 | 序列 chunk 逆序扫描；总接口 dh0 仍 None |
| KB2 | 原 Finalize Cube/Vector；原输入、Akk、h/dh、dv_scanned、dAqk/dq_raw、rstd | dq/dk/dv/db/dg/dA_log/ddt_bias | layout 感知写回，db 转原 beta dtype，参数梯度 FP32 |

KB0 的 GEMM 对应 `dO @ v_new.T`、`dO @ H.T`（svf 用原等价转置）、`Aqk.T @ dO`，
BF16 输入、FP32 累加，mask/scale/cast 沿用原 Prepare。不能将 dA 的因果选择错误用于 dv
所需的 Aqk 转置输入。

Q/K/V 按 layout，有 rstd 时 Q/K 已是 head-major norm 缓存；raw_g、普通 beta、dO 为
token-major。beta 转换一次供重算和 Finalize，sigmoid 时用 beta_eff。缺 dt_bias 时内部用
FP32 零 Tensor，最终 dbias 为 None。Finalize 同时传 output_layout/model_layout：QKV
梯度按模型布局，db/dg 按原 token-major 协议，dA_log/ddt_bias 保留 FP32。

Finalize 明确选 arch22/35 入口 index，不能从三个入口中抽错架构。原参数规约顺序复用
不等于端到端确定性已验证，仍需重复运行比较全部梯度。补 GVA 时，dq/dk 应沿同一 hk
对应的 R 个 hv partial 固定序规约，不能复制 Q/K 或改成 HV=HK 来隐藏缺失能力。

### 2.8 GF：GDN forward 逐阶段详设

| Stage | 执行单元 / 输入 | 输出落点与职责 | 消费 / 返回 |
| --- | --- | --- | --- |
| GF0 | 原 Prepare Cube/Vector；head-major Q/K/V/g/beta、cu/ci | FP32 gc、rstd/beta_eff；BF16 w/u/A、q_hat/k_hat | H 消费 w/u/g；O 选择归一化或原 Q/K，按模式返回保存量 |
| GF1 | 原 FwdH Cube/Vector；Kcompute/w/u/gc、initial | BF16 h/v_new、按需 final_state | GF2；w/u 无后续数学消费者，实际引用由局部变量/stream 管理 |
| GF2 | 原 FwdO Cube/Vector；Qcompute/Kcompute、v_new/h/gc | token-major O | 固定 10 槽，保留 q/k 透传别名 |

A2 g/beta 统一 FP32；A5 仅两者均 BF16 时保留 BF16，否则统一 FP32。g/beta 从公开
token-major 转 head-major。norm 关闭时用原 Q/K，保存槽返回原 q/k 对象，不能用尚未有效
写入的 q_hat 缓冲。GF1 scalar-g 的 cast 顺序为：

```text
P       = cast_PType(W @ cast_BF16(R))
Vnew32  = fp32(U) - fp32(P)
right_i = cast_BF16(E(g_last-g_i)*Vnew32_i)
D       = K.T @ right
R_next  = E(g_last)*R + D
```

保留 A2 scalar-g 的 FP32 中间路径；不能先把 Vnew32 舍入后再施加 gate。GF2 的数学数据流：

```text
S      = Q @ K.T                               [M,K] @ [K,M]，FP32 累加
Aqk_ij = scale*S_ij*E(g_i-g_j)                  仅 j<=i 且两行有效
O      = state_term + Aqk @ Vnew
```

具体 cast、物理 transpose、MMAD/Fixpipe 写出以 [FwdO 源码][fwd-o-source] 为准。
A2 FwdO 要求 K-first h 和 BSND_A2_FUSED 输出语义：svf=true 时另转 h 给 O，并把 O 的
svf 设 false；A5 按原 svf 直接消费。final dtype 随 initial，否则 FP32。

### 2.9 GB：GDN backward 逐阶段详设

| Stage | 执行单元 / 输入 | 输出与职责 | 最后消费及显式释放 |
| --- | --- | --- | --- |
| GB0 | 原 Intra Cube/Vector；Q/K/V、g/beta/A/dO | BF16 w/u/dv_local | u→GB1，w→GB1/GB2，dv_local→GB2 |
| GB1 | 原 FwdH；K/w/u/g、K-first initial | BF16 h/v_new | 提交后 del u；h/v_new→GB3 |
| GB2 | 原 Dhu；Q/K/w/dO/dv_local/g、原方向 initial/dht | BF16 dh/dv_scanned、按需 dh0 | 提交后 del w,dv_local；其余→GB3 |
| GB3 | 原 Finalize；Q/K/V/v_new/dO/dv_scanned/g/beta/h/dh/A、rstd/beta_raw | QKV 同 dtype 梯度、公共 gate dtype 的 db/dg | QKV 恢复模型布局，db/dg 转原输入 dtype/token-major |

GB0 沿用 `bg=beta*E(g)`、`W=(A*bg[None,:]) @ K`、`U=(A*beta[None,:]) @ V`；
`S=K @ Q.T` 后施加因果 gate/scale 得 D，`dv_local=D @ dO`。计算 dtype 和写回位置见
[Intra 详设][gdn-intra-design]。Q/K 按 hk=floor(hv/R) 读，W/U/gate/A 属于 hv。

计算层 Q/K/V/dO 统一 head-major。g/beta 任一 FP32 则公共 gate dtype 为 FP32，否则
BF16，beta_raw 同步转换。GB1 initial 若为 V-first 则转 K-first，GB1/GB3 传 svf=false；
GB2 的 initial/dht 仍按原外部 svf 解释，不使用 GB1 已转置的 initial 替代。原 initial
非空时才公开返回 dh0。

GB2 保留 seq+head-window 逆序扫描，不能将相邻依赖 chunk 分给无同步核。GB3 的
dq/dk/dv 缓冲与 QKV 同 dtype，不用 FP32 接收 BF16 原写出；db/dg 先按公共 gate dtype
接收，再转原 beta/g dtype。最后两槽保持 None，不声称已实现此处未支持的 gate 参数梯度。

### 2.10 GM、workspace 与生命周期

#### 2.10.1 分配区域和所有权

各阶段间 Tensor 为独立 allocator 分配，不建立 Python 手算 offset 的统一大 workspace。
以 pX=data_ptr(X)，有效地址区为 `[pX,pX+numel(X)*sizeof(dtype))`；物理地址每次可变。
内部 workspace `[pWs,pWs+W)` 的大小、系统前缀、offset/bank/record 沿用原 tiling 协议，
bridge 不拆分、缩小或重算该 opaque 区域。

| 对象 | 区域与所有者 | 有效期 / 复用 |
| --- | --- | --- |
| 输入和前向缓存 | 调用者 Tensor，独立 `[p,p+bytes)` | 借用，record_stream；跨 stream 数据就绪仍由调用者保证 |
| 阶段间 Tensor | 调度局部变量/返回值，各自分配 | 最后消费提交后可结束引用，allocator 等 stream 消费完才能复用 |
| workspace | 每 launch 的 uint8 `[pWs,pWs+max(1,W))` | 无跨调用 pool；record_stream 后交 allocator 管理 |
| device tiling | 每 launch uint8 `[pTiling,pTiling+tiling_bytes)` | 上传后供设备读取，保留到 stream 用完 |
| Host envelope/数组 | 局部 ctypes 对象 | P3 返回后可释放，与设备有效期不同 |
| CDLL/manifest | runtime 进程对象 | 不保存调用者设备地址 |

#### 2.10.2 全序列容量推导

下表为 BF16 QKV、K=V128、C64 的 full-size allocation，不含 allocator 对齐、driver
及库 workspace；packed 按 B=1、T=总 token、Nchunk=全部 chunk 计算。

| 对象族 | 容量 byte | F1 | V1 | 主要生产 / 消费 |
| --- | --- | ---: | ---: | --- |
| 一个 HV 级 BF16 K/V Tensor | `2*B*HV*T*128` | 88 MiB | 512 MiB | w/u/qg/kg/v_new/dv_local 等，按链释放 |
| 一个 HK 级 BF16 Q/K Tensor | `2*B*HK*T*128` | 44 MiB | 256 MiB | 布局副本或 norm 输出 |
| KDA gk / FP32 K 级中间量 | `4*B*HV*T*K` | 176 MiB | 1024 MiB | Prepare/Recompute→H/Dhu/Finalize 或保存 |
| 一个 BF16 Aqk/Akk/A | `2*B*HV*T*C` | 44 MiB | 256 MiB | Prepare/前向缓存→Intra/Finalize |
| FP32 dAqk | `4*B*HV*T*C` | 88 MiB | 512 MiB | KB0→KB2 |
| 一个 BF16 h/dh | `2*Nchunk*HV*K*V` | 176 MiB | 1024 MiB | H/Dhu→O/Finalize 或保存 |
| 一个 HV 级 FP32 scalar Tensor | `4*B*HV*T` | 1.375 MiB | 8 MiB | gate/beta_eff/标量梯度 |
| 一个 FP32 final state | `4*Nseq*HV*K*V` | 2 MiB | 128 MiB | 仅请求时，本轮模型未请求 |

不同链的活跃集合、别名/占位和设备完成时刻不同，不能直接全表相加当峰值。
全量 h/gk 等可公开保存量本身可超过 200M，issue 比较同功能 ACLNN 的额外增量，
不能擅自替换为绝对 M_temp≤200M。

已采用的收缩为 KDA 删除无用布局副本、GB1 后释放 u、GB2 后释放 w/dv_local。
不改变数学顺序，也不覆盖尚未消费的数据。跨物理 stage 仍经 GM，没有新增片上驻留。

#### 2.10.3 数据搬运汇总

| 边界 / 数据 | 新适配层搬运量 | 复用 / 缓存 |
| --- | --- | --- |
| 原 Tensor 直接传地址 | 0 次、0 byte | 原 kernel GM→L1/UB、共享 hk、L2 策略保留 |
| 物化一次布局副本 X | 一次 GM 读+写，约 `2*bytes(X)` | 纯 view 不复制；KDA dense V1 保留布局 |
| 一次 dtype X→Y | 读 X、写 Y，约 `bytes(X)+bytes(Y)` | 可能与转置分别物化，未宣称全部融合 |
| CPU cu/ci | 每 launch 需要时各一次 H2D，原 metadata 字节数 | 无 device metadata cache |
| raw tiling | 每物理 launch 一次 H2D，tiling_bytes | kernel 装载原结构，无设备全局同步 |
| 阶段间 w/u/h/v_new/dh | 生产 kernel 写 GM，后继按原实现读 GM | 同一量可有多个真实消费者，内部次数见原详设 |
| opaque workspace | 分配本身无搬运；读写以原 kernel 为准 | 不把容量当流量，系统前缀保留 |
| 返回整理 | 恢复布局/dtype 按上述计量，None/别名为 0 | 全部输出与副作用纳入对照 |

P0/P2/P3 新增 L1、UB、L0A/L0B/L0C 区域均为 0，新增片上 bank/event 为 0。原资源
仍由原 tiler/模板承担，不将其他架构的 UB 规格或某个 CG4 地址图套用于所有 A2/A5 Stage。

### 2.11 stream、同步资源与提交伪代码

| 资源 | 范围 / 初始状态 | 生产、消费和复用闭环 | 数量 |
| --- | --- | --- | --- |
| registryMutex | 进程 Host，未持有 | P1 获取→ContextBuilder/tiler→RAII 所有出口释放 | 1，不锁设备 |
| current stream | 当前设备执行流 | 普通 `.npu_stream` accessor 先提交已有 Torch 操作，再 raw launch | 每 launch 两次取用，无新增 stream |
| record_stream | 所有非空设备参数、tiling/workspace | P3 后登记，引用结束后 allocator 延迟复用至消费结束 | 每 Tensor 登记，不是数据依赖 event |
| Host error string | 每线程，P1 开始清空 | 失败设置→Python 复制→下次可覆盖 | thread_local |
| 原 kernel event/flag | 物理调用内部 | 原 ready/free、ping/pong、退出 drain | 新增 0，原数量以原设计/源码为准 |
| 跨物理 Stage | 同一 stream | 前序写 GM→后序按同流顺序读 | 新增跨核 flag 为 0 |

```text
public_call(args):
    params = 原 wrapper 的默认值、metadata、能力路由
    if backend != direct: return 原 ACLNN(params)
    tensors = P0 按原链建立布局与输出
    for stage in 本次 V1/V2/重算的有序物理链:
        info, host_tiling = P1(原 op, descriptors, typed_attrs)  # mutex RAII
        so = manifest[stage, arch, real_key, beta_dtype, raw_g_dtype]
        with current_device:
            device_args = 复制所需 CPU metadata，保留 optional 槽
            stream = ordinary_current_stream_accessor()       # 先提交已有 Torch 操作
            device_tiling = H2D(host_tiling)
            workspace = empty(max(1, info.workspace_bytes))
            raw_stream = ordinary_current_stream_accessor()   # 先提交 tiling 上传
            status = P3(envelope, ordered_addresses, raw_stream)
            if status != 0: 报错，不宣称整个调用可继续
            record_stream(device_args, device_tiling, workspace, stream)
        不再消费且无需返回的 Tensor，结束其 Python 引用
    return 原 tuple、None、别名；内部不 device synchronize
```

首段、连续段、split 尾段均遵守同一协议。新增层无 ping/pong slot 或回绕，这些保留在
原 kernel 内部；无效 chunk/head 也不由 launcher 自行删任务，保持原有效长度及同步配平。

record_stream 只保证 allocator 生命周期，不替代跨 stream 的生产者数据依赖。调用者若
在另一流生成输入，仍须建立原 wait/event。当前未完整验证多 stream、图捕获或混合多设备；
manifest/arch/库缓存为进程单例，环境变量不是线程局部配置，不作额外并发能力承诺。

### 2.12 原设备 Stage 追溯、构建与 TilingKey

#### 原资源和流水追溯

原入口签名、函数体和 helper 是唯一设备来源，生成 `.cpp` 为构建产物。部分原设计包含
其他架构或历史说明，核对 A2/A5 时同时查看 generate.py 登记源码及 `__NPU_ARCH__` 分支。

| 调用 | 原设计 / 入口 | 本次继承项 |
| --- | --- | --- |
| KDA V1 | [融合 fwd][kda-fwd-design] | split/fused workspace、占位、Cube/Vector 流水 |
| KDA V2 | [Prepare][kda-prepare-design]、[Finalize][kda-fwd-finalize-design] | 求逆、W/U、片上地址、GVA owner、输出模式 |
| KDA bwd | [Recompute][kda-recompute-design]、[Prepare][kda-bwd-prepare-design]、[Finalize][kda-bwd-finalize-design] | 重算、梯度、layout/dtype、参数规约 |
| 公共 H / Dhu | [FwdH][fwd-h-design]、[Dhu][dhu-design] | state 精度、head round、tail、rolling state、逆序与 ready/free |
| GDN fwd | [Prepare][gdn-prepare-design]、[FwdO][fwd-o-design] | 平台实际入口、三角变换、状态/局部输出 |
| GDN bwd | [Intra][gdn-intra-design]、[Finalize][gdn-finalize-design] | HV 分组、Q/K owner、规约和片上空间 |

本次未重分配 L1/UB/L0，不杜撰四算子通用地址图。原文档过时、规则不一致或未验证项
保留问题状态；不能因复用源码就宣称 R01–R20 全部重新验收。后续若改 CG/bank/驻留/融合，
须回对应算子详设补齐绝对地址、全 DAG 峰值和 event 数量再开发。

#### 生成、实例与发布

generate.py 登记 20 个 catalog 入口，含历史诊断入口，不表示公开调用要启动 20 次。
每项包含 source、numeric key 或原模板域、tiling/wire header、架构、入口 index/count、
defines 和 include。先核对入口总数再提取指定签名/函数体；KDA bwd Finalize count=3，
arch22 index=1、arch35 index=2。入口变化未更新登记时构建失败，避免抽错架构。

模板 key 用 [encode_key.py][encode] 调当前 CANN 编码器生成，沿原 header 参数顺序，
不手算；numeric key 限定登记集合。include 前绑定 TILING_KEY_VAR / TILING_KEY_IS，
保留编译器推导 AIC/AIV/MIX task type 所需声明；模板头先于 kernel_operator 头，避免 device
printf 绑定不匹配。Recompute 的 TORCH_MODE tiling 工具通过 alias 接原 wire 装载。

| 入口族 | key / 模板来源 | 额外选择 |
| --- | --- | --- |
| KDA V1 | 原 numeric 2 | beta dtype；split 取 tiling.stage |
| KDA Prepare | A2 runtime key；A5 dtype/norm/beta/gate/exp2/safe/output 模板 | A2 beta/raw_g 宏；A5 dtype 进入模板 |
| KDA bwd Prepare/Recompute | 原 layout/varlen/dO 或 gate/beta/K_DIM 模板 | model layout 与缓存一致 |
| KDA bwd Finalize | A2 numeric 101/102；A5 numeric 1/2/3/4 | 架构入口及 beta/raw_g dtype |
| GDN Prepare | arch22 numeric 22；arch35 numeric 0 | A5 公共 gate/beta dtype 宏 |
| H / Dhu / O | 原 g/gk/dtype/state/exp2/layout 模板 | 必须命中真实 tiler key |
| GDN Intra/Finalize | 原 G 桶/strategy/dtype/norm/sigmoid/exp2 模板 | A2 owner 开关沿原 key |

build.py 使用 `bisheng -xasc -O3 --cce-auto-sync=off`、dav-2201/3510、原算子头、CANN 和
锁定 Catlass。构建检查 plain tiling 的 sizeof/offset 与原 wire header，防止 Host/device
解码不同；原同步保持，不用打开 auto-sync 掩盖依赖。

build_bundle.py 按显式 JSON 逐实例编译，Host 桥为 CANN-only g++ C++17、ABI=0；单个 so
临时构建后 replace，全部成功才发布 manifest，记录 identity/config/文件名/SHA256。
应使用新目录构建后切换，不在运行 bundle 原地重建；manifest 最终发布不代表全部库事务切换。

regression-a2/a5.json 分别记录本轮 40/35 个配置，smoke 配置仅为小集合，不能视为完整
wheel 的全部合法组合。runtime 不逐次校验库 SHA，也无缺失实例 JIT；哈希用于构建/证据核对。

### 2.13 数值稳定性、异常与 DFX

#### R21 修改点

| 数学量 / 风险 | dtype、实现顺序与控制 | 验证边界 |
| --- | --- | --- |
| 因果权重 E(g_i-g_j) | 原 FP32 差值/指数及 cast 点，有效正值不做 min(delta,0) | 不以截断改变公式 |
| padding/未来位置 | 指数前替换安全输入，指数后权重清零 | 避免无效 Inf*0→NaN，不仅最终乘 mask |
| A2 bwd dq/WY gate | 保留 scale-bearing mask、cast、事件和地址，只修错误截断 | CPU/ATK 与两提交路径相等分别记录 |
| KDA per-K gate/beta | FP32 gate/规约、原 BF16 cast、safe/unsafe/exp2 模板 | 不收窄原值域或改阈值求通过 |
| 双方 NaN/Inf | 比较前统计所有输出非有限值 | 双方都异常仍失败，不用 equal_nan 放行 |

有效位置若指数溢出，应按原数值域和稳定实现处理，不靠截正值伪造等价；本次没有对
所有有限输入完成溢出边界证明，也不将历史 dg 精度失败改记为已修复。

#### 失败阶段与实际行为

| 位置 | 当前返回 / 异常 | 上下文与限制 |
| --- | --- | --- |
| 原 Python/ACLNN 策略 | 原异常或生产校验 | 区分 baseline 与 direct 新增错误 |
| P1 envelope/dtype/chunk/加载/tiling | C 返回 1，thread_local 文本，Python RuntimeError | 有 BF16/C64/op/status 等文本，尚非完整结构化 DFX |
| P2 实例缺失 | RuntimeError | 完整 stage:arch:key:beta:raw_g，无回退 |
| P3 envelope 不符 | 1 INVALID_ARGUMENT | 固定 envelope/个数/必要指针；不推断各设备地址是否合法 |
| P3 key 不符 | 2 UNSUPPORTED | 拒绝非本库固定 key |
| 设备异步失败 | 后续同步/运行时调用暴露 | 返回 0 不覆盖设备错误；保留独立进程退出码 |

native 负向测试覆盖 FP16 主输入、FP32 主输入、C32、capacity0，A2/A5 各 4 项通过。
不等于全部 optional/rank/dtype/metadata/输出组合都已负向覆盖。结构化错误与全参数 DFX
继续待完善，不把内部短文本当作完整公开 ACLNN 错误契约。

### 2.14 精度、性能与回归验证设计

#### 泛化标杆与判定

按用户确认，迁移泛化以原 `fla_npu.ops.ascendc` ACLNN 为基准。固定 seed 生成一份 CPU
输入再分别克隆，两后端记录 dtype/shape/完整 bytes 的 SHA256。反向统一使用一次 ACLNN
前向产生的同一缓存，避免不同 forward 混入 backward 差异。

比较返回数量、None/shape/dtype、全部元素有限值、完整数组、别名和输入更新。
默认 rtol=atol=0；显式非零阈值须预先声明，不由观测差值反推。报告 bitwise_equal 实现是
torch.equal，准确含义为逐元素精确相等（正负零相等），不声称 byte-level equality。
保存 comparison.json 和含全部输入/缓存/两组输出的 tensors.pt。

| 状态 | 含义 | 退出行为 |
| --- | --- | --- |
| PASS | 完整输出与契约核对通过 | 全部 PASS 才 exit 0 |
| MISMATCH | 数值、非有限值或契约不一致 | exit 1 |
| BASELINE_ERROR | 原公开 ACLNN 失败 | 保留，exit 1，不算迁移通过 |
| DIRECT_ERROR | baseline 可执行，direct 失败 | exit 1，新进程重放 |
| PREPARE_ERROR | 共享前向缓存等准备失败 | exit 1，不视为双方支持 |

#### 覆盖矩阵与复现

| 层次 | 设计覆盖 | 本轮边界 |
| --- | --- | --- |
| 公开接口 | 四函数、全部 tuple、别名/副作用 | 单 stage smoke 不代替 |
| head/layout | HK3、R=1…16、四布局、dense B2/packed | KDA bwd R>1 拒绝，不能报108/108 |
| 长度/dtype | 整块/T131、cu=[0,1,66,131]、g/beta BF16/FP32/混合 | 原平台限制单列，BF16/C64 guard 另测 |
| 开关 | norm/sigmoid、保存/重算、exp、gate无bias/unsafe | 保留原不支持例，不是全笛卡尔积 |
| state/输出 | 前向 initial/svf/final/h 策略 | 不等于反向 initial/dht 全覆盖 |
| 模型 | 四函数各 F1/V1，每平台 8 次尝试 | 六成功独立进程，KDA bwd 两例 baseline error |
| 原质量 | ATK/CPU、Example/ST、确定性/异常/多流 | 历史问题保留，尚未全闭环 |

仓库根执行，先安装匹配 wheel/OPP、生产 tiler 和 bundle，见 [构建说明][launcher-readme]。
以下均为自行创建的工作目录，不含服务器或账号信息。

```bash
export FLA_NPU_DIRECT_LIBRARY_PATH="$PWD/work-direct-bundle"
python tests/cann_direct_launch/make_matrix.py --out work-direct-cases
python tests/cann_direct_launch/compare_aclnn.py \
  --matrix work-direct-cases --out work-direct-results --device 0
python tests/cann_direct_launch/make_matrix.py --model-shapes --out work-direct-models
python tests/cann_direct_launch/compare_aclnn.py \
  --case work-direct-models/gdn_bwd_V1.json --out work-direct-model-replay --device 0
python tests/cann_direct_launch/benchmark_aclnn.py \
  --case work-direct-models/gdn_bwd_V1.json --out work-direct-benchmark.json \
  --warmup 3 --repeats 10
# 以下是待执行 profiling 方案，不是已有报告。
msprof --application="python tests/cann_direct_launch/benchmark_aclnn.py --case work-direct-models/gdn_bwd_V1.json --out work-direct-profile-benchmark.json --warmup 3 --repeats 10" \
  --output=work-direct-msprof
```

脚本先准备共享 ACLNN 缓存，再依次执行 ACLNN 的预热/采样和 direct 的预热/采样。
正式采集还需补每次调用的 backend/iteration profiler 标记或等价任务关联证据，区分
缓存准备、3 次预热和 10 次有效采样；当前未交付完整的任务关联解析器。上面 msprof
命令仅是采集入口，不能单凭输出目录存在判定验收完成。

正式解析分开两后端，剔除预热，按调用边界聚合目标 kernel，保存 raw op_summary、
任务清单和选择规则；不能将 wall/event 中位数改名为 Task Duration。设备失败新进程
重放，既检查报告，也检查退出码。

#### 内存口径

脚本记录 allocated_before、max_allocated 和
`peak_increment=max_allocated-allocated_before`，两后端
`delta=peak_increment_direct-peak_increment_aclnn`。必须同输入、缓存、保存策略。
当前含公开输出，不含 driver，不能直接称完整 M_temp。

正式应分列 M_total、公开输出/持久缓存、内部临时 M_temp、driver workspace 与 delta，
并明确 200M 单位。A5 GDN bwd V1 实测 delta=983,559,168 byte，约 938 MiB，无论按 200 MB
或 200 MiB 都超限，单位差异不影响未达标结论。

### 2.15 实际证据与剩余验收

| 平台 | 尝试 | PASS | BASELINE_ERROR | PREPARE_ERROR | MISMATCH / DIRECT_ERROR |
| --- | ---: | ---: | ---: | ---: | ---: |
| A2 | 108 | 89 | 18 | 1 | 0 / 0 |
| A5 | 108 | 89 | 19 | 0 | 0 / 0 |

各平台原 ACLNN 可执行的 89 例全输出精确相等。A2 KDA fwd/bwd、GDN fwd/bwd 通过数为
29/10/26/24，A5 为 29/8/27/25。两平台 KDA bwd R=2…16 的 15 例均被原等头数策略拒绝，
其他选项错误见验证记录；失败例不移出分母，整批仍 exit 1。

模型 KDA fwd/GDN fwd/GDN bwd 两平台各 6 例精确相等、独立进程 exit 0，KDA bwd 两例
baseline error。早期 A2 批量模型写出报告后 exit 139 证据保留，后续六个成功例独立重放均
正常退出，不以文件存在掩盖异常退出。

以下为 wall 中位数 ms 和相对 Torch allocated 峰值 delta；不代替正式性能/显存验收。

| 平台 / Case | ACLNN ms | direct ms | direct/ACLNN | delta MiB |
| --- | ---: | ---: | ---: | ---: |
| A2 / KDA fwd F1 | 5.618 | 7.151 | 1.273 | -25.9 |
| A2 / KDA fwd V1 | 28.088 | 30.954 | 1.102 | -20.2 |
| A2 / GDN fwd F1 | 2.869 | 4.187 | 1.459 | -38.6 |
| A2 / GDN fwd V1 | 16.304 | 17.331 | 1.063 | -158.6 |
| A2 / GDN bwd F1 | 7.337 | 8.609 | 1.173 | -134.2 |
| A2 / GDN bwd V1 | 37.062 | 41.646 | 1.124 | -146.0 |
| A5 / KDA fwd F1 | 2.320 | 2.794 | 1.204 | -26.2 |
| A5 / KDA fwd V1 | 12.641 | 13.879 | 1.098 | -19.5 |
| A5 / GDN fwd F1 | 1.776 | 2.147 | 1.209 | -59.6 |
| A5 / GDN fwd V1 | 10.866 | 11.147 | 1.026 | -182.0 |
| A5 / GDN bwd F1 | 3.815 | 4.088 | 1.072 | -131.3 |
| A5 / GDN bwd V1 | 19.592 | 23.374 | 1.193 | +938.0 |

本地已完成生成器 12/12、比较分类 4/4、ATK 汇总 5/5、Stable runtime 22/22、Stable gates
53 通过/1 跳过，四签名与固定源码基线 AST 4/4 一致，native A2/A5 各 4 项负向通过。这些只验证
各自边界，不代表全仓通过；原 ATK 失败、静态存量和 Windows 缺 Linux 工具导致的测试错误
保留在验证记录。

| 剩余项 | 完成判据 |
| --- | --- |
| KDA bwd GVA | R=1…16 合法例可执行，hk/hv 及 dq/dk 固定序规约完整，F1/V1 R=2 通过 |
| 性能 | 四链按统一 Task Duration 聚合不劣化，公开调用开销另记 |
| 额外显存 | 同功能 delta 满足要求，输出/缓存/临时/driver 分类完整 |
| 质量 | 原 ATK、Example/ST、确定性、异步/多 stream 有真实设备结果 |
| 平台发布 | A3 及其他未覆盖项明确验证，完整 bundle/wheel 范围可复现 |
| DFX | 约束、结构化错误、状态、负向测试和接口说明闭环 |

### 2.16 V2 规则适用性与检视追踪

本次是既有实现的启动适配，下表区分新增层与原流水复用，不把“继承”记为重新证明
全部内部规则，也不把未完成性能/质量门禁记为通过。

| 规则 | 本次处理 | 追溯 |
| --- | --- | --- |
| R01、R02 | 调用层与内部 Cube/Vector 分开，原 DAG 不重排 | 2.2、2.6–2.9、2.12 |
| R03、R08、R09 | 新层片上空间 0，原平台资源沿原 tiler/模板 | 2.10，不套其他架构容量 |
| R04–R07 | 原 Fixpipe、UB/L1 驻留及 Vector→Cube 路径不变 | 原 Stage 详设、2.10 搬运表 |
| R10、R12 | 未新增 kernel 内重复搬入，Python 转换/H2D 单独计量 | 2.3、2.10.3；非全流水重新验收 |
| R11、R16、R17 | GM 引用结束以最后消费者为准，stream 保护复用 | 2.9–2.11；未来 pool 另设计 |
| R13 | 不改原 Cube/Vector 并行，物理 Stage 同流依赖 | 2.11，无新并发片上区域 |
| R14 | 保留原 GM 中转、opaque workspace 和系统前缀 | 2.10、2.12，容量非流量 |
| R15、R19 | 保留生产融合、split、重算边界 | 2.6–2.9；新融合另评审 |
| R18、R20 | hk=floor(hv/R)，不在 launcher 重选 CG/work | 2.1、2.7、2.9；KDA bwd GVA 未完成 |
| R21 | 正 gate 差值、指数前后 mask、dtype/cast、非有限值 | 2.13；独立 CPU 问题保留 |

### 2.17 实施与回退

先固定接口和同输入 baseline，再补实例构建/公开链对照，最后按 profiling 处理 Host、内存
和设备瓶颈，每轮保持输入及保存策略。当前 PR 保持草稿，以 Refs 关联四项 issue，不以局部通过关闭。

回退在新进程使用默认 aclnn 配置；direct 缺实例仍明确报错。后端和 bundle 在进程启动前确定，
不承诺在线热切换。回退提交方式与撤销 GDN 数学修复分别处理，正确公式及独立回归继续保留。

[design-rules]: ../../agents/03-方案设计.md
[review-skill]: ../../agents/skills/operator-review/SKILL.md
[architecture]: ../torch-npu-decoupled-architecture.md
[validation]: validation.md#8-公开入口-direct--原-aclnn-同输入对照2026-12-09
[results]: regression-results.json
[kda-model]: ../../../fla/ops/ascendc/kda/README.md
[gdn-model]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/README.md
[stable]: ../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py
[direct-ops]: ../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_direct_ops.py
[direct-kda]: ../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_direct_kda.py
[runtime]: ../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_direct_runtime.py
[tiling-api]: ../../../fla/ops/ascendc/common/direct_launch/tiling_api.h
[tiling-impl]: ../../../fla/ops/ascendc/common/direct_launch/tiling_api.cpp
[stage-api]: ../../../fla/ops/ascendc/common/direct_launch/stage_api.h
[generate]: ../../../fla/ops/ascendc/common/direct_launch/generate.py
[build]: ../../../fla/ops/ascendc/common/direct_launch/build.py
[bundle]: ../../../fla/ops/ascendc/common/direct_launch/build_bundle.py
[encode]: ../../../fla/ops/ascendc/common/direct_launch/encode_key.py
[launcher-readme]: ../../../fla/ops/ascendc/common/direct_launch/README.md
[compare]: ../../../tests/cann_direct_launch/compare_aclnn.py
[benchmark]: ../../../tests/cann_direct_launch/benchmark_aclnn.py
[kda-fwd-design]: ../../../fla/ops/ascendc/kda/chunk_kda_fwd/docs/design.md
[kda-prepare-design]: ../../../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/docs/design.md
[kda-fwd-finalize-design]: ../../../fla/ops/ascendc/kda/chunk_kda_fwd_finalize/docs/design.md
[kda-recompute-design]: ../../../fla/ops/ascendc/kda/chunk_kda_bwd_recompute/docs/design.md
[kda-bwd-prepare-design]: ../../../fla/ops/ascendc/kda/chunk_kda_bwd_prepare/docs/design.md
[kda-bwd-finalize-design]: ../../../fla/ops/ascendc/kda/chunk_kda_bwd_finalize/docs/design.md
[fwd-h-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/docs/design.md
[dhu-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/docs/design.md
[gdn-prepare-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/docs/design.md
[fwd-o-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/docs/design.md
[fwd-o-source]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/chunk_fwd_o.cpp
[gdn-intra-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/docs/design.md
[gdn-finalize-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/docs/design.md
