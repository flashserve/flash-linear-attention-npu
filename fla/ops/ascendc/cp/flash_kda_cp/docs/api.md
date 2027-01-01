# Flash KDA CP 前向接口（A3）

算子提供独立的 C++ Host 动态库，可通过 Python、ACLNN 或原有 [C ABI](../op_host/op_api/flash_kda_cp.h) 调用。每个进程绑定一个设备、一条流和一个 SHMEM 会话。张量接口支持 Contiguous 和 Zigzag，裸指针接口支持连续等长切分。

## 构建

加载 A3 的 CANN 开发环境，设置 `SHMEM_ROOT` 指向已构建的 SHMEM v1.7.0 源码目录，设置 `OUT` 为输出目录。在算子目录执行以下命令。

```bash
bash op_host/build.sh "$OUT"
```

在输出目录下使用 `include/flash_kda_cp.h` 和 `lib/libflash_kda_cp.so`。运行时动态链接器须能找到 CANN 和 SHMEM 依赖库。

## 原有 C ABI 的输入与输出

CP 为逻辑 Rank 数，HV 为头数，T 为每个 Rank 的 token 数。所有张量由调用方分配，必须在绑定设备上连续存储。批量固定为 1，Q、K、V 的头数相同，每头维度为 128。

| 参数 | 类型 | 每卡形状 | 含义 |
| --- | --- | --- | --- |
| `q`、`k`、`v` | BF16 | `[1, HV, T, 128]` | 查询、键、值 |
| `g` | BF16 | `[1, HV, T, 128]` | 未激活的逐通道门值 |
| `beta` | BF16 | `[1, HV, T]` | 未激活的更新系数 |
| `aLog` | FP32 | `[HV]` | 每头的对数衰减参数 |
| `output` | BF16 | `[1, T, HV, 128]` | 输出，序列维在头维之前 |

算子内部对 Q、K 做 L2 归一化（分母为 `sqrt(sum(x²) + 1e-6)`），查询缩放系数为 `1/sqrt(128)`。Safe Gate 的对数衰减为 `-5 × sigmoid(exp(aLog) × g)`，更新系数为 `sigmoid(beta)`。调用前无需自行激活。

## 拓扑与序列边界

- `FlashKdaCpTopology` 的 `world` 为 CP，取值 2～128。`rank` 为本进程的逻辑编号。`rankToPe` 是 0 到 CP−1 的排列，`hostByPe` 按 PE 给出非负主机编号。两个数组均有 CP 项。
- `FlashKdaCpShape` 的 `heads` 为 HV，取 1～128 间任意整数。`tokens` 为正的 int32 值 T。全局长度按 int64 计算，实际可用长度受显存和同步超时约束。
- `cuSeqlens` 是严格递增的 int64 全局边界数组，`boundaryCount` 是数组元素数。Dense 使用 `[0, CP × T]`，Packed 依次给出所有序列的起止边界。Rank r 持有区间 `[r × T, (r + 1) × T)`，每个非空交集形成一个本地段。跨卡的同一序列延续状态，新序列从零状态开始。

## 会话与错误处理

Open 读取物理 Cube、Vector 数量，以及可用的设备和流配额。每个 PE 先取各项有效正限额与物理数量的最小值，再按 min(Cube, floor(Vector / 2)) 得到本地 MIX 组上限。Open 在初始化期间交换上限，所有 PE 按最小值规划，同时受会话对称区的固定槽位容量约束。物理规格查询失败或没有可用组时返回 -3。整个会话使用同一条流并保持限额不变，调整配额前先关闭会话。

Prepare 返回的 groups 是实际发射宽度，可能小于会话预算。新增路径 FLASH_KDA_CP_SLICE（9）按时间切分单个 Head，此时 groups 除以 HV 即为每个 Head 的时间分区数。它复用现有工作区，无需在上层重排张量。旧路径编号保持不变。


各 Rank 使用相同的拓扑映射、全局形状、边界和调用顺序。拓扑和边界数组放在 Host，分别在 Open、Prepare 返回后即可释放。

1. 绑定设备，调用 `FlashKdaCpOpen(&topology, endpoint, stream)`。所有参与者使用同一 SHMEM 引导地址，`stream` 为已创建的非空 aclrtStream。
2. 调用 `FlashKdaCpPrepare(&shape, &info)`。形状或序列边界变化时重新调用。准备失败后，旧计划失效。
3. 调用 `FlashKdaCpForward(q, k, v, g, beta, aLog, output)`。同一计划可连续异步发射。调用方保证输入已在绑定流上就绪或按流顺序可用，并保持缓冲区有效直至执行完成。裸指针不携带类型与容量信息。
4. 在消费输出前，同步绑定流并调用 `FlashKdaCpCheck()`。未同步时，Check 只检查已完成的发射。
5. 调用 `FlashKdaCpClose()` 等待绑定流并释放资源。切换设备、流或通信组前先关闭会话。

所有接口返回 0 表示本次调用成功。Forward 返回 0 仅表示提交成功。若发生异步错误，丢弃未确认的输出，各 Rank 协调关闭并重建会话。

`FlashKdaCpInfo` 返回路径编号 `route`、段次序标志 `localFirst`、发射组数 `groups`、当前 PE 启用的辅助工作区数 `helpers`，以及按字节计的本地与对称工作区大小 `localBytes`、`symmetricBytes`。当本地没有辅助任务时 helpers 可以为零，不能据此反推计划的主组数。两种 C3 路径共用编号 1，具体分发见[设计方案](design.md)。

[精度与性能结果](validation.md)

## 与 A5 对齐的张量入口

公开 Python 入口位于 `fla_npu.cp`。将当前源码包及其依赖加入 Python 搜索路径，将本次构建的库加入动态链接路径，或将 `FLASH_KDA_CP_LIB` 指向该库。构建要求 CANN 提供 `op::AddDirectInvokeTask`、`libnnopbase` 和 `libopapi`。各进程先绑定本地设备并初始化分布式进程组。多机按主机连续排列 rank，显式传入每主机参与 CP 的进程数。可用 `BOOTSTRAP` 指定组内同一 SHMEM 引导地址。

```python
import torch
from fla_npu.cp import create_flash_kda_cp_session, build_flash_kda_cp_context, flash_kda_cp

with create_flash_kda_cp_session(
    cp_group=group, num_heads=128, local_world_size=local_size, strict_agree=True,
) as session:
    ctx = build_flash_kda_cp_context(cu_seqlens, session=session, tokens_per_rank=t)
    result = flash_kda_cp(
        q, k, v, g, beta, cp_context=ctx, layout="BNSD", A_log=a_log,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.0,
    )
    session.check_completion()
    out = result.out
```

- Dense 可省略 `cu_seqlens`，传 `session` 和每卡长度。Packed 传全局边界，可用 `cu_seqlens_cpu` 提供 CPU 镜像。默认按各 rank 输入一致的契约执行，`strict_agree=True` 开启跨 rank 校验。
- 从 Q 和 V 分别推导 H、HV。Q/K 的头维是 H，V、g、beta、A_log 和输出的头维是 HV。要求 `1 <= H <= HV`、`HV % H == 0`，HV 不超过 Session 容量和 128。第 h 个值头使用第 `h // (HV // H)` 个 Q/K 头。所有路由都直接读原始 Q/K。
- 支持 BSND（默认）、BNSD、TND、NTD。beta 省略最后一维。输出固定为 BSND 或 TND。五个输入支持正步长切片和转置。按步长从小到大排序时，每个非单例轴的步长必须覆盖前面所有轴的存储跨度。拒绝广播重叠、负步长和不满足上述约束的视图。
- 默认传入对数域 g 和有效 beta，不执行归一化。三个变换参数独立控制归一化、门控和 sigmoid。原始门控提供负下界时采用 Safe Gate，下界在 [-5, 0) 内，省略 A_log 等价于零。未指定下界时使用 Softplus，须给出 A_log。默认缩放为 `128**-0.5`。
- Q/K/V 为 BF16，g 和 beta 可分别选择 BF16 或 FP32。支持可选的初末状态。可保存前向缓存。尚未提供 CP 反向、负特征值模式和图捕获。

### ACLNN 两阶段调用

使用 [与 A5 同签名的头文件](../op_host/op_api/aclnn_flash_kda_cp_fwd.h)。先用原有 `FlashKdaCpOpen` 在绑定流建立 A3 会话，再调用 `aclnnFlashKdaCpFwdGetWorkspaceSize`，按返回字节数分配工作区，调用 `aclnnFlashKdaCpFwd`。完成检查和关闭会话同上。A3、A5 需各自构造通信上下文，不可跨平台传递内部数据。

A3 的 `commContext` 为连续设备 INT64 全局边界向量，`localCuSeqlens` 为连续设备 INT32 本地边界向量。pre/post 各为长度 1 的 aclIntArray，指定首段向前、末段向后跨越的 rank 数。使用连续分区时 partitionLayout、frontNumSeqs 置零，未传初态时 globalSeqStart 置零，epoch 为正 INT32 值，exchangeMode 使用 0、2、5 或 6，实际路径由 A3 计划决定。普通推理除 out 和可选的 finalState 外，其余输出置空。其他模式按下表传连续设备张量。

首次绑定或更换边界时同步绑定流，校验边界并建立全局计划。同一对边界缓冲区按只读对象复用。**直接调用 ACLNN 时，在下一对边界成功绑定、显式 Prepare 或 Close 之前，须持有当前两块缓冲区，禁止原地改值或释放后复用地址。** Python 自动持有当前绑定。提交后仍需遵循流上的输入输出生命周期。切换扩展模板或状态分段方式会重新绑定计划。H、缩放和激活参数随发射更新。

## Zigzag

在所有 Rank 上使用同一个全局自然顺序的前缀和。调用方将 Q、K、V、门控和 beta 按相同方式分片。

```python
ctx = build_flash_kda_cp_context(cu_seqlens, session=session, partition_layout="zigzag")
out = flash_kda_cp(q, k, v, g, beta, cp_context=ctx, layout="NTD", **options).out
```

设 P 为 CP 大小，T 为全局 token 数。要求 T 能被 2P 整除，分片宽度 W = T / (2P) 且 W > 0。按自然顺序给 2P 个分片从零编号，Rank r 的本地顺序是 r、2P−1−r。两个分片内部均按 token 递增排列。输出与本地输入同序。W 可以不对齐 32 或 64。全局序列边界必须从零开始且严格递增。两个分片各自统计非空交集，再合计本地段数。即使前后段来自同一序列，也要给出切点。

以 CP4、T=32 为例，8 个分片各 4 个 token。Rank 0 持有 [0,4) 和 [28,32)，Rank 3 持有 [12,16) 和 [16,20)。若 16 不是请求边界，Rank 3 本地传递状态。若 16 恰好结束一个请求，后一请求使用自己的初态，未指定时为零。其他 Rank 的两半即使属于同一请求也不能在本地直接相接。

ACLNN 将 partitionLayout 设为 1，frontNumSeqs 为前半段的段数，localCuSeqlens 只包含一次本地半段切点。pre 和 post 各为长度 2 的数组，以 2P 个逻辑分片为单位，分别记录两半的前驱和后继跨度。默认 partitionLayout=0 保留连续分片语义。旧版 C 形状接口只处理连续分片。

折返点保留两个独立的计块起点。普通推理可以融合相邻计算。请求初态、末态或缓存时，必须保留所需的逻辑段边界。

## 扩展张量输入与状态

g 和 beta 分别接受 BF16 或 FP32，四种组合均可。Q/K/V 和 out 保持 BF16。
类型不决定是否激活。仅在 use_beta_sigmoid_in_kernel 开启时做一次 sigmoid。
use_gate_in_kernel 关闭时，传入的是对数衰减。原始 C 裸指针接口仍只支持 BF16。

原始门控可提供同设备连续 FP32 dt_bias，形状为 [HV,128] 或 [HV*128]。
偏置在门控激活前按通道相加。预计算 log 衰减时忽略 dt_bias，与 A5 Python 一致。

### 初态

全组统一提供或省略 initial_state。FP32 连续 [N,HV,128,128] 按全局请求或本卡
新请求排列，允许没有本地起点。可选 has_initial_state 为设备 bool 向量，可独立
按全局或本地新请求给出。关闭的行按零处理。续段只继承前驱，包括本卡折返。
ACLNN 使用逐本地逻辑段对齐的初态，或为连续分片传入覆盖本地段的全局初态与
globalSeqStart 偏移。Zigzag 原生入口要求段对齐、偏移为 0。旧 C 入口不传状态。

### 末状态与轴序

output_final_state=True 时返回 FP32 final_state，第一维按 local_seg_seq_ids 排列，
包含所有本地逻辑段（折返点两段分别给出）。仅 local_seg_is_final 为真的行是全局
请求末状态。state_v_first=True 将外部初态与末态的末两轴从 KV 改成 VK。
内部状态和跨卡传输保持 KV。未请求时 final_state 为 None，不分配状态输出。

在连续分片下，本卡的开头可能是上一卡的续段。Zigzag 的两个半段都可能由续段开头。
本卡新请求按前半段、后半段内的自然顺序排列。无起点的卡可传形状 [0,HV,128,128]
的本地初态。全局初态与本地掩码可以混用，反之亦可。关闭的掩码可屏蔽含 NaN 的输入。
状态和掩码不得与输出共享存储。所有参与者应约定一致的 dtype、激活方式、初态有无、
轴序和输出请求。strict_agree=True 可在提交前检查这些选项。

每个状态矩阵为 64 KiB。请求末态时另需 S×HV×64 KiB 的输出，S 为本地逻辑段数。
掩码或分片位置需要重新对齐时，Python 可能临时申请同等大小的缓冲区。
例如 S=64、HV=128 时每份 512 MiB。会话基础估算不含这些张量，末态另列。

## C64 与前向缓存

每个本地逻辑段独立按 64 行向上取整。T 表示本卡 token 数，S 为本地段数，C 为各段块数之和。
例如 33 与 31 两段共有两块。Zigzag 两半各 65 行时共有四块。两种分区均要求 S ≤ 本地有效 token 数，Zigzag 两半合计。
64 是每卡内联计划的描述符容量。任一 Rank 超出时全组使用索引计划。
段数在容量内、私有段较多或长链带短私有段时也可使用索引计划。两种表示均保持原始段序和分段计块。
全局边界个数必须能用正 INT32 表示，本地长度上限为 INT32_MAX − 64。可用规模还受设备内存及通信时限限制。
估算状态内存时请提供实际 num_segments 和 num_chunks，省略段数时按每个 token 一段估算。
A5 仍按 C32 计数，两端的块缓存不可直接交换。

返回值固定为 16 字段。普通推理的 14 个缓存字段为 `None`。推理时可以单独传
`return_intermediate_states=True` 获取 h。训练前向要求启用梯度、未进入推理模式，
且 Q、K、V、g、beta 或实际生效的 A_log、dt_bias 至少一项需要梯度。Session 的
`enable_training` 不强制打开保存。训练默认采用重计算模式，允许额外请求 h。
`disable_recompute=True` 仅在训练前向生效，其他情况报错。所有输出与计算图分离。

| 条件 | 字段 | 类型与形状 |
|---|---|---|
| 中间态或全量缓存 | h | BF16 [C,HV,128,128]，本地段内按块升序，更新前的入口 |
| 训练 | H0 | FP32 [N,HV,128,128]，含续段从前驱收到的状态 |
| 训练 | aqk、akk | BF16 [1,HV,T,64]，因果打分和单位下三角逆，尾列补零 |
| 训练且执行归一化 | q_hat、k_hat | BF16 [1,H,T,128] |
| 同上 | q_rstd、k_rstd | FP32 [1,H,T] |
| 训练且执行 sigmoid | beta_eff | FP32 [1,HV,T] |
| 全量缓存 | gk | FP32 [1,HV,T,128]，块内累计的对数衰减 |
| 全量缓存 | w、qg、kg、v_new | BF16 [1,HV,T,128]，正号 W、缩放后 Q、相对块末的 K、校正后 V |

Contiguous 无初态时 N=1，其他段从零开始。显式提供初态或使用 Zigzag 时 N=S，
以保留前后两半可能不同的续段入口。H0 和 h 与末态使用相同的 KV/VK 约定。
ACLNN 以 H0 是否存在区分训练，独立检查所有可选指针、类型、形状与本地分块数。
输入、输出和不同输出间不得别名写入。原 C 裸指针入口仍只用于普通推理。

## Session 选项和资源

`fla_npu.cp` 与 `fla_npu.ops.ascendc` 提供相同的 Python 主入口。A3 使用独立的
SHMEM 库，打开会话时核对 ABI、库摘要与各 Rank 参数。仅支持 eager 和同一创建流。
`session.check_completion()` 会同步绑定流再检查状态，裸 C 的 `FlashKdaCpCheck` 仍仅轮询。
使用 `with` 可在正常或异常退出时关闭会话，重复关闭安全。跨 Rank 调用顺序必须相同。

省略 `local_world_size` 时按主机标识和可见设备序号排列 PE，逻辑 Rank 顺序不变。
容器无法正确反映物理主机时，按主机连续排列 Rank 并显式传入每机规模。底层 C 接口可指定完整映射。
这一步不探测链路带宽。重复构造 Context 复用最近一对相同的全局与本地只读边界。
不得原地改写返回的边界。不同 Rank 应保持一致的布局、步长路径、激活、缓存和状态选项，
推荐启用 `strict_agree=True` 在提交前检查。

`config=FlashKdaCpSessionConfig(...)` 与同名独立参数二选一。engine 接受 None、auto、shmem。
不具备 A3 等价实现的 A5 专用控制参数会报错。

| exchange_mode | A3 行为 |
|---|---|
| None 或 auto | 普通推理和保存缓存时，均根据分片、可用核数、Head 波次、序列跨度及保存模式选择接力、倍增、多根树或时间切分 |
| intra_direct_relay | 单机 C1 接力，允许保存缓存 |
| ptp_scan_em | 倍增扫描，支持保存缓存 |
| hierarchical_scan | 满足多根树条件时用多根树，否则倍增，支持保存缓存 |

`multiroot=True/False` 在 auto 下分别选择分层扫描或倍增，不能和相矛盾的协议同时传入。
`max_cache_mb` 为 64 至 8192 的整数，限制可选的扫描额外缓存，超出时保留有界重算。
该参数不限制必要的工作区和调用方要求保存的输出。
索引计划可选择 C1、DB、MR 或 Slice。私有段独立按长度和 Head 分配。
同一请求的协议由全组决定。其他独立短段不参与长链的最小切片长度计算。
可选任务表每个本地段占 8 字节，会话按峰值复用。C 入口另存一份 INT32 本地边界。
这两项和调用者持有的上下文不在基础工作区估算内。
`estimate_flash_kda_cp_memory_bytes` 按 `enable_training`、`disable_recompute`、
`return_intermediate_states`、归一化与 sigmoid 选项分别计算 `out_bytes`、
`final_state_bytes` 和 `cache_bytes`。建议传入实际 `qk_heads`、`num_segments`、
`num_chunks`、`partition_layout`、`has_initial_state` 和 `output_final_state`。
缺少分段信息时给出保守估计。`total_with_outputs_bytes` 包含会话增长峰值及一份结果，
不含用户输入、框架分配对齐、临时掩码对齐、其他在途结果和运行时开销。
