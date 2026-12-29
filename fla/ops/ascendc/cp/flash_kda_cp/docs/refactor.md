# A3 前向重构约束

冻结对照为 989d05a。保留外部 Python 默认值、ACLNN 形参顺序、C ABI、算术和同步语义。
每次对比使用相同输入、同一分区和相同流配额。分别检查两种布局的总耗时、CP 分组与慢例。
20 组和 24 组是资源验证档位，启动宽度由各 Rank 可用配额决定。编译期的固定银行数只描述
工作区上界。前缀窗口上限仍为 16 Ki token。

| 依赖边 | 不变量 |
|---|---|
| Python → ACLNN | 类型、轴序、可选初末态、布局、掩码在所有参与者上语义一致 |
| ACLNN → 会话 | 初态按段对齐，按需注册末态及 14 个缓存。绑定缓存区分分区、扩展路径和折返点 |
| 会话 → 规划器 | 先协商可用组上限，清零借用的 B 矩阵，所有 Rank 使用同一全局边界 |
| 规划器 → Kernel | 元数据按字编码，方向相关分片和常规私有段角色分别解释 |
| 发射 → 工作区 | 模板选择与编译对象一一核验，通道地址跨轮次稳定 |
| 调度 → 通信 | 发票、通知、读者完成与槽位复用顺序不变 |
| 调度 → 计算 | 维持 Prepare、摘要、合并与输出的浮点顺序和事件配对 |

## 结构与读码顺序

```mermaid
flowchart TD
  A["Python · session / context / kda"] --> B["ACLNN 参数检查与单输出或双输出注册"]
  B --> C["Host 会话 · 拓扑与资源协商 · 绑定缓存"]
  C --> D{"分片描述"}
  D -->|常规 Contiguous| E["BuildPlan · partition → cost → selection → multiroot"]
  D -->|Zigzag 或 Extended| F["BuildZigzag · 单向或折返 · SlicePlan"]
  E --> G["Segment 表与 View"]
  F --> G
  C --> H["Workspace · 固定区 · 对称区 · 可选缓存"]
  G --> I["Launch · 模板 Key 与变体分发"]
  H --> I
  J["variants.def"] --> K["variants.py 校验声明与构建顺序"]
  J --> L["Variant 与 VisitVariant"]
  K --> I
  L --> I
  I --> M["schedule · Direct / Paired / Columns / Scan / MR / Slice / Zigzag"]
  M --> N["compute · Prepare / Summary / Combine / Recurrence"]
  M --> O["communication · SHMEM / Ready / Ack / 本地会合"]
  N --> P["按本地 token 顺序返回输出及可选分段末态"]
```

先从 `torch_custom/fla_npu/fla_npu/cp/kda.py` 读输入与初态语义，再沿 `_native.py` 进入
`op_host/op_api/aclnn_flash_kda_cp_fwd.cpp`。下面的路径相对于算子目录。

| 要确认的问题 | 从哪里读 | 检查点 |
|---|---|---|
| 分区及初末态如何影响缓存 | `op_host/op_api/flash_kda_cp.cpp` | 资源协商后确定可用组数。绑定同时区分扩展和状态 I/O，参数位变化会标记元数据需要更新 |
| 怎样选路 | `op_host/plan.cpp`、`planner/` | 同一全局边界和拓扑决定选路。直接递推、前缀通信、拓扑和 MR 分开计价，单位是工作量 |
| 分片如何跨端传递 | `op_host/planner/segments.inc`、`op_kernel/metadata.h` | 字段偏移由编译期断言锁定，非对齐长度保留真实边界 |
| 申请了哪些内存 | `op_host/workspace.h` | 分开统计本地工作区、对称堆和额外缓存。可选扩展失败时保留有界重算 |
| 为什么命中某个内核 | `op_host/variants.def`、`variant_traits.h`、`launch.cpp`、`launch_extended.cpp` | 五维模板，18 个普通实例、4 个扩展实例与 4 个视图或缓存实例，后两类分别编译 |
| 谁消费了哪个槽位 | `op_kernel/state_channel.h`、`communication/` | 票号、发布、消费、归还和重用必须闭合 |
| 数学计算在哪里 | `op_kernel/compute/`、`op_kernel/prepare/arch22/` | 类型化 Prepare、摘要与合并、逐段输出和末态写回 |
| 怎样看执行顺序 | `op_kernel/schedule/` | 从 scan、columns、zigzag 或 slice 入口跟到相应计算和通信调用 |

### 元数据约定

每段有五个 32 位字，依次是本地起点、开区间终点、上游 PE、下游 PE 和角色。常规 Scan
用角色记录私有段归属或条带。定向路径用它标记前半、后半或折返点。边界用 -1 表示，
同卡折返用 -2 标记。不要在定向路径将角色解释成空闲组编号。头部含三个固定字、64 个段描述及
QK 分组、选项、scale 和 bound，共 327 个字，后跟变长的通信信息。

Contiguous 的扩展调用只有一个逻辑分片。Zigzag 每卡存放全局等长分片 r 和 2P−1−r，
总长度必须能被 2P 整除。中点两边属于同一请求且无需状态 I/O 时，可以合并本地折返点。
若需要状态 I/O，保留两个描述和本地依赖。恰在中点结束的请求与下一条请求没有状态依赖。
切分策略和定向通道层数在 Host 分字段表示，分别传入原有 Kernel 参数位置。

### 扩展与同步约定

* Gate 和 beta 分别支持 BF16 与 FP32。是否应用 sigmoid 由输入语义决定。bias 在原始门控路径使用。
  Extended 保留 bias 的 UB 区与负 beta 和广播区互不重叠。
* 初态是全局请求表或本地起始段表。续段沿用前驱，屏蔽项通过选择零值隔离 NaN。
  只在请求起点注入一次初态。末态按本地段输出，KV 和 VK 的行列含义必须跟随输入参数。
  不要求末态时，ACLNN 仅注册一个输出。
* 发送者先完成载荷再发布 Ready。接收者等相应票号，在所有必要读取结束后归还 Ack。
  对应槽位收到归还后才能覆盖。远端凭据和核内事件各有生命周期。MR 的正反向根、折返和本地信号有独立地址。
  Prefix 末读者、切分协作与跨 Head 复用顺序保持不变。
* 每个 `.inc` 文件由标注的聚合文件引入。保留原翻译单元、模板可见性和源声明次序，
  降低重构改变内联和事件调度的风险。独立编译片段会缺少对应模板和命名空间。

### 验证入口

先用 Python 执行 `op_host/variants.py --check`，再用 C++17 构建
`tests/atk/flash_kda_cp/test_variants.cpp`，包含 Host 目录和 CANN 头文件目录。
`test_contract.cpp`、`test_plan.cpp`、`test_small_plan.cpp` 和
`test_zigzag_plan.cpp` 各自与 `op_host/plan.cpp` 链接，不关闭断言。
`op_host/build.sh` 接受独立构建输出目录。冻结版和候选版分别构建并使用自身的 Python 包与动态库。

`test_extended.py` 的 40full 覆盖解析输入、状态串联和自然顺序 FP64 参考，
40perm 使用非顺序 PE，40jointperm 组合门控类型、bias、状态、变长及轴序。
grid 模式读取给定形状清单。令 Q 和 K 为第 7 维的单位向量，门控对数为零，
beta 在标记处为一，其他位置为零。每个 token 的期望结果由当前请求内最近的标记决定，
首个标记之前为零。该解析检查逐元素精确比较。随机检查另行对照冻结版并报告 FP64 误差，
不作为 ATK 双标杆的结论。
