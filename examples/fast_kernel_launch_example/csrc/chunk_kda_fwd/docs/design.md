# chunk_kda_fwd Host 直调详设

方案设计规则版本：V2。接口定义与支持范围统一见 [api.md](api.md)。
本文仅说明调用方式、tiling 与资源管理的修改。

## 1. 目标

为 #675 提供独立的 KDA 正向 `<<<>>>` 调用，直接复用当前生产 Host tiler 和 kernel 源文件。
对照为原 `fla_npu.ops.ascendc.npu_chunk_kda_fwd`，使用相同输入，逐槽完整比较返回值。
两个目标模型保持 B=1、HK=16、HV=32、K=V=128、C=64：定长 T=11264；
变长 T=65536、64 条长度 1024 的序列。每个模型同时检查额外显存≤200,000,000 字节。

设备性能以 msprof `op_summary` 的 `Task Duration(us)` 判定：同一进程内交错交换两条路径
的调用顺序，一次调用中全部任务（含布局转换）求和，每条路径前 3 次预热后取 10 次均值；
相对 ACLNN 慢≤5% 视为波动。
Python 调用链另采用交错顺序的 20 轮同步计时与中位数，检测 Host 开销。
直接调用相同 kernel、原 TilingKey、blockDim 和 workspace 布局，设备任务的预期差异
集中在启动开销；Host 端通过不可变 tiling 缓存避免重复构造 SDK context。

## 2. Host 与启动适配

### 目录与职责

| 目录 | 职责 |
| --- | --- |
| csrc/chunk_kda_fwd/chunk_kda_fwd_direct.cpp | KDA 唯一 Torch 注册入口、元数据/布局/输出整理、组合调度、原 Host tiler context 与资源管理 |
| csrc/chunk_kda_fwd_prepare/chunk_kda_fwd_prepare.cpp | Prepare 的 Host 适配、dtype 分派和 A2/A5 启动 |
| csrc/chunk_fwd_h/chunk_fwd_h.cpp | H 的 Host 适配和启动 |
| csrc/chunk_kda_fwd_finalize/chunk_kda_fwd_finalize.cpp | Finalize 的 Host 适配和启动 |
| csrc/chunk_kda_fwd/chunk_kda_fwd.h | 四个内部算子的私有声明，以及原入口加载 tiling、设置系统 workspace 的启动准备 |

Prepare/H/Finalize 是 KDA 正向现有组合路径的内部依赖，各自使用独立目录。
C++ namespace 沿用现有 `ascend_ops::<算子名>` 写法：主入口为既有的
`ChunkKdaFwdDirect`，依赖分别为 `ChunkKdaFwdPrepare`、`ChunkFwdH` 和
`ChunkKdaFwdFinalize`；跨文件调用显式引用所属 namespace。
函数组织参考 `recurrent_gated_delta_rule`：Torch 入口为 `chunk_kda_fwd_npu`，
启动为 `LaunchChunk*`，执行为 `RunChunk*Kernel`，Host tiling 适配为
`CalcTilingParams`；共享资源结构仅供当前 KDA 示例内部使用。

### 工程写法与宏边界

工程参考为仓内 `recurrent_gated_delta_rule/ascend910b/recurrent_gated_delta_rule.cpp`、
`chunk_bwd_dv_local/ascend910b/chunk_bwd_dv_local.cpp` 与原 `chunk_kda_fwd_direct.cpp`。
沿用按算子划分 namespace、`*_kernel` 设备入口、`Launch*` 启动、`Run*Kernel` 执行、
`*_npu` Torch 实现和 `TORCH_LIBRARY_*` 注册的结构；dtype 实例只在内部选择。
平台仍由原 Host tiler 和编译架构决定，不引入平台别名宏或新的公共启动组件。

KDA 必须同时复用四个生产 tiler，且 Torch 与 SDK 使用不同 C++ ABI，因此保留以下局部编译适配：

| 宏 | 必要用途与范围 |
| --- | --- |
| `DIRECT_HOST_TILING` / `DIRECT_TORCH_BINDING` | 同一已有 KDA 源文件分别构建 SDK ABI 0 context 和 Torch ABI 1 入口，保留默认 OFF 原实现；仅设置在对应 CMake target 的 PRIVATE 定义中 |
| `DIRECT_KERNEL_INSTANCE` / `DIRECT_KERNEL_ENTRY` | 区分带 dtype 实例的融合/Prepare 编译和单一 H/Finalize 设备入口，控制必要头文件；不改变计算或平台选择 |
| `DIRECT_GATE_*` / `DIRECT_BETA_*` / `DIRECT_KERNEL_NAME` | 将当前生产 `DTYPE_*`、dtype 模板编码和唯一设备符号传入私有实例；符号采用 `<算子名>_kernel_g*_b*`，不增加公开 dtype 接口 |
| `CHUNK_KDA_PREPARE_RUNTIME_KEYS` / `ENABLE_CV_COMM_VIA_SSBUF` | 沿用生产 kernel 已有的 A2 Prepare runtime key 与 A5 通信编译选项 |
| `DTYPE_*` / `TILING_KEY_VAR` / `TILING_KEY_IS` | 适配原融合入口当前支持的 BF16 QKV、原 key=2 生产实现；实际 key 仍由原 Host tiler 给出并在启动前检查 |
| `GET_TILING_DATA_WITH_STRUCT` / `GetUserWorkspace` | 为原全局入口加载原始 tiling bytes、调用 SDK `SetSysWorkspaceForce`；每个源文件在生产入口 include 后立即 undef，避免影响后续代码 |

除上述复用生产入口所需的宏外，没有额外注册宏或公共封装层。共享头文件删除无用途的
`gert::TilingContext` 前置声明和重复 `TORCH_MODE` undef，直接包含自身使用的标准类型头文件。
C++ 入口根据原 ACLNN 路由的 shape 条件选择融合入口或组合入口；组合条件为支持的 BF16
场景、严格递增变长边界且 HV×NC≥4096。

### Tiling 数据路径

1. binding 将 Tensor 转为 defined、CPU 标记、dtype、shape 和数据指针；optional 输入的
   IR 索引保留原位，CPU 元数据携带实际内容。
2. SDK context 按物理输入数量与 `IrInstanceNum` 映射原输入，补齐 output dtype，
   以原 schema 的顺序和类型写入属性，调用各算子的 `Tiling4*` 函数。
3. 原 tiler 返回原始 tiling bytes、TilingKey、blockDim 与 workspace 大小。适配层不重新推导
   分核或 workspace 偏移。double 属性按原读取类型保留位表示。
4. tiling bytes 对齐后复制到当前流的设备内存；原 `chunk_kda_fwd` 的字段定义抽取为 `.def`，
   原 Host 序列化与直调普通结构共享同一字段顺序和类型。

Torch 与 CANN SDK 分别采用其要求的 C++ ABI；边界只传递基础类型、vector、variant
组成的私有描述，不跨边界传递 Torch/GE 对象或 std::string。
复用仓内已有的 `chunk_kda_fwd_direct.cpp`，不另建 KDA 主源文件。Prepare、H、Finalize
各保留一个独立目录与实现文件，另共用 KDA 的一个私有头文件。
调用方式与原有 example 一致：`import ascend_ops` 后直接调用 `torch.ops.ascend_ops.chunk_kda_fwd`；
`ascend_ops` Python 目录零 diff。KDA 保留已有文件名，新增的三个实现文件直接使用算子名。
现有 KDA 文件按编译定义选择原示例、Torch 注册、SDK context 或设备实例部分；原示例代码
逐字保留。默认 OFF 在当前配套环境的原始示例已存在构建失败，复现与限制见测试说明；
本次 ON 接口的验收范围以 API 文档为准。
SDK 部分按其 ABI 单独编译。tiling 装载和系统 workspace 设置复用同一私有头文件内的少量入口适配，
不再单独建立 kernel_entry 文件，也不改变生产 kernel 的计算逻辑。

### dtype 与启动

Host 仅暴露每个内部算子一个 dtype 无关的 Launch 函数，自动根据 Tensor dtype 选择实例。
原 kernel 的 `DTYPE_*` 宏需要在编译期实例化，因此通过同一份源文件和编译定义生成私有实例，
不为 BF16/FP32 增加公开接口或重复实现文件。

A2 Prepare 使用原 runtime key 模板，A5 使用原完整模板 ABI；H、Finalize 使用原模板 key。
全局入口适配只负责声明原 kernel 的 native launch 符号、加载原 tiling 结构及设置系统 workspace。
计算部分直接 include 原生产源文件，`op_kernel` 目录零 diff。编译参数与原目标架构一致。

### 缓存、显存与流

缓存 key 包含算子名、设备、流、全部输入输出 descriptor、属性，以及 CPU 元数据的实际字节。
缓存最多 128 项；缓存仅持有不可变 tiling 与 CPU 元数据快照及设备副本，不持有调用方设备输入。
相同 shape、不同序列边界必须产生不同计划。首次 NPU 调用时由 C++ 向 Python atexit 注册缓存清理，保留在 NPU 退出前释放设备缓存的顺序，
无需新增 Python 封装文件。

workspace 每次独立分配，不与其它在途调用共享。OpCommand 回调捕获输入、输出、workspace
和 CachedTiling 的拥有者，防止异步队列尚未提交时对象提前销毁。
入口在输入设备 guard 下取得当前流，元数据复制与原生启动使用同一流。
不增加额外整块 workspace 清零或设备同步。

## 3. 验证与验收

精度使用用户指定的原 ACLNN 调用方式。所有可比较用例检查 12 槽位的 None、shape、dtype、
有限值和全部元素，要求 `rtol=0, atol=0`。ACLNN 自身拒绝或返回非有限值的用例记录基线原因；
若空序列返回不稳定，先重复相同基线调用证实，再单独记录。

测试覆盖三组固定种子、全部 head ratio 和 g/beta 类型组合、四种布局、尾块、空序列、
初始状态、保存输出组合、元数据更新、独立流、异常拦截以及原始模型。
验收证据统一归档在 [测试说明](../../../tests/chunk_kda_fwd/README.md)，不提交日志和二进制。
