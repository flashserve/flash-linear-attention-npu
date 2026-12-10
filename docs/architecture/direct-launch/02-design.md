# KDA / GDN `<<<>>>` 启动适配差异详设

> **接口定义在前：**[四个公开签名、默认值、返回槽位及内部 C ABI](01-interface.md)。
>
> 方案设计规则版本：`V2`。按 [03-方案设计.md][design-rules] 的既有算子修改路由，
> 只描述本次差异；Stage 划分、计算图、分核及片上资源继续以各算子原设计为准。
> 实现依据：`1a190a7d1f58fcc49bf41b6eba9cc03817125b29`；文档修订日期：2026-12-10。

## 1. 目标与变更范围

四个公开入口接入 `<<<>>>` 启动：[#675 KDA fwd](https://github.com/flashserve/flash-linear-attention-npu/issues/675)、
[#676 KDA bwd](https://github.com/flashserve/flash-linear-attention-npu/issues/676)、
[#677 GDN fwd](https://github.com/flashserve/flash-linear-attention-npu/issues/677)、
[#678 GDN bwd](https://github.com/flashserve/flash-linear-attention-npu/issues/678)。

**Stage 划分和原有执行依赖没有变化，启动迁移本身不改变计算公式。**
因此本文不重复原 Stage 表、GEMM/递推公式、CG 分核推导、L1/UB/L0 地址图或全序列容量表。
原设计入口为 [KDA fwd][kda-fwd-design]、[KDA bwd][kda-bwd-design]、
GDN 前向的 [Prepare][gdn-prepare-design] / [H][gdn-h-design] / [O][gdn-o-design]，
以及 [GDN bwd][gdn-bwd-design]。

本分支另含一项实际计算修复：GDN 合法因果位置的 gate 差值曾被错误截为非正值。
该修复仅在 2.7 记录前后差异，不展开其余未修改公式。

本次启动适配的变化是：在现有 Python 参数整理后，增加内部调度、生产 tiler 桥接、
显式二进制实例选择及原始地址启动。Python 仍使用现有 wheel、torch_npu 和生产 OPP；
新增 native 边界只依赖 CANN，不链接 ATen、torch_npu C++ ABI 或 CPython。
共享运行时的约束见 [解耦架构说明][architecture]。

## 2. 启动适配差异详设

### 2.1 调用边界与代码职责

原公开接口由进程配置 `FLA_NPU_KERNEL_LAUNCH=aclnn/direct` 选择提交方式，默认 ACLNN。
`_stable._op` 在原操作缓存查找前识别四个入口，direct 时延迟导入内部实现。
公开函数的签名、默认值、返回项和 Stable schema 沿用 [接口定义](01-interface.md)。

```text
现有 Python 参数整理
  → direct 内部调度
  → 原生产 tiler 返回 blockDim / key / tiling / workspace
  → manifest 选择已编译实例
  → CANN C ABI 传原顺序地址并以 <<<>>> 提交
```

| 新增 / 修改位置 | 本次职责 |
| --- | --- |
| [`_stable.py`][stable] | 为四个操作增加进程后端分派，保留默认 ACLNN |
| [`_direct_ops.py`][direct-ops]、[`_direct_kda.py`][direct-kda] | 将原调度需要的分配、布局、optional 和输出组装接到 direct runtime |
| [`_direct_runtime.py`][runtime] | ctypes 元数据、tiling 上传、实例加载、current stream 和异步生命周期 |
| [`tiling_api.cpp`][tiling-impl] | 用 CANN ContextBuilder 调用生产 tiler |
| [`generate.py`][generate]、[`stage_api.h`][stage-api] | 生成原设备函数体的 launcher，检查 envelope/key 后直接提交 |
| [`build.py`][build]、[`build_bundle.py`][bundle] | 原生编译、wire ABI 检查和显式 bundle 发布 |

### 2.2 原调度语义在新边界的适配

下表只记录跨越新 native 边界时必须保留的处理，不重新定义计算阶段。

| 适配点 | 实现要求 |
| --- | --- |
| KDA fwd 原路径选择 | 保留原 V1/V2 和 A5 split 条件、输出档位及调用顺序；dense V1 直接消费原 BSND/BNSD，packed 才做必要转换 |
| KDA bwd 缓存 | 有成对 rstd 时 q/k 已是 head-major norm 缓存；raw_g、beta、dO 按原混合布局协议传递，不能统一再转一次 |
| GDN dtype/layout | g/beta/dO 按原生产链整理；QKV 梯度缓冲与 QKV 同 dtype，标量梯度先按公共 gate dtype 接收再转回 |
| 状态方向 | 保留原 K-first/V-first 转换位置；A2 FwdO 使用其原输出约定，不能直接套其他平台布局 |
| optional 与返回 | 保留设备参数位置；未请求输出按原 tiler/实例传占位或 nullptr；公开 None、别名及输入更新不改变 |

现有总接口的参数限制仍会在进入 direct 前生效。特别是 KDA bwd 的 R>1 当前被原策略拒绝，
本次启动适配没有补齐其 HK/HV 分离，不能把该范围记为迁移通过。

### 2.3 生产 tiling 桥接

Python 通过内部 `FlaDirectTile` 传递 Tensor descriptor、按序属性和调用方 Host buffer。
仅 CPU 序列元数据通过 host_values 供 tiler 读取，普通设备输入只提供 shape/dtype。
桥接实现的关键处理如下。

1. 加载实际生产 `libcust_opmaster_rt2.0.so`，取得原 tiling 函数；不能用缺少生产函数的注册 stub。
2. 通过 IR instance count 表达 optional 的逻辑位置；physical 输入只对 present 项递增，
   缺失输入不会移动后续逻辑参数。
3. 保留原属性顺序与类型。CANN 9.2 ContextBuilder 无 double overload 时，用 memcpy
   保留原 double 的八字节 payload 供原 tiler 读取，不做数值 cast。
4. 对每个输出显式设置 dtype，处理 CANN 9.2 builder 可能遗漏非首个输出 dtype 的情况。
5. 返回原 tiler 的 blockDim、TilingKey、raw tiling 和完整 workspace 容量，包含系统前缀。

registry 和 ContextBuilder 由进程 mutex 串行保护，异常出口使用 RAII 释放；设备启动不持锁。
错误文本为 thread_local，Python 在返回后立即复制。架构路由使用原生
`GetCurNpuArch()==DAV_2201/DAV_3510`；SoC 名仅用于 CANN platform 创建。

当前 bundle 编译为 BF16 主输入、C64 实例。旧 numeric key 未必编码主 dtype，桥先拒绝
非 BF16 和非 C64，防止误选二进制；其他业务约束继续由生产 tiler 判断。
descriptor/envelope 字段、容量及返回码见 [接口定义](01-interface.md) 与 [tiling_api.h][tiling-api]。

### 2.4 实例选择、生成与构建

runtime 从 `FLA_NPU_DIRECT_LIBRARY_PATH` 读取 bundle，缺省为包内 direct 目录。
生产 tiler 路径优先取 `FLA_NPU_DIRECT_TILING_LIBRARY`，否则取 manifest。
每次 tiling 后按下面的完整 identity 精确选择实例：

```text
stage_name : npu_arch : actual_tiling_key : beta_compile_dtype : raw_g_compile_dtype
```

key 必须来自本次原 tiler；beta/raw_g 后缀补充旧 numeric key 的编译类型差异。
缺失实例明确报错，不尝试其他 key、架构或静默 ACLNN 回退。CDLL 句柄按文件缓存；
当前没有 tiling cache、metadata cache 或缺失实例 JIT。

生成器从明确登记的原入口提取签名和函数体，包含原 helper，生成文件只作构建产物。
多个架构入口显式登记 index/count；源码入口数变化时构建失败。模板 key 使用当前 CANN
编码器生成，numeric key 限定登记集合。保留 task type 推导所需的原声明及 dtype 宏；
`TORCH_MODE` 下排除冲突的 OPP 入口，不改变设备计算。

build.py 以原生 bisheng、`--cce-auto-sync=off` 和目标架构编译，校验 plain tiling 的
sizeof/offset 与原 wire 一致。build_bundle.py 按 JSON 编译所有请求实例，全部成功后
发布 manifest，记录文件、配置及 SHA256。使用新目录构建后切换，避免运行时原地覆盖。
当前为显式实例集合，未声明完整 wheel 覆盖；runtime 不逐次核对库 SHA。
可复现命令见 [构建说明][launcher-readme]。

### 2.5 stream 提交与设备地址生命周期

launcher 只借用调用方地址。Host envelope/地址数组保活到 C 函数返回；设备 Tensor、
tiling 和 workspace 则必须保活到 stream 消费结束。每次物理调用采用以下新边界协议：

```text
info, payload = 原生产 tiler(metadata, attrs)
library = manifest 精确匹配(info, compile_dtype)
device_args = CPU metadata 按需复制到设备，保留所有 optional 槽
stream = 普通 current-stream accessor             # 先提交已有 Torch 转换/拷贝
tiling = 上传 payload
workspace = 分配 max(1, info.workspace_bytes)
raw_stream = 普通 current-stream accessor         # 先提交 tiling 上传
launcher(envelope, 原顺序地址, workspace, tiling, raw_stream)
record_stream(全部非空设备参数、tiling、workspace)
```

普通 `.npu_stream` accessor 保证 raw launch 不越过 torch_npu 的提交队列。
launcher 校验 envelope、参数个数和固定 key 后，仅执行 `<<<>>>`，不分配、不拷贝、不同步。
返回 0 表示执行了提交表达式，设备是否成功仍由后续 stream/event 完成状态确认。

record_stream 防止 allocator 提前复用内存，不替代跨 stream 数据依赖。调用者在其他流
生产输入时仍须建立 wait/event。当前没有完整多 stream、图捕获或混合多设备验收；
manifest/arch/库缓存为进程单例，后端环境配置也不是线程局部配置。

### 2.6 新增临时量与引用释放

原 workspace 作为 opaque 区域按 tiler 返回容量分配，新增层不重新规划内部 offset/bank。
各中间 Tensor 仍独立分配，当前没有跨调用 workspace pool 或新的片上地址复用。

| 本次内存处理 | 分配 / 最后消费与释放 |
| --- | --- |
| device tiling、workspace | 每次 launch 分配，登记当前 stream，引用结束后由 allocator 等设备消费完成再复用 |
| CPU metadata 设备副本 | 仅在本次入口需要时复制，同样登记 stream |
| KDA 无用布局副本 | 直接从 shape 读维度，删除未被实际路径消费的全量副本 |
| GDN bwd u | 原 FwdH 消费提交后结束 Python 引用 |
| GDN bwd w、dv_local | 原 Dhu 消费提交后结束 Python 引用 |

释放引用以真实最后消费者为准，不改变设备执行顺序。公开返回量和缓存仍由原契约决定。
这些处理能减少额外活跃量，但不能据此宣称满足 200M：当前 Torch allocated 统计含公开输出、
不含 driver 分配，需同功能、同保存策略比较 direct−ACLNN 的峰值增量，详见 [验证记录][validation]。

### 2.7 分支中实际修改的计算：GDN gate 截断修复

该项是原实现修复，独立于 `<<<>>>` 迁移。令 Δ 为原代码使用的 gate 差值，具体符号方向
和 scale 仍沿各路径原定义，仅记录发生变化的局部执行序列：

| 位置 | 修改前 | 修改后 |
| --- | --- | --- |
| GDN output epilogue 的有效因果位置 | `exp(min(Δ,0))` 将合法正差值截为 0 | 使用原 `exp(Δ)`，保留正差值 |
| 无效未来位置 | 对截断值做指数后再清零 | 指数前按因果 mask 安全化，指数后仍清零 |
| A2 bwd Finalize 的 dq/WY 项 | 相同错误正值截断 | 删除截断，保留原 scale-bearing mask、cast、地址和事件 |

受影响实现为 [A2 output epilogue][gdn-o-a2]、[A5 output epilogue][gdn-o-a5]、
[通用 output epilogue][gdn-o-common] 以及 A2 Finalize 的 [dq][gdn-dq-a2] / [WY][gdn-wy-a2]。
它没有增减 Stage，也没有改变融合边界。两后端使用同一修复版本做迁移对照；公式修复的
独立 CPU/ATK 结果和历史未解决精度问题继续保留在 [验证记录][validation] 中。

### 2.8 差异验证与待完成项

泛化精度以原 ACLNN 公开调用为基准：同一份输入分别克隆，反向共享一次 ACLNN 前向
缓存。核对全部返回槽的数量、shape/dtype/None、有限值、完整数值、别名和输入更新。
默认 rtol=atol=0；双方均 NaN/Inf 也失败，不放宽原 ATK 值域或阈值。

保存 comparison.json、完整 tensors.pt、输入及构建哈希。状态区分 PASS、MISMATCH、
BASELINE_ERROR、DIRECT_ERROR、PREPARE_ERROR，任一非 PASS 都令批量 exit 1。
详细矩阵、复现命令和所有原始结论统一放在 [测试说明][test-readme]、[验证记录][validation]
及 [机器可读结果][results]，不在方案里重复测量表。

模型验收仍使用 F1（B1/HK16/HV32/T11264）和 V1（packed T65536、64×1024 序列），
K=V128、C64；两平台分别与原 ACLNN 同输入、同保存策略比较。正式性能以 msprof
op_summary 的 Task Duration(us) 按一次公开调用全部目标 kernel 固定聚合，包含实际选择的
split/重算及必要数据整理，剔除预热并保存任务关联。现有 warmup 3、采样 10 的 wall/event
与 allocated 仅为观察，不能替代正式验收。

目前 A2/A5 各尝试 108 例，原 ACLNN 可执行的各 89 例全输出精确相等；剩余原接口或
缓存准备错误未计通过。六个可执行模型例各平台均通过，KDA bwd 两模型例仍被原 R=2
限制拒绝。性能回退、A5 GDN bwd V1 额外显存约 938 MiB、KDA bwd GVA、完整 ATK/
Example/ST、确定性及多 stream 尚未闭环。PR 保持草稿。

新增桥的 native 负向用例覆盖 FP16/FP32 主输入、C32 和 capacity0；其他参数 DFX 及
结构化错误仍待补全。调用方回退在新进程选择默认 ACLNN，direct 缺实例保持明确报错。

[design-rules]: ../../agents/03-方案设计.md
[architecture]: ../torch-npu-decoupled-architecture.md
[validation]: validation.md#8-公开入口-direct--原-aclnn-同输入对照2026-12-09
[results]: regression-results.json
[kda-fwd-design]: ../../../fla/ops/ascendc/kda/chunk_kda_fwd/docs/design.md
[kda-bwd-design]: ../../../fla/ops/ascendc/kda/chunk_kda_bwd/docs/design.md
[gdn-prepare-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/docs/design.md
[gdn-h-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/docs/design.md
[gdn-o-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/docs/design.md
[gdn-bwd-design]: ../../../fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd/docs/design.md
[stable]: ../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py
[direct-ops]: ../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_direct_ops.py
[direct-kda]: ../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_direct_kda.py
[runtime]: ../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_direct_runtime.py
[tiling-impl]: ../../../fla/ops/ascendc/common/direct_launch/tiling_api.cpp
[tiling-api]: ../../../fla/ops/ascendc/common/direct_launch/tiling_api.h
[generate]: ../../../fla/ops/ascendc/common/direct_launch/generate.py
[stage-api]: ../../../fla/ops/ascendc/common/direct_launch/stage_api.h
[build]: ../../../fla/ops/ascendc/common/direct_launch/build.py
[bundle]: ../../../fla/ops/ascendc/common/direct_launch/build_bundle.py
[launcher-readme]: ../../../fla/ops/ascendc/common/direct_launch/README.md
[test-readme]: ../../../tests/cann_direct_launch/README.md
[gdn-o-a2]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch22/stages/fwd_o/op_kernel/epilogue/block/block_epilogue_gdn_fwdo_qkmask.hpp
[gdn-o-a5]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/operators/chunk_fwd_o/op_kernel/arch35/epilogue/block/block_epilogue_gdn_fwdo_qkmask.hpp
[gdn-o-common]: ../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/operators/chunk_fwd_o/op_kernel/epilogue/block/block_epilogue_gdn_fwdo_qkmask.hpp
[gdn-dq-a2]: ../../../fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch22/dq/chunk_bwd_dqkwg_vector.h
[gdn-wy-a2]: ../../../fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch22/wy/prepare_wy_repr_bwd_vector.h
