# fla_npu 的 PyTorch / torch_npu 解耦设计

本文回答三个问题：为什么旧交付方式会让 wheel 数量膨胀；`fla_npu` 如何把构建期版本绑定迁移为运行时能力依赖；不再默认使用 `torch_npu` dispatcher 后，原路径提供的易用性和正确性能力如何补回。

本文面向第一次接触自定义算子交付的开发者。**PyTorch**、**torch_npu**、**CANN**、**ABI**、**ELF**、**dispatcher**、**backend**、**mutation** 等术语的通俗解释统一放在[附录 A：依赖基础与术语表](#附录-a依赖基础与术语表)。第一次遇到不熟悉的词，可以先跳到附录查询。

## 1. 我们遇到了什么问题

### 1.1 同一份算子为什么要重复出包

旧方案使用 **PyTorch C++ extension** 和 torch_npu dispatcher 桥接自定义 Ascend C 算子。典型调用链如下：

```text
Python 用户代码
  -> torch.ops.npu.<op>
  -> custom_aclnn_extension_lib*.so
  -> libtorch / ATen / c10 / libtorch_npu
  -> libcust_opapi.so 中的 aclnn* 接口
  -> CANN runtime
  -> NPU kernel
```

`custom_aclnn_extension_lib*.so` 是这条链路的 ABI 汇合点。它由 `CppExtension` 编译，包含 op-plugin 生成的参数适配和 dispatcher 注册代码，并在编译或加载时依赖以下环境：

| 被绑定的环境 | 为什么会绑定 | 环境变化后的常见结果 |
| --- | --- | --- |
| Python minor 版本 | CPython extension 带 `cp39`、`cp310`、`cp311` 等标签和 ABI | wheel 无法安装或扩展无法加载 |
| torch 版本 | 扩展 include/link ATen、c10、libtorch，并使用对应 dispatcher 约定 | `undefined symbol`、schema 注册失败或行为不一致 |
| torch_npu 版本 | 扩展依赖 op-plugin 生成代码、`libtorch_npu.so` 和 NPU dispatcher | 注册失败、符号不匹配或旧补丁行为被带入 |
| gcc / libstdc++ | C++ extension 固化 C++ 标准库 ABI 和编译器符号约定 | `GLIBCXX_* not found` 或 `cxx11abi` 不匹配 |
| host 架构 | ELF 机器码只能在对应 CPU 架构加载 | aarch64 与 x86_64 需要分别构建 |

因此，包数量近似为：

```text
包数量 ~= SoC 数量
        x host 架构数量
        x torch 版本数量
        x torch_npu 版本数量
        x Python minor 版本数量
        x C++ ABI 组合数量
```

例如仅支持 3 种 SoC、2 种 host 架构、5 个 torch 版本和 3 个 Python 版本，理论组合就已达到 90 个；再加入 torch_npu 和 C++ ABI 差异，发布、测试和回归成本会继续扩大。

![旧路径的版本依赖与新路径的解耦边界](../assets/fla-npu-version-dependency.svg)

### 1.2 真正需要解决的不是“有没有依赖”

自定义 NPU 算子不可能完全没有依赖。它仍然需要 torch tensor、NPU 设备管理、CANN runtime 和对应 SoC 的 kernel。真正的问题是：**不应为了调用一个稳定的 C 接口，把构建机器上的整套 PyTorch、torch_npu、CPython 和 C++ ABI 固化进 wheel。**

本仓的目标不是让任意 torch 与任意 torch_npu 自动兼容，也不是用 Python 替代 CANN，而是：

- 默认 wheel 不包含 PyTorch C++ extension。
- launcher 构建优先使用仓内 vendored `torch/csrc/stable` 头，并链接已安装 torch 的 `libtorch_cpu` / `libc10` / `libtorch` 以解析 C ABI shim。torch include 仅作后备；不使用 torch_npu 代码生成或 CPython 扩展构建。
- torch 和 torch_npu 只需在目标环境中共同提供可用的 Ascend PyTorch NPU 运行时能力。
- 调用稳定的 `aclnn*` C 接口：默认走一层 Stable-ABI 适配层（`libfla_npu_stable.so`，只依赖 `torch/csrc/stable` 的 C 面），它注册进 torch dispatcher，但不绑 CPython ABI、也不调用 libtorch C++ 接口；Stable 是唯一执行后端。
- 用运行时能力探测和真实测试矩阵证明兼容范围，而不是用构建环境版本号锁死范围。

## 2. 如何完成解耦

### 2.1 核心方法：把依赖放回正确阶段

解耦的核心不是删除依赖，而是把依赖拆成两类：

- **构建期依赖**：生成目标 SoC 的 OPP、op_api 动态库和 wheel 时必须存在。
- **运行期依赖**：用户真正调用算子时，由目标 Python 环境提供。

旧路径在构建期同时引入 CANN、PyTorch、torch_npu、CPython 和 C++ ABI。新路径的构建期使用 CANN、C++ 编译工具、vendored Stable 头文件和 torch 链接库；torch tensor、NPU device、current stream、autograd 和可选图编译能力改为运行时读取，由适配层在运行期对接 torch 的 dispatcher。

### 2.2 组件关系和上下游边界

下图把构建期和运行期放在同一张 UML 风格组件图中。实线箭头表示实际调用或产物输入，虚线表示可选能力适配，红色隔离框表示默认构建明确不引入的组件。

![fla_npu 构建期与运行期组件关系](../assets/fla-npu-build-runtime-components.svg)

图中的关键边界如下：

| 组件 | 上游输入 | 下游输出或调用 | 是否进入默认 wheel 构建 ABI |
| --- | --- | --- | --- |
| CANN 构建工具链 | Ascend C kernel、op_host、tiling、op_api 源码 | OPP vendor 树、`libcust_opapi.so`、kernel object 和配置 | 是 |
| wheel 组装器 | 纯 Python wrapper、Triton Python 源码、OPP vendor 树 | `py3-none-<platform>` wheel | 是，但不编译 CPython/PyTorch extension |
| torch Python tensor API | 目标环境中的 tensor 对象 | data pointer、shape、stride、dtype、device、输出分配 | 否，运行时读取 |
| Ascend PyTorch NPU 运行时能力 | 通常由目标环境中的 torch_npu 提供 | NPU allocator、device guard、current stream 和 NPU tensor 执行能力 | 否，运行时读取 |
| Stable-ABI 适配层 `libfla_npu_stable.so` | Python wrapper 整理后的参数，经 boxed schema 进入 C++ | `aclnn*GetWorkspaceSize` / `aclnn*` C 调用 | 是，但只对 `torch/csrc/stable` 的 C 面，不绑 CPython / libtorch C++ ABI |
| wheel 内嵌 OPP | 构建期生成的 op_api、op_host、tiling 和 kernel | CANN runtime 可发现、可加载的自定义算子 | 作为数据和动态库随 wheel 交付 |
| CANN runtime / driver | aclnn executor、workspace、stream、OPP 注册信息 | 在指定 NPU stream 上 enqueue kernel | 否，由目标机器提供 |
| torch autograd / `torch.library` / compiler | 用户选择的训练或图编译能力 | 可选正反向、schema、FakeTensor 和图捕获 | 否，按需在运行时适配 |

### 2.3 哪些内容不再进入默认构建

| 旧构建步骤 | 新构建步骤 | 解耦效果 |
| --- | --- | --- |
| 运行 torchnpugen / op-plugin 生成 C++ dispatcher 代码 | 已删除代码生成入口和 legacy 配置 | 不绑定 torch_npu 生成代码和注册机制 |
| `CppExtension` include/link ATen、c10、libtorch、libtorch_npu | 已删除该扩展构建 | 不绑定 torch minor、torch_npu 和 C++ ABI |
| 生成 `custom_aclnn_extension_lib*.so` 并由 `torch.ops.load_library()` 加载 | 只加载 `libfla_npu_stable.so`：同样走 `load_library()`，但它是普通共享库，不是 CPython extension | 不绑定 CPython extension ABI，也不绑定 libtorch C++ ABI |
| wheel tag 携带 `cp311`、平台和 C++ ABI 信息 | wheel tag 为 `py3-none-<platform>`：平台照实写，Python 与 ABI 留空 | 同一 host/SoC wheel 可覆盖多个 Python minor 和已验证框架组合 |
| 每次框架升级重新编译桥接扩展 | 运行时做 capability probe 和测试 | 框架升级不再天然要求重编 OPP wheel |

legacy 扩展构建、加载及 `torch.ops.npu` 注册已删除；`install_torch_npu_ops_compat()` 仍可显式安装调用 Stable 的纯 Python 别名。`FLA_NPU_BUILD_LEGACY_EXTENSION=1` 会报错，旧调用方必须迁移到 `fla_npu.ops.ascendc`。

### 2.4 依赖在哪个阶段确定

![依赖确定阶段](../assets/fla-npu-dependency-lifecycle.svg)

| 阶段 | 此时确定的内容 | 此时不应确定的内容 |
| --- | --- | --- |
| CANN 构建 | SoC、kernel 二进制、op_host、tiling、op_api C ABI、host 架构 | 目标环境的 torch、torch_npu、Python minor 和 C++ ABI |
| wheel 组装 | 包版本、Python wrapper、Triton 源码映射、内嵌 OPP vendor 树 | torch / torch_npu C++ 头文件和 dispatcher 生成代码 |
| `pip install` | `python_requires`、安装目标 `site-packages`、wheel 内容落盘 | torch 与 torch_npu 是否配套、NPU 是否可执行 |
| `import fla_npu` | CANN 环境、包内 OPP、CANN/custom opapi 句柄和必需动态符号；适配层在首次调用时再由 `load_library()` 加载并比对构建戳 | 具体 tensor、device、stream 和 autograd 行为 |
| 首次 Ascend C 调用 | tensor metadata、目标 device、device guard、current stream、workspace、mutation 清单 | 构建机器上的 torch / torch_npu 版本 |
| 首次 autograd / 图编译 | forward/backward 语义、版本计数、可选 `torch.library`、FakeTensor 和 compiler 能力 | torch_npu derivatives 生成和 C++ dispatcher ABI |
| 发布验证 | 声明支持的 Python、torch、torch_npu、host 和 SoC 组合 | 未实际验证的理论兼容组合 |

### 2.5 默认运行时调用链

一次 `from fla_npu.ops.ascendc import op` 调用按以下顺序执行：

1. root import 验证 CANN 环境，只从当前 Python 包固定路径定位 custom OPP。
2. runtime 以 `RTLD_LOCAL | RTLD_NOW | RTLD_NODELETE` 先加载 CANN `libopapi.so`，再通过绝对路径加载包内 `libcust_opapi.so`。
3. runtime 保存 `[custom, CANN]` 两个句柄，后续逐句柄查找符号；同名 `aclnn*` 命中 custom，custom 没有的基础符号回退到 CANN。
4. 公共入口只解析 `_stable.py` 中的同名 wrapper；当前 38 个公开入口全部要求 Stable 实现。launcher 缺失、构建戳缺失/不匹配或注册缺失直接报错。`stable_coverage.py` 检查公开 API 到编译入口的覆盖，`stable_ctypes_fallbacks.py` 作为禁用旧后端的源码门禁保留文件名。
5. 适配层路径：`_stable.py` 的真签名 wrapper 把参数整理成 dispatcher 认识的形式（`_host_ints` 把 host int 数组转成 CPU int64 tensor、`_char_code` 把 layout 字符串转 int code），调用 `torch.ops.fla_npu_stable.<op>`。
6. `boxed_adapter<run_<op>>` 按 `kSchema_<op>` 从 boxed 栈上取出每个参数（`to<Tensor>` 消费栈引用），交给 `run_<op>`。
7. `run_<op>` 按输出 shape 规则分配输出，再由一条 `FLA_STABLE_EXEC` 完成：从第一个 NPU 输入的 meta 推出 workspace 设备、解析 `aclnn*` 符号、建 RAII holder（aclTensor / aclIntArray / 字符串 / 标量，活到 launch 之后）、调用 `<aclnnOp>GetWorkspaceSize`、在该设备上分配 workspace、调用 `<aclnnOp>(workspace, size, executor, stream)`。
8. 下发方式由库自己决定：解析得到 torch_npu 任务队列入口时把描述符交给队列（与 vLLM 的 `EXEC_NPU_CMD` 同路），否则内联直投。`stream` 由 `_current_stream_ptr()` 每次现取，用哪把 accessor 与下发方式配对，**不缓存**。
9. 返回：`boxed_adapter` 把输出按返回值类型打回 boxed 栈（`Tensor?` 走 boxed optional）；输出 tensor 由返回值和调用方持有，workspace 在调用线程的帧内释放、由 caching allocator 按 stream 顺序复用，descriptor 在 launch 提交后销毁。

Python ctypes 执行后端已删除；标准库 `ctypes.CDLL` 仍可用于加载动态库和读取能力/构建戳，不构成第二条算子执行路径。

当前路径不查找 `torch.ops.npu.<op>`，也不加载 `custom_aclnn_extension_lib*.so`。适配层是 `torch.ops.load_library()` 加载的普通共享库：它用到 dispatcher，但不是 CPython extension。

支持 wheel overlay 的 launcher 在加载和指纹检查后，通过 `fla_npu_stable_register(namespace, paths)`
显式注册 `StableLibrary` schema/impl，并绑定选定的 OPP 库列表。base 与增量层使用不同 dispatcher
命名空间，因此允许同名公共入口具有不同 schema；公共 wrapper 负责选择对应层。
适配层和 OPP 独立保存。run 只更新 OPP，wheel 包同时更新声明的适配层入口和 OPP。
后安装的同类组件优先，每次从已生效的组合继承，通过兼容性检查后原子切换，失败返回非零。
OPP 列表保留历史增量，按最新→较早→base 逐符号查找，与 CANN 的 vendor 顺序一致；
同名符号按首个提供者检查 ABI，不因不匹配跳过该包。适配层也按新到旧保留列表，
每个公共入口选择第一个声明它的 wheel；各 wheel 的 Python 模块和 Stable dispatcher 命名空间隔离。
只对实际选中的入口做 ABI 配对，未声明的入口继续回落较早适配层及 base。
各 launcher 按 active 组合绑定同一 OPP 来源顺序，不从自己的 wheel 目录推断 OPP。直接调用
`torch.ops.load_library()` 不再等于完成注册。安装和兼容边界见 [Wheel 增量安装指南](../Wheel增量安装指南.md)。

### 2.6 wheel 中实际交付什么

```text
site-packages/
  fla_npu/
    __init__.py
    libfla_npu_stable.so
    ops/
      ascendc/
        __init__.py
        _stable.py
        _stable_hash.py
        _argument_utils.py
        _kda_policy.py
      triton/
        __init__.py
        triton_core/
    opp/
      vendors/
        config.ini
        fla_npu_transformer/
          bin/set_env.bash
          op_api/lib/libcust_opapi.so
          op_api/include/...
          op_impl/ai_core/tbe/op_host/...
          op_impl/ai_core/tbe/op_tiling/...
          op_impl/ai_core/tbe/kernel/...
          op_proto/...
```

`fla_npu` 不在多个 OPP 中做运行时选择。custom OPP 的唯一合法位置是当前导入包的
`fla_npu/opp/vendors/fla_npu_transformer`，FLA opapi 保持在该 vendor 的标准
`op_api/lib/libcust_opapi.so` 位置。runtime 从当前导入模块的 `__file__` 推导并校验
包内绝对路径，再直接加载该文件。`FLA_NPU_OPP_PATH`、
`ASCEND_CUSTOM_OPP_PATH`、`ASCEND_OPP_PATH` 以及 CANN 的 `vendors` 目录都不能改变
FLA custom opapi 句柄来源。

root import 只把包内 OPP root/vendor 前置到 `ASCEND_CUSTOM_OPP_PATH`，供 FLA
host、tiling 和 kernel 发现；不把包内 `op_api/lib` 加入 `LD_LIBRARY_PATH`，也不改写
调用方已有的 CANN 动态库搜索路径。因此 `torch_npu.ops.*`、
`cann-ops-transformer.ops.*` 等通用入口继续从调用方 source 的 CANN vendor 环境
选择自己的库，不会通过通用动态库搜索命中 FLA 包内文件。
`FLA_NPU_OP_API_LIB` 只记录 FLA 实际加载的包内绝对路径，用于诊断，不参与定位。

`import fla_npu` 会先验证调用方已经 source CANN `set_env.sh`，再加载 CANN 和包内
custom opapi。CANN 环境、包内 OPP 或动态库不满足要求时，import 直接失败。root
import 不会因此导入 `torch`、`torch_npu` 或注册 legacy dispatcher。

加载顺序与符号优先级是两个独立概念：CANN 句柄先创建，确保基础 runtime 先完成
初始化；符号解析时却按 custom、CANN 的句柄顺序查找，保证同名 `aclnn*` 使用 custom
实现。两个库均使用 `RTLD_LOCAL`，不会把内部 C++/STL 符号放进进程全局符号域，
从而避免另一个 opapi 库错误绑定这些同名实现。

该设计以“同进程内所有 opapi 使用方都遵守 `RTLD_LOCAL`”为前提。如果其他组件
预先用 `RTLD_GLOBAL` 加载 custom opapi，符号已经进入全局域，局部句柄无法撤销其
影响；这种非局部加载不在本方案支持范围内。

包内 `libcust_opapi.so` 保留标准文件名，但构建时不写 ELF `DT_SONAME`。这样 FLA
通过绝对路径加载后，动态链接器不会把它登记成通用的 `libcust_opapi.so`；后续
`torch_npu` 或 CANN 入口按自己的 vendor 路径加载同名库时，不会复用 FLA 的对象。
外部程序继续可以用 `-lcust_opapi` 链接，生成的 `DT_NEEDED` 仍是标准文件名。
自定义 OPP 不得提供 `libopapi.so`，该名字属于 CANN runtime。runtime 会删除旧版本
安装器遗留且与 `libcust_opapi.so` 相邻的别名；如果目录不可写，则停止加载并提示
手工清理，避免动态链接器命中错误的自定义库。

### 2.7 解耦后仍然保留的运行时依赖

| 运行时依赖 | 为什么仍需要 | 如何验证正确性 |
| --- | --- | --- |
| torch Python tensor API | 承载 NPU 内存、shape、stride、dtype、device 和输出 tensor | capability probe + 单算子测试 |
| Ascend PyTorch NPU 运行时能力 | 创建 NPU tensor、分配内存、管理 device 和 current stream | torch / torch_npu 配套 smoke + 多卡测试 |
| ACL / aclrt / aclnn | 创建 descriptor、executor、workspace 并发射算子 | 动态符号检查 + 真实调用 |
| wheel 内嵌 OPP | 提供自定义 op_api、op_host、tiling 和 kernel | 打包完整性检查 + SoC 构建测试 |
| Triton Ascend | 只服务 `fla_npu.ops.triton` 的 JIT 算子 | 独立版本检查 + JIT smoke |

因此，tag 里的 `none` 只表示 Python 层没有 CPython extension ABI；平台部分（`linux_aarch64` / `linux_x86_64`）是照实写的，SoC 由文件名里的 build tag（`910b`、`950`）区分。发布范围仍以真实测试矩阵为准。

## 3. 原路径提供了什么，解耦后少了什么

### 3.1 原组件的职责

| 原组件 | 原本提供的能力 | 解耦后的状态 | 能力类别 |
| --- | --- | --- | --- |
| `custom_aclnn_extension_lib*.so` | 把 torch tensor 转为 aclnn 参数；承接 C++ dispatcher 调用 | 构建和加载入口已删除；由 Stable-ABI 适配层完成 | 基础调用 |
| dispatcher schema | 可声明参数、返回值、alias、inplace mutation 和默认值；只有 schema 写准确才生效 | 适配层用 `StableLibrary` 显式注册 `kSchema_<op>`，schema 对 dispatcher 可见；Python `MUTATED_ARGUMENTS` 继续管理 eager 状态更新契约 | 功能正确性 |
| Ascend PyTorch NPU 运行时能力（通常由 torch_npu 提供） | NPU device 注册、allocator、device guard、stream、NPU dispatch key 等运行时能力 | 仍由目标环境提供，但 fla_npu 不默认 import torch_npu，也不链接其 C++ ABI | 功能正确性 |
| torch_npu derivatives / dispatcher autograd | 自动把 forward 和 backward 注册到 autograd | 默认不使用；改由 Python 公共入口绑定 | 易用性 |
| dispatcher 的 FakeTensor / functionalization 接入 | 帮助 `torch.compile`、`torch.export` 和图变换理解算子 | schema 有了，但没有 FakeTensor / functionalization 实现，图编译仍不能直接吃；按需补 Python `torch.library` adapter | 易用性 + 正确性 |
| dispatcher autocast / vmap 注册 | 自动混合精度和向量化批处理扩展点 | 默认缺失；有需求的算子按需注册 | 易用性 |
| torch ops 命名空间 | `torch.ops.npu.<op>` 统一调用入口 | 旧兼容入口已删除；使用 `fla_npu.ops.ascendc.<op>` | 易用性 |
| CANN op_api / OPP | aclnn 两段式接口、op_host、tiling、kernel 注册和执行 | 完整保留并随 wheel 交付 | 基础调用 + 正确性 |

### 3.2 两类能力要用不同方法补回

**易用性能力**解决“用户是否容易调用”：

- 稳定 import 路径。
- forward/backward 自动绑定。
- 旧 API 的迁移说明与已删除模式的明确报错。
- 可选 `torch.compile`、`torch.export`、autocast 和 vmap 集成。

这些能力主要在 Python 公共入口或可选 `torch.library` adapter 中恢复，不应为了方便再次引入 PyTorch C++ extension。

**功能正确性能力**解决“结果和状态是否真的正确”：

- 输入输出 alias 与 inplace mutation 是否对 PyTorch 可见。
- 多卡进程是否选择了正确 device 和 stream。
- 外部异步任务队列是否与 current stream 正确集成。
- workspace、输出和 helper tensor 是否活到 kernel 消费完成。
- NZ 等 ACL 私有格式是否被完整透传。
- 适配层的参数是否与 aclnn C ABI 一致（schema、适配函数、aclnn 三方顺序由 `op_abi_parity.py` / `op_abi_validate.py` 对着 OPP 头文件对拍）。

这些能力必须由公共 runtime、算子 wrapper、schema 和测试共同保证，不能依靠文档约定或调用方“碰巧正确”。

## 4. 易用性能力如何补回

### 4.1 稳定、可发现的 Python 入口

新代码统一使用：

```python
from fla_npu.ops.ascendc import chunk_fwd_o
from fla_npu.ops.triton import chunk_local_cumsum
```

`fla_npu.ops.ascendc.__init__` 维护公开名字、raw op 和高层 wrapper 的映射。默认后端是 `csrc/` 编出的适配层：C++ 适配一个算子一个文件，写在 `csrc/src/stable_<op>.cpp`，Python 真签名 wrapper 放在 `_stable.py`；纯参数工具放在 `_argument_utils.py`，公共 descriptor/workspace 逻辑放在 `csrc/include/stable/`。独立算子开发者只需要写自己那一个算子的适配，公共 runtime 不用复制。

### 4.2 自动求导

解耦后不使用 torch_npu derivatives 生成。高层入口通过 Python `torch.autograd.Function` 绑定 forward/backward：

1. raw forward / raw backward 按 aclnn ABI 实现：仅通过适配层（`csrc/src/stable_<op>.cpp` + `_stable.py`）。
2. `BACKWARD_OPS` 记录 forward 与 backward 的对应关系。
3. 高层 wrapper 根据 run mode、optional 参数和 `requires_grad` 判断是否能安全绑定。
4. forward 使用 `save_for_backward` 保存反向真正需要的 tensor。
5. backward 直接调用对应的 backward op（同样默认走适配层），并按 forward 参数数量返回梯度或 `None`。

只有具备明确数学梯度、不会破坏状态语义的模式才能自动绑定。decode、可变状态更新或没有定义梯度的模式必须停留在 raw/eager 路径，不能为了“支持 autograd”伪造 backward。

### 4.3 `torch.compile` 和 `torch.export`

适配层把算子注册进 dispatcher，schema 和 mutation 对编译器可见，但没有 FakeTensor / functionalization / autograd 公式，所以还不能直接宣称 fullgraph compile/export 安全。需要图编译时，在算子外面再套一层纯 Python `torch.library.custom_op`：

- functional op 使用 `mutates_args=()`，所有返回 tensor 必须是新值。
- mutable op 准确列出 `mutates_args={"cache_name"}`。
- 返回 tensor 的算子注册 FakeTensor 实现。
- 需要训练时注册可追踪的 autograd 公式。
- 使用 `torch.library.opcheck` 检查 schema、FakeTensor、autograd 和 AOT/functionalization 行为。

这会使用 PyTorch 的 Python dispatcher 能力，但不会生成或链接 PyTorch C++ extension，因此不会重新引入 torch/torch_npu C++ ABI 绑定。当前默认路径只承诺 eager 行为；完成上述适配和测试的算子才能声明图编译支持。

### 4.4 autocast、vmap 和其他 Python 扩展点

这些能力不是所有算子的默认需求：

- dtype 由算子固定控制时，可以在高层 wrapper 明确转换或注册 autocast rule。
- 算子具备可批处理语义时，可以注册 vmap rule。
- 需要 tensor subclass 或 TorchDispatchMode 时，优先在 `torch.library` 层适配。

每增加一种扩展点，都必须进入对应 torch 版本测试矩阵；不能仅凭注册成功宣称数值和状态语义正确。

### 4.5 旧调用方迁移

旧 `load_legacy_torch_ops()` 及 legacy 扩展已删除；`install_torch_npu_ops_compat()` 保留为纯 Python 别名安装器，全部调用 Stable。
调用方和仓内测试统一使用 `fla_npu.ops.ascendc`；完整迁移表见[兼容与迁移指南](../兼容与迁移指南.md)。

## 5. 功能正确性能力如何保证

### 5.1 alias、inplace mutation 和 cache 状态

dispatcher schema 可以用 `Tensor(a!)` 表示某个 tensor 会被原地修改，并通过 alias 标记表达返回值与输入共享 storage。适配层用 `StableLibrary` 把算子注册进 dispatcher，所以 schema 里写下的这些标记 dispatcher 能看到（`npu_recurrent_gated_delta_rule` / `npu_recurrent_kda` 的 state 就是这么标的）；未在 schema 中声明的状态修改仍需通过下面的 wrapper 契约补齐。

![状态修改的 wrapper 契约](../assets/fla-npu-mutation-contract.svg)

wrapper 必须明确选择以下一种语义：

| 语义 | 适用场景 | 正确性要求 |
| --- | --- | --- |
| Functional | 不修改输入，输出为新 tensor | 输出不与输入 alias；需要入图时提供 FakeTensor |
| Eager mutable | cache/state 更新，只要求 eager 推理 | 声明 mutated args；拒绝状态 tensor 求梯度；launch 后推进 version counter；未适配时产生 graph break |
| Compiler-visible mutable | cache/state 更新且需要图编译 | 使用 `torch.library.custom_op` 和准确 `mutates_args`；返回值不隐式 alias 输入；执行 `opcheck` 和 eager/compile 状态对比 |
| Functional state | 训练或导出需要显式状态流 | 不修改输入 cache，返回 `(y, new_state)`；新旧状态不 alias |

当前 `causal_conv1d` 的 `conv_states` 以及 `recurrent_gated_delta_rule` 的 `state` 都会被原地修改。适配层的 schema 已经把对应参数标成 `Tensor(a!)`，公共入口另外用 `MUTATED_ARGUMENTS` 登记这些参数，拒绝状态 tensor 设置 `requires_grad=True`，并在 launch 成功后推进 version counter。这补齐了 eager autograd 的版本检查；schema 对 dispatcher 可见，但还没有 FakeTensor / functionalization 实现，所以还不能作为 compiler-visible op 直接入图。

`ctx.mark_dirty()` 只服务正确实现的 `torch.autograd.Function`，不能替代 mutation schema，也不能让 `torch.compile` 看见绕过 dispatcher 的写入。

### 5.2 多卡 device 处理

每次 aclnn 调用都遵守以下规则：

1. 目标 NPU device 由输入/输出的 device meta 决定：适配层在 `acl_meta.h` 里直接读 tensor 的
   `device_type` / `device_index`。
2. 所有输入和输出必须位于同一 device；不隐式跨卡拷贝。
3. workspace 按目标 device 分配：适配层把 meta 里的 `device_type` / `device_index` 直接交给分配接口。
4. stream 不做进程级缓存：适配层由 `_stable.py::_current_stream_ptr()` 每次现取当前 device 的 raw
   stream。
5. 适配层 descriptor 直接从 tensor meta 构造；调用方须保证当前 device 和输入所在 device 一致。

因此，输入在 `npu:2` 时算子就在 `npu:2` 上执行。多卡场景请在调用前把当前 device 设为目标设备
（`torch.npu.set_device()` 或 guard），适配层取的是当前 device 的 stream。跨卡输入必须由调用方提前搬运。

### 5.3 外部异步任务队列与 stream 集成

fla_npu 不给每个算子增加 `stream=` 参数，而是遵循目标 device 的 current stream 约定：

```python
stream = torch.npu.current_stream(target_device)
stream_ptr = int(stream.npu_stream)
```

外部 executor 需要在调用 fla_npu 前，把自己的 ACL stream 设置为目标 device 的 current stream。之后 fla_npu 会把 aclnn kernel enqueue 到同一 stream。

> **Stable stream 选择**：上述代码表达调用方的 current stream 约定。实际由 `_stable.py` 按
> **下发方式**选 accessor：launch 交给 torch_npu task queue 时用 `_npu_getCurrentRawStreamNoWait`
> （不排空队列，顺序由队列保证），内联直投时退回 `_npu_getCurrentRawStream`（先排空队列，保证
> 内联 kernel 不掉到已入队任务前面）。两者的 stream 语义相同，差别只在要不要等待队列排空——
> 用错只是性能问题（vLLM 下 +40~80 ms/step），不会改变 stream 归属。详见
> `适配层接入指南.md` §7。

数据依赖分两种情况：

- 同一 stream：依赖 FIFO enqueue 顺序，不需要全局 synchronize。
- 不同 stream：调用方或外部 executor 必须 record/wait event，建立 producer-consumer 关系。

如果外部框架无法把自己的 stream 暴露为 `torch.npu.current_stream(device)`，应在 `_stable.py` 的 stream provider 中统一适配 或上下文管理器，不能给每个算子各自增加一套 stream 参数。

#### 流资源配额

准备和发射分别在实际执行该阶段的线程上检查 AIC、AIV 配额。两项配额都与目标流
一致时，直接调用 ACLNN，保留框架已有的资源绑定。旧版 CANN 缺少配额接口时也
沿用直接调用路径。

CANN 可以查询当前线程可用的核数，但没有返回外层绑定流句柄的配套接口。
当配额不一致时，提交线程复用自己的辅助线程，在同一 ACL context 中绑定目标流、
完成本次 ACLNN 调用并解绑。提交线程等到该阶段返回才继续，设备侧仍在原流上
异步执行。辅助线程仅在首次需要时创建，短暂轮询后阻塞等待。

调用失败时先在执行线程上保存 CANN 错误详情，再检查解绑结果。准备阶段失败时
停止发射。已准备但未交给 Launch 的 executor 由启动库释放。队列拒绝入队时，
描述符和 executor 一起交还给同步路径。队列执行阶段的失败通过异步错误通道报告。

可用 `python -m unittest tests.test_stream_resources` 在有 C++17 编译器的主机上
检查外层配额、错误传播、旧运行时兼容性及 A5 chunk64 的组数边界。

### 5.4 异步 launch 的对象生命周期

aclnn launch 返回时，kernel 通常只完成 enqueue。runtime 必须保证：

- 用户输入 tensor 由调用方持有。
- 输出 tensor 由返回值和调用方持有，不在 runtime 内额外保留。
- workspace 和临时 helper tensor 必须在目标 current stream 上分配，并由同一 stream 上 enqueue 的 kernel 消费。
- workspace 和 helper tensor 的 Python 引用可在 enqueue 后释放；底层 block 的安全复用由 PyTorch NPU caching allocator 的 stream 生命周期管理。
- descriptor 在 executor 构造和 launch 完成后销毁。

runtime 不使用固定深度的全局保活队列，也不在默认路径做全局 synchronize。固定保留近期 workspace 会使显存随连续 launch 次数线性增长，尤其会放大包含内部中间张量的大融合算子显存占用。

### 5.5 ACL 私有格式和 NZ 透传

runtime 创建 ACL tensor descriptor 时同时传入：

- 逻辑 shape 和 stride。
- storage offset 和 storage data pointer。
- dtype。
- ACL format。
- storage shape。

wrapper 的原则是透传描述，不隐式改变布局。Stable 的 `AclTensorView` 读取 tensor 的逻辑
shape、stride、storage offset、dtype 和 storage pointer；format/storage shape 按各 adapter 的
明确契约构造，不保留已删除 ctypes runtime 的 `torch_npu.get_npu_format()` Python 探测逻辑。
支持私有格式或非连续 view 必须由对应算子的 NPU 测试证明，不能从 descriptor 能构造就推断正确。

### 5.6 适配层与 aclnn C ABI 一致性

每个算子的 Stable 适配入口（`FLA_STABLE_EXEC` 或遗留手写 C++ 调用）必须逐项对应 `aclnn_*.h`：

- 参数顺序和 C 类型。
- required / optional / null 语义。
- 属性默认值和字符串生命周期。
- 输出数量、shape、dtype 和 format。
- `<aclnnOp>GetWorkspaceSize` 返回 executor 的生命周期。
- `<aclnnOp>(workspace, size, executor, stream)` 的发射签名。

动态符号能加载不代表参数 ABI 一定正确。同名 aclnn 符号发生不兼容变化时，必须发布新符号或版本化接口；不能修改旧签名后继续宣称旧 wheel 兼容。

## 6. 如何验证、发布和维护

### 6.1 兼容性闭环

![兼容性门禁、当前缺口与建议闭环](../assets/fla-npu-compatibility-guardrails.svg)

当前已经硬检查：

- `python_requires >= 3.9`。
- wheel 内嵌 OPP 和 `libcust_opapi.so` 完整性。
- `RTLD_NOW` 动态加载和必需符号。
- NPU tensor、同 device、dtype、descriptor、workspace 和 launch 返回值。
- `causal_conv1d` 和 `recurrent_gated_delta_rule` mutable state 的 grad 限制和 version counter。

当前仍需测试矩阵证明：

- torch 与 torch_npu 是否属于可用的配套组合。
- tensor/storage Python API 是否跨版本兼容。
- NPU device 选择（guard 或 device meta）和 current stream 是否行为一致。
- autograd 梯度是否正确。
- mutable custom op 的 `torch.compile` / functionalization 是否正确。
- Triton Ascend 的 import、JIT 和 launch 是否可用。

推荐在 wheel 内维护 `compatibility.json`，记录已验证版本、所需 Python 能力、NPU runtime 能力和 aclnn 符号；安装后 preflight 做能力探测，CI 根据同一份清单生成版本矩阵。

### 6.2 测试分层

| 测试层 | 证明什么 | 典型检查 |
| --- | --- | --- |
| 纯 Python UT | wrapper 元数据、Stable 加载与公共参数逻辑 | 公开签名、mutation 清单、version counter、加载失败和旧参数拒绝 |
| 适配层离线门禁 | 适配层与 schema、OPP 头文件自洽 | stable_coverage、op_abi_parity、stable_ctypes_fallbacks、op_abi_validate、test_stable_gates（都不需要 NPU） |
| 动态加载 smoke | wheel 与 OPP 自洽 | OPP 定位、CDLL、aclnn 符号 |
| 单算子 NPU 测试 | C ABI、tiling、kernel 和状态语义 | 输出精度、cache 更新、异常输入、多卡 |
| autograd / gradcheck | 正反向绑定和梯度 | forward/backward、梯度数量、保存上下文 |
| `opcheck` / compile | dispatcher schema 和图变换 | schema、FakeTensor、functionalization、eager/compile 对比 |
| Example/ST | 端到端调用链 | GDN example、不同 SoC、真实 shape 和行为参数 |
| 发布矩阵 | 跨环境复用范围 | Python、torch、torch_npu、host、SoC 组合 |

### 6.3 run 包覆盖 wheel 内嵌 OPP

run 包 `--install` / `--full` 会把 `packages/vendors/fla_npu_transformer` 合并覆盖到当前环境的 `site-packages/fla_npu/opp/vendors/fla_npu_transformer`。生成的 `op_api/lib/libcust_opapi.so` 保持在标准 vendor 位置，不迁移文件，也不创建额外动态库目录。覆盖会同时替换 op_api、tiling 和 proto，因此安装前必须列出：

- run 包包含的算子。
- 覆盖后仍可使用的算子。
- 因 op_api 被替换而不可用的算子。
- aclnn header 的 added / modified / removed 变化。

覆盖结束后，安装器会删除自定义 `libopapi.so` 别名、保留标准 vendor 目录中的
`libcust_opapi.so`、重写可重复 source 的 `set_env.bash`，并用当前 OPP 文件摘要
原子刷新 wheel `RECORD`。同一个 run 包
重复覆盖后的文件清单必须一致；后续 wheel 强制重装依赖该 `RECORD` 清理 run 包
增加的文件。每轮 wheel 构建也必须先清理旧 `build_lib/fla_npu`，避免已删除或
重命名的 Python 适配从上一次构建目录混入新 wheel。

runtime 会缓存两个局部 CDLL 句柄和已解析符号，并使用 `RTLD_NODELETE`。覆盖 OPP 后必须重启 Python 进程，不能期待当前进程自动卸载旧 so。

### 6.4 修改红线

- 默认 import 或默认算子调用不得主动 import `torch_npu`。
- 默认 wheel 不得重新引入 `CppExtension` / `BuildExtension` 这类 CPython extension 构建；`torch.ops.load_library()` 只用于加载普通共享库形态的适配层 `libfla_npu_stable.so`。
- 不得把 `torch.ops.npu` 作为新代码推荐入口。
- 不得修改输入 storage 却不维护 `MUTATED_ARGUMENTS`、version counter 和 grad 限制。
- 未注册准确 `mutates_args`、FakeTensor 并通过 `opcheck` 前，不得宣称 mutable op 支持 `torch.compile` / `torch.export`。
- 不得在 wrapper 中无说明地 `.contiguous()` 可能承载 NZ 的输入。
- 不得按 torch patch 版本散落条件分支；能力差异应集中在 runtime provider 或 adapter。
- 修改 device guard、stream、异步保活、format、mutation 或 autograd 行为时，必须同步本文和对应测试。

### 6.5 发布 wheel 的水位约束（glibc / libstdc++）

PyPI 上的 `manylinux_<glibc>_<arch>` 标签是对外承诺"目标机 glibc ≥ 该版本就能加载"，
所以两条水位轴在发版时从"看看而已"变成硬约束：标签写高了会挡住本来能装的机器，写低了
等于发一个装上去加载失败的包。

**实测（26.9.0，构建镜像 cann:9.1.0-*-ubuntu22.04，glibc 2.35）**，逐文件取包内最大值：

| 产物 | GLIBC 上限 | 来源 |
| --- | --- | --- |
| `libfla_npu_stable.so`（适配层） | **2.34** | `dlopen` / `dlsym` / `dlerror`（glibc 2.34 起并入 libc）+ `__libc_single_threaded`（2.32） |
| OPP `liboptiling.so`、`libcust_opmaster_rt2.0.so`、`libcust_opsproto_rt2.0.so` | **2.34** | 同一容器编译 |
| OPP `libcust_opapi.so`、`libes_transformer_cust.so` | 2.32 | 同一容器编译 |

结论：整包 glibc 下限是 **2.34**，所以平台标签是 `manylinux_2_34_<arch>`（单一常量
`scripts/fla_npu_artifacts.WHEEL_PLATFORM_TAG`，本仓 CI 镜像就是 22.04 基线）。要真的降到
`manylinux_2_28`（CentOS 7 / glibc 2.28 的存量机器）需要同时改两处，都属于独立于发布流程的
构建改造：适配层用 `.symver` 把 `dlopen` / `dlsym` / `dlerror` 钉回 `GLIBC_2.2.5`（x86_64）/
`GLIBC_2.17`（aarch64）并去掉 `__libc_single_threaded` 引用；OPP 在 glibc ≤ 2.28 的镜像里
编译（CANN 9.1 目前只在 22.04 基线上验证过）。

libstdc++ 那条轴同样按"整包取最大值"看：当前产物需要 `GLIBCXX_3.4.29`，也就是目标机的
libstdc++ 要来自 GCC 11 及以上的发行版（Ubuntu 22.04+）。这条线比 glibc 更容易漏：客户机上
`libstdc++` 由发行版或 conda 提供，同一台机器换个 python 入口结论就可能不同。

**客户侧复现（2026-09，A3 / openEuler 22.03，GCC 10.3，libstdc++ 上限 3.4.28）**：`import fla_npu`
在加载 `opp/.../op_api/lib/libcust_opapi.so` 时硬报 `version 'GLIBCXX_3.4.29' not found`，算子
跑不起来；把 `LD_LIBRARY_PATH` 指到带新 libstdc++ 的 conda 目录（或 `LD_PRELOAD` 那份
`libstdc++.so.6`）可以临时绕过。这台机器 glibc 那条轴是够的（2.34），卡住的只有 libstdc++。

候选修法三条，都还没采纳（本仓当前不改构建）：

1. **维持现状 + 写实支持矩阵**：把 openEuler 22.03 从支持列表里去掉，或只给
   `LD_LIBRARY_PATH` 绕法；
2. **host 侧 `-static-libstdc++`**：实测能把 GLIBCXX 需求降到 0（导出符号 408→408、aclnn
   入口 61→61 不变），代价是进程里多一份静态 libstdc++（跨库异常 / `type_info` 匹配、单库
   体积 +1.3 MB、许可证叙述都要评估），属于独立的构建改造；
3. **换更低水位的构建基座（GCC ≤ 10）**：不引入第二份运行时，只是把水位从 3.4.29 挪到
   3.4.28，需要先确认 CANN devel 镜像与编译器在支持范围内，验证面最大。
发布门禁：`scripts/check_pypi_wheel.py` 上传前逐个 `.so` 断言 glibc 与 GLIBCXX 都不超过标签
水位，超出即失败；`tools/stable_abi_audit.py --lib` 是同一套判据的构建期版本。
### 6.6 发布产物的命名与身份

发布产物把档位写进发行名、把架构写进平台标签，一条链收敛到同一个名字：

```
flash_linear_attention_npu-<ver>-<buildtag>-py3-none-any.whl
  → flash_linear_attention_npu-<ver>-<buildtag>-py3-none-<platform>.whl
  → flash_linear_attention_npu_<tier>-<ver>-py3-none-manylinux_2_34_<arch>.whl
```

档位来自 `FLA_NPU_SOC`（`a2` / `a3` / `a5`，A6 开发构建为 `a6`），架构来自平台标签，文件名里的 build tag 不再使用
（要临时打标可用 `FLA_NPU_WHEEL_BUILD_TAG`，但发布门禁会拒绝带 build tag 的产物）。
**本地自编产物与 PyPI 包同名同平台标签**，所以本地包和发布包互为升级路径，不会出现"同一份
payload 两个发行名、各自拥有一份 `fla_npu/`、卸载一个留下另一个"的局面；同一档位的多个版本
仍然互相覆盖，并存要独立 venv。名字预测脚本见
`python scripts/fla_npu_artifacts.py wheel-filename`。
## 7. 常见问题

### 是否完全不依赖 torch？

不是。构建 launcher 需要 torch 链接库，运行时需要 torch C ABI shim、tensor、autograd、device 和 stream 能力。解耦的是 PyTorch C++ extension ABI，而不是 torch tensor 本身。

### 是否完全不依赖 torch_npu？

fla_npu 默认不会主动 import、链接或注册 torch_npu dispatcher；目标环境仍需提供 Ascend PyTorch NPU 运行时能力，通常由 torch_npu 完成 NPU backend 初始化后暴露给 torch。

### 为什么一个 wheel 可以覆盖多个 torch 和 Python 版本？

因为默认调用层是 Stable-ABI 适配层加纯 Python：适配层优先用 vendored 的 `torch/csrc/stable` 头，并链接 torch 库中的 C ABI shim，不使用 CPython extension ABI；所以 wheel tag 是 `py3-none-<platform>`，Python 和 ABI 位留空，一个 wheel 覆盖多个 Python minor，平台位照实写、不会被装到别的架构上。torch 差异由适配层的构建戳校验、运行时 capability probe 和测试矩阵处理，而不是编译进 `custom_aclnn_extension_lib*.so`。

### 平台由 tag 承担，SoC 由文件名承担

wheel 内仍有 host ELF（`libfla_npu_stable.so`）和目标 SoC 的 OPP，所以平台不能写成 `any`——那是默认构建早期的写法，会让 pip 把 aarch64 的包装到 x86_64 上。现在平台位为 `manylinux_2_34_<arch>`，SoC 由发行名后缀 a2/a3/a5 区分，测试矩阵照旧按两者分别记录。

### dispatcher 用上了多少？

适配层用 `STABLE_TORCH_LIBRARY` 把算子注册进 dispatcher，所以 schema、alias/inplace mutation 标记、`torch.ops.fla_npu_stable.<op>` 这条调用面都是真的。还没补的是 FakeTensor、functionalization、autocast、vmap 和 dispatcher autograd 公式——这些仍然按需在 Python `torch.library` 层加。所有公开 AscendC 入口均经 Stable dispatcher 调用。

### 为什么不把 stream 作为每个算子的参数？

目标 device 的 current stream 是统一约定。把 stream 管理集中在 runtime，外部 executor 只需设置 current stream；这样可以避免每个算子维护不同 stream 参数和多卡行为。

## 附录 A：依赖基础与术语表

### A.1 先理解五类依赖

| 依赖类型 | 通俗解释 | 本仓示例 |
| --- | --- | --- |
| 源码依赖 | 编写代码时引用了另一个模块的源码或头文件 | CANN op_api 头文件、Ascend C API |
| 构建依赖 | 只有编译/打包时需要，产物生成后不一定需要 | CANN compiler、CMake、wheel builder |
| 链接依赖 | ELF 在加载时必须找到另一个动态库及其符号 | 旧扩展对 libtorch、libtorch_npu、libstdc++ 的依赖 |
| 运行时能力依赖 | 不要求构建版本相同，但运行时必须提供某项行为 | torch tensor、NPU device guard、current stream |
| 语义依赖 | 接口名字相同，但行为、状态或数据解释必须一致 | mutation、alias、dtype、layout、autograd 语义 |

“版本号相同”只是判断兼容性的一种粗粒度办法；更可靠的方法是明确需要的 ABI、API 和语义，再通过 capability probe 与真实测试验证。

### A.2 术语解释

| 术语 | 小白解释 | 在本设计中的位置 |
| --- | --- | --- |
| PyTorch / torch | 提供 tensor、自动求导、设备抽象和编译器的 Python 深度学习框架；本文中两者指同一框架 | 运行时提供 tensor、autograd 和可选 compiler 能力 |
| torch_npu | 让 PyTorch 能使用昇腾 NPU 的扩展包 | 通常提供 Ascend PyTorch NPU 运行时能力；默认不参与 fla_npu 构建和 dispatcher 注册 |
| CANN | 昇腾计算架构的软件栈，包含编译器、ACL、runtime、算子开发和执行组件 | 构建 OPP，并在目标机器运行 aclnn/kernel |
| NPU | Neural Processing Unit，面向神经网络计算的加速设备 | 真正执行 Ascend C 或 Triton kernel |
| SoC | System on Chip，芯片型号/代际 | 决定 kernel 编译目标，例如 910B、910_93、950 |
| host | 运行 Python 和发起 NPU 任务的 CPU 侧系统 | 需要区分 aarch64 和 x86_64 ELF |
| API | Application Programming Interface，源码层面如何调用一个功能 | Python 函数签名、`aclnn*` 函数签名 |
| ABI | Application Binary Interface，已经编译好的二进制之间如何交换参数、调用符号和解释内存 | 旧 C++ extension 必须与 torch/torch_npu/C++ ABI 一致 |
| ABI 一致性 | 两个二进制对参数宽度、顺序、类型布局、符号和调用约定的理解完全相同 | 适配层的参数声明必须逐项匹配 `aclnn_*.h`（由 `op_abi_validate.py` 检查 Stable 调用点） |
| ELF | Linux 上常见的可执行文件和动态库格式 | `.so`、host 可执行文件和部分 kernel 产物的容器格式 |
| `.so` / 动态库 | 运行时加载的共享二进制库 | `libfla_npu_stable.so`、`libcust_opapi.so`、旧 `custom_aclnn_extension_lib*.so` |
| 动态符号 | 动态库对外暴露或需要解析的函数/变量名字 | `aclnnXxxGetWorkspaceSize`、`aclnnXxx` |
| `DT_NEEDED` | ELF 中记录“加载我时还需要哪些动态库”的条目 | 旧扩展会记录 libtorch、libtorch_npu 等依赖 |
| RPATH | ELF 中帮助动态加载器寻找依赖库的路径信息 | 旧扩展加载问题的常见来源之一 |
| CPython ABI | Python 官方解释器的 C 扩展二进制约定 | 产生 `cp39`、`cp310`、`cp311` 等版本绑定 |
| C++ ABI / cxx11abi | C++ 类型、符号修饰和标准库对象在二进制层的约定 | 旧 C++ extension 可能因 gcc/libstdc++ 差异无法加载 |
| libstdc++ | GCC 常用的 C++ 标准库实现 | 提供 `GLIBCXX_*` 符号，旧扩展需要版本匹配 |
| libtorch / libtorch_npu | libtorch 是 PyTorch 的 C++ 运行库；libtorch_npu 是昇腾 NPU 适配中的 C++ 运行库 | 旧 C++ extension 加载时需要匹配它们的版本和符号；Stable launcher 仍链接 torch 共享库，但只引用 C ABI shim；不链接 libtorch_npu C++ 接口 |
| wheel | Python 的可安装发布包，扩展名为 `.whl` | 一键编包的最终交付件 |
| wheel compatibility tag | wheel 文件名中描述 Python、ABI 和平台兼容范围的标签 | `py3-none-<platform>`：`none` 表示 Python 层没有 CPython extension ABI，平台位照实写 |
| `site-packages` | 当前 Python/conda 环境安装第三方包的目录 | wheel 安装后的 `fla_npu` 和内嵌 OPP 所在位置 |
| build time / 构建期 | 编译和组装发布包的阶段 | 新架构要求 CANN、编译工具、vendored Stable 头和 torch 链接库 |
| runtime / 运行期 | 用户 import 并真正调用算子的阶段 | 此时读取 torch tensor、device、stream 和 CANN runtime 能力 |
| dispatcher | PyTorch 根据算子名、设备和 dispatch key 选择具体实现的分发系统 | 旧 `torch.ops.npu` 依赖它；适配层用 `STABLE_TORCH_LIBRARY` 注册到它；所有公开 AscendC 算子走 Stable 注册 |
| schema | dispatcher 对算子参数、返回值、默认值、alias 和 mutation 的结构化声明 | `torch.library` 适配必须准确提供 |
| dispatch key | PyTorch dispatcher 用来区分 CPU、CUDA、NPU、Autograd 等实现类别的键 | Ascend PyTorch NPU 运行时能力会提供 NPU 相关 key |
| backend | 某种设备在 PyTorch 中的运行时实现集合，不只是一个 kernel；包含设备注册、内存、stream 和 dispatch 等能力 | 本文统一称“Ascend PyTorch NPU 运行时能力”，通常由 torch_npu 提供 |
| op-plugin | torch_npu 中用于生成/适配 PyTorch 算子注册代码的一套机制 | 旧扩展构建依赖；该构建路径现已删除 |
| ATen / c10 | PyTorch C++ tensor、算子和基础运行时库 | 旧 C++ extension include/link 的主要组件 |
| `CppExtension` | PyTorch 提供的 C++/Python extension 构建工具 | 旧路径生成 dispatcher 桥接 `.so`；默认路径禁用 |
| `custom_aclnn_extension_lib*.so` | 旧路径中的 PyTorch/torch_npu dispatcher 桥接库 | 注册 `torch.ops.npu.*`，是多层 ABI 汇合点，不是 kernel 本身 |
| ctypes | Python 标准库中直接调用 C 动态库函数的机制 | 仅用于动态库加载、构建戳与能力探测；Python ctypes 执行后端已删除 |
| C ABI | C 函数在二进制层的参数、返回值和调用约定 | 比 PyTorch C++ ABI 更窄、更稳定，但仍必须严格匹配 |
| binding / wrapper / adapter | 把一种接口转换成另一种接口的小层；binding 偏底层绑定，wrapper 偏包装，adapter 偏兼容不同能力 | `_stable.py` 是 binding，公共入口是 wrapper，版本差异放 adapter |
| raw op / raw wrapper | 只完成参数整理和底层调用、不自动补 autograd 或图编译语义的原始入口 | `_stable.py` 中的函数属于 raw wrapper |
| ACL | Ascend Computing Language，CANN 对设备、tensor descriptor 和算子调用提供的接口层 | runtime 用它创建 tensor/int-array descriptor |
| aclrt | ACL 的 runtime 子接口，负责设备、stream、内存等运行时能力 | aclnn 最终在 aclrt stream 上 enqueue kernel |
| aclnn | CANN 面向神经网络算子的 C 接口族 | fla_npu 默认调用的稳定底层接口 |
| 两段式 aclnn | 先取 workspace/executor，再用 workspace/executor/stream 发射算子 | `GetWorkspaceSize` + 正式 `aclnnOp` 调用 |
| executor | `GetWorkspaceSize` 返回的 opaque 执行计划对象 | 只能交给配套的同一 aclnn/runtime 调用链 |
| workspace | 算子执行时临时使用的 NPU 内存 | runtime 在目标 device 上按返回大小分配 |
| opaque | 调用方只保存指针、不解释内部结构 | `aclTensor`、`aclOpExecutor` 等由 CANN 创建和销毁 |
| tensor | 带 dtype、shape、device 和 storage 的多维数据对象 | Python 与 NPU 内存之间的主要载体 |
| storage / data pointer | tensor 底层实际内存及其地址 | 适配层用 data pointer 构造 ACL descriptor |
| storage offset | tensor 逻辑起点相对底层 storage 首地址的元素偏移 | 构造 ACL descriptor 时必须传入，避免切片 tensor 指向错误位置 |
| shape / stride | shape 是各维长度；stride 是每维移动一步跨过多少元素 | 共同描述 tensor 的逻辑视图 |
| dtype | 每个元素的数据类型，例如 fp16、bf16、int64 | 必须与 aclnn 和 kernel 支持范围一致 |
| layout / format | 数据各维和底层块如何排列 | ND 是普通连续描述，NZ 是昇腾私有分块格式 |
| OPP | Operator Package，CANN 可发现的自定义算子交付目录 | 包含 op_api、op_host、tiling、proto、kernel 和配置 |
| vendor tree | OPP 中以厂商/项目名组织的一棵目录 | 本仓使用 `fla_npu_transformer` vendor |
| op_api | 对外提供 aclnn C 函数的 host 侧实现 | 编译为 `libcust_opapi.so` |
| op_host | host 侧算子定义、shape 推导、参数校验和注册代码 | CANN runtime 在发射前使用 |
| tiling | 根据输入和硬件把任务切成 kernel 可执行小块，并生成 tiling data | 位于 OPP host 组件，影响正确性和性能 |
| kernel | 在 NPU AI Core 上真正执行计算的程序 | 按目标 SoC 编译并随 OPP 交付 |
| `libcust_opapi.so` | 本仓自定义 op_api 动态库 | 提供 `aclnn*GetWorkspaceSize` 和 `aclnn*` 符号 |
| device | 一个具体计算设备，例如 `npu:0` | 多卡调用必须保证 tensor、guard、workspace 和 stream 属于同一 device |
| device guard | 临时切换当前设备并在退出后恢复的作用域 | 防止多卡调用在错误设备上分配或发射 |
| allocator | 管理设备内存申请、复用和释放的组件 | 通常由 Ascend PyTorch NPU 运行时能力提供 |
| stream / current stream | stream 是设备异步任务队列；current stream 是当前上下文默认入队位置 | fla_npu 把 aclnn kernel enqueue 到目标 device 的 current stream |
| enqueue | 把任务放入异步队列，不表示任务已经执行完成 | aclnn launch 返回后仍需保证对象生命周期 |
| FIFO | First In First Out，同一 stream 中先入队任务先执行 | 保证同 stream 的数据依赖顺序 |
| event | 跨 stream 建立完成通知和等待关系的同步对象 | 不同 stream 的 producer/consumer 必须显式 record/wait |
| producer / consumer | producer 产生数据或任务，consumer 等待并使用它 | 跨 stream 时用 event 明确二者先后关系 |
| asynchronous / 异步 | host 发起任务后立即返回，设备稍后执行 | 需要 workspace/helper tensor 保活，不能随意释放 |
| Python GC | Python 自动回收不再被引用对象的机制 | 异步 kernel 消费前不能让临时 tensor 被 GC 回收 |
| autograd | PyTorch 自动求导系统 | 高层 wrapper 用 forward/backward 绑定实现 |
| forward / backward | forward 计算输出；backward 根据输出梯度计算输入/参数梯度 | `BACKWARD_OPS` 维护对应关系 |
| derivatives | 描述一个 forward 算子应如何计算 backward 的导数规则 | 旧路径可由 torch_npu 生成/注册；新路径在 Python wrapper 中显式绑定 |
| alias | 两个 tensor 或返回值共享同一底层 storage | schema 必须声明，否则图变换可能错误复制或重排 |
| mutation | 操作修改已有对象或 storage，而不是只返回新值 | cache 更新是典型 mutation |
| inplace | mutation 的常见形式，直接修改传入 tensor | schema 常用 `Tensor(a!)` 表示 |
| `mutates_args` | `torch.library.custom_op` 中列出哪些参数会被修改的字段 | 必须与适配层 schema / kernel 的真实写入完全一致 |
| version counter | PyTorch 为 tensor 维护的修改次数，用于 autograd 检查保存值是否被改写 | 状态更新由 schema 与 Python mutation 契约协调，必须避免重复或漏计 |
| `increment_version()` | 主动推进 tensor version counter 的 Python API | 不经 dispatcher 的路径成功修改状态 tensor 后调用，让 autograd 看见这次修改 |
| `ctx.mark_dirty()` | `autograd.Function` 告知 autograd“某个输入会被原地修改”的 API | 只适用于正确实现的 `autograd.Function`，不能替代 dispatcher mutation schema |
| `MUTATED_ARGUMENTS` | 本仓维护的 mutable 参数清单，补适配层 schema 之外的原地契约 | 当前包含 `causal_conv1d.conv_states`、`recurrent_gated_delta_rule.state` 等原地更新参数 |
| functional op / functional state | 不修改输入，而是返回新的输出/状态 | 最容易被 autograd、导出和图编译正确理解 |
| eager mode | Python 调用到哪里就立即执行到哪里的普通运行模式 | 默认适配层路径首先保证 eager 正确性 |
| graph break | 编译器无法安全捕获某段代码时结束当前图，回到 Python eager 执行 | 未被 dispatcher 看见的 side effect 应明确 graph break |
| `torch.library` / custom op | 用 Python 注册 PyTorch 算子 schema、实现和扩展规则的 API | 可在不构建 C++ extension 的前提下补 compiler-visible 语义 |
| FakeTensor | 只携带 shape、dtype、device 等 metadata，不分配真实数据的 tensor | 编译器用它推导 custom op 输出 |
| functionalization | 把 mutation 程序转换成等价 functional 程序的图变换 | 必须知道准确 alias/mutation schema |
| `torch.compile` | 把 PyTorch Python 程序捕获并优化成计算图的能力 | 未补 FakeTensor / functionalization 的算子不保证 fullgraph 支持 |
| `torch.export` | 把 PyTorch 程序导出为更稳定图表示的能力 | custom op 需要 schema 和 FakeTensor |
| `opcheck` | PyTorch 检查 custom op schema、FakeTensor、autograd 和编译行为的工具 | compiler-visible adapter 的必测项 |
| autocast | 自动按混合精度策略转换浮点输入的机制 | 需要时在 Python custom op 层注册规则 |
| vmap | 自动把单样本函数向量化到批量维度的机制 | 只有定义了批处理语义的算子才应注册 |
| JIT | Just-In-Time，运行时根据实际环境即时编译 | Triton 算子在目标环境进行 JIT |
| Triton Ascend | 面向昇腾的 Triton Python/JIT 编程和运行能力 | 只影响 `fla_npu.ops.triton`，与 Ascend C OPP 分层 |
| capability probe | 不看版本字符串，直接检查某个 API/行为是否存在 | 用于适配 torch storage、device、stream 等差异 |
| preflight | 真正执行任务前的一次集中环境检查 | 提前报告缺失 tensor/NPU/aclnn 能力 |
| legacy | 为旧用户暂时保留、但不推荐新代码继续使用的兼容路径 | 旧 `load_legacy_torch_ops()` / `torch.ops.npu.*` 已删除 |
| Python minor 版本 | Python 版本号中的次版本，例如 3.9、3.10、3.11 | CPython C extension 通常不能跨 minor 版本直接复用 |
| CPU / aarch64 / x86_64 | CPU 是 host 处理器；aarch64 和 x86_64 是两类常见 CPU 指令集架构 | host ELF 必须按架构分别构建 |
| gcc | Linux 常用的 C/C++ 编译器 | 旧 C++ extension 的 ABI 和 libstdc++ 版本可能受它影响 |
| CMake | 组织 C/C++/Ascend C 编译规则和依赖关系的构建工具 | 调用 CANN 工具链生成 OPP 产物 |
| compiler / 编译器 | 把源码转换成目标机器或设备可执行产物的程序 | host compiler 生成 `.so`，Ascend C compiler 生成 SoC kernel |
| C++ extension | 让 Python 加载 C++ 机器码的扩展模块 | 旧路径使用；默认解耦路径不构建 |
| torchnpugen | torch_npu 相关的算子适配代码生成工具 | 旧 dispatcher 扩展曾依赖；当前构建和 CI 均不要求 |
| descriptor | 对 tensor 或 int-array 的形状、类型、地址等信息的 C 侧描述对象 | 适配层的 `FLA_STABLE_EXEC` 调用 ACL 创建，并按 launch 生命周期销毁 |
| int-array | 由一组整数构成的 aclnn 参数对象 | 用于传递变长序列索引等属性 |
| metadata | 描述数据的数据，例如 shape、dtype、device，而不是 tensor 的数值内容 | wrapper 和 FakeTensor 都主要处理 metadata |
| proto / config | proto 描述算子注册原型；config 记录 kernel、SoC 和加载配置 | 都属于 OPP vendor 树的一部分 |
| object / object file | 源码编译后的中间或设备目标文件 | OPP 中的 kernel object 由目标 SoC 编译产生 |
| `requires_grad` | tensor 是否要求 autograd 计算梯度的标志 | mutable cache 默认必须为 `False` |
| `save_for_backward` | `autograd.Function` 保存反向阶段所需 tensor 的标准方法 | 高层 wrapper 用它连接 forward/backward |
| gradcheck | 用数值微分检查 autograd 梯度公式的工具 | 与 `opcheck` 分工：前者查数学梯度，后者查 custom-op 注册契约 |
| tensor subclass | 用户基于 torch tensor 扩展出的特殊 tensor 类型 | 需要 dispatcher 或 `torch.library` 规则才能完整支持 |
| TorchDispatchMode | 临时拦截和改写 PyTorch dispatcher 调用的 Python 机制 | 适配层注册进 dispatcher 后能看到算子边界，要完整支持仍需 custom-op 适配 |
| AOT | Ahead-Of-Time，在实际执行前提前捕获或编译计算图 | `opcheck` 会检查 custom op 的 AOT/functionalization 行为 |
| fullgraph | 要求 `torch.compile` 把整个函数捕获为一个图、不允许 graph break 的模式 | 未注册 FakeTensor / functionalization 的算子不能宣称支持 |
| CDLL | ctypes 对一个已加载 C 动态库的 Python 对象 | runtime 缓存 custom 和 CANN opapi 句柄，并显式控制符号查找顺序 |
| `RTLD_LOCAL` | 动态库符号只对当前加载组可见，不进入进程全局符号域 | 隔离 custom 与 CANN opapi 的内部同名 C++ 符号 |
| `DT_SONAME` | ELF 动态库在装载器中的逻辑名字；同名请求可能复用已加载对象 | FLA 包内 opapi 不设置它，避免占用通用 `libcust_opapi.so` 身份 |
| `RTLD_NOW` | 加载动态库时立即解析依赖符号的模式 | 让缺库或缺符号尽早失败 |
| `RTLD_NODELETE` | 进程内不真正卸载动态库映射的模式 | run 包覆盖后必须重启 Python 才能可靠使用新 so |
| helper tensor | wrapper 为传参临时创建、用户通常看不到的 tensor | 异步 launch 时也必须保活 |
| manifest / `compatibility.json` | 机器可读的发布清单，记录版本、能力和必需符号 | 可用于 preflight 和 CI 生成兼容矩阵 |
| version matrix / 版本矩阵 | 把 Python、torch、torch_npu、host、SoC 等组合列成测试表 | 只有真实通过的组合才属于发布支持范围 |
| smoke test | 用最小输入确认安装、加载和基本调用链可工作的快速测试 | 先于全量精度和端到端测试执行 |
| UT | Unit Test，针对一个函数或模块的单元测试 | 验证后端选择、mutation 元数据等纯 Python 逻辑 |
| ST | System Test，验证多个模块组成的完整系统路径 | Example/ST 验证 GDN 端到端链路 |
| opt-in | 默认关闭，用户必须显式打开的可选能力 | 如离线 third-party bundle，需通过构建开关显式开启 |
| UML | Unified Modeling Language，用标准化图形表达组件、依赖和调用关系的方法 | 本文组件图借用 UML component diagram 的表达方式 |
| conda 环境 | 一套彼此隔离的 Python 解释器和第三方包安装目录 | wheel 安装到当前激活环境的 `site-packages` |
| driver / 驱动 | 连接用户态 runtime 与实际 NPU 设备的软件层 | CANN runtime 通过驱动提交设备任务 |
| side effect / 副作用 | 函数除返回值外还修改了外部可观察状态 | 修改 cache 是编译器必须知道的副作用，schema 里的 `Tensor(a!)` 就是声明它的方式 |
