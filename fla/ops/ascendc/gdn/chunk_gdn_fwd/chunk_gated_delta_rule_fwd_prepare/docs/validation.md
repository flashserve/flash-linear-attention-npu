# 验证记录：静态编译 tiling 访问修复

## 背景
- OPC 静态编译（`static_kernel_compile`）生成的 wrapper 会把 kernel 的 tiling 实参传为 `nullptr`，并把编译期 tiling 字节内联到 `_tiling_data.h` 的 `GET_TILING_DATA*` 宏实现中。
- standalone prepare 入口原先直接 `reinterpret_cast<const __gm__ GdnUnifiedPrepare::StandaloneTiling *>(tiling)` 裸读 tiling。静态编译下 `tiling == nullptr`，字段访问退化为低地址读取，运行时报 AICore scalar 越界（507015 / PreCheckTaskErr）。

## 修复
- `op_kernel/arch22/chunk_gated_delta_rule_fwd_prepare_standalone.h`：改用 `GET_TILING_DATA_PTR_WITH_STRUCT(GdnUnifiedPrepare::StandaloneTiling, t, tiling)`，在动态编译下保持 GM 指针访问，在静态编译下使用 OPC 内联的 tiling 常量。

## 验证
- 静态编译：用 OPC 对 gathered `ChunkGatedDeltaRuleFwdPrepare` op JSON 复跑编译，返回码 0。
- 端到端（35B，MTP3，FC0，QFA int8 KV，static_kernel + super_kernel + npugraph_ex，CAPS=4，TP2）：seq ACC 4/4，conc=2 ACC 4/4；无 507015/PreCheckTaskErr；安装目录出现 `ChunkGatedDeltaRuleFwdPrepare` 静态核。
- 待补：397B TP8 / DP2 复验、conc=4 复验。
