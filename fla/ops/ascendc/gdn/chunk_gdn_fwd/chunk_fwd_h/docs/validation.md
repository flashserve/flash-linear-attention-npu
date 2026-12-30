# 验证记录：静态编译 tiling 访问修复

## 背景
- OPC 静态编译生成的 wrapper 把 tiling 实参传为 `nullptr`，真实的 tiling 字节通过重定义的 `GET_TILING_DATA*` 宏内联。
- `chunk_fwd_h.cpp` 原先直接 `reinterpret_cast<__gm__ const ChunkFwdHTilingData *>(tiling)` 裸读 tiling。静态编译下 `tilingData == nullptr`，访问 `coreTaskBounds`/字段时触发低地址越界（ban 掉 Prepare 后 397B TP8 的 fault 转为 `ChunkFwdH`）。

## 修复
- `op_kernel/chunk_fwd_h.cpp`：改用 `GET_TILING_DATA_PTR_WITH_STRUCT(ChunkFwdHTilingData, tilingData, tiling)`；仅当 `coreBoundCount > 0` 时把 `coreTaskBounds` 的静态常量地址转为 `coreBoundsGm`，count 为 0 时显式置空。

## 验证
- 静态编译：用 OPC 对 gathered `ChunkFwdH` op JSON 复跑编译，返回码 0。
- 端到端（35B，MTP3，FC0，QFA int8 KV，static_kernel + super_kernel + npugraph_ex，CAPS=4，TP2）：seq ACC 4/4，conc=2 ACC 4/4；安装目录出现 `ChunkFwdH` 静态核。
- 待补：397B TP8 / DP2 复验、`coreBoundCount>0` 的 CP/均衡分区路径验证。
