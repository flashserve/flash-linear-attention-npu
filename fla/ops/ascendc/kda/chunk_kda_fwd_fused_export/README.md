# chunk_kda_fwd_fused_export

Ascend950 专用的内部 L0 全输出算子，由 `aclnnChunkKdaFwdV2` 在 chunk32 且同时请求
`gk/qg/kg/v_new/h` 时调用。公共 ACLNN/Python 接口不变；不请求这五个输出时仍使用
`ChunkKdaFwdFused` base 路径。

## 输出契约

每次调用都产生 `attn_out/Aqk/Akk/gk/qg/kg/v_new/h`，并按请求产生 `final_state`。
不提供 `fastInfer` 或部分输出模式；host 在 launch 前拒绝五输出的部分请求。

- attn_out：公开 sequence-major 布局；
- gk：FP32，head-major `[...,HV,T,K]`；
- qg/kg/v_new：BF16，head-major，其中 qg 包含公开 `scale`；
- h：L0 内部固定 `[...,K,V]`，host 在 `state_v_first=true` 时转置为公开 `[...,V,K]`；
- Aqk/Akk：BF16，head-major `[...,HV,T,32]`。

## 实现路径

满足 dense BNSD、B=1、H=HV、T 为 128 的整数倍、BF16 g/beta、token-major attention
且无 initial/final state 的请求使用 unroll2、128-token 逻辑组的 scheduled fast path。
UB 固定为 368 个 512B units。

其它 export 请求使用 base-native scheduled 路径，复用 base 的 FP32/BF16 Prepare、
varlen/tail/state 和原生地址语义。AIC/AIV 对同一 `cu_seqlens` 任务采用一致的组数；
空序列不进入流水。该路径不是旧 recompute Process fallback。
