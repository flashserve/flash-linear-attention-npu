# FlashGdnFwd 布局接口

本次差异为 Python `npu_flashgdn_fwd` 增加可选的 `layout` 关键字，并同步更新 Stable schema 和 `aclnnFlashGdnFwd` C ABI。计算沿用 `f359c5a3ce38fe38b7e744cfa5960043918cf34e`。

```python
npu_flashgdn_fwd(q, k, v, g, beta, *, cu_seqlens=None,
                initial_state=None, scale=None, layout=None)
```

Python 入口同时接受与 A2/A3 三段式一致的扩展参数，包括 `chunk_size`、`use_exp2`、
`use_qk_l2norm_in_kernel`、`use_gate_in_kernel`、`use_beta_sigmoid_in_kernel`、
`allow_neg_eigval`、`disable_recompute`、`return_intermediate_states`、
`state_v_first`、`a_log` 和 `dt_bias`。默认固定模式继续调用 FlashGdnFwd Stream32。
启用扩展特性时，入口使用三段式兼容执行路径，保持同一组参数和可选输出语义。

| layout | Q/K/V | g/beta | cu_seqlens | O |
| --- | --- | --- | --- | --- |
| `None` | 沿用 BSND/TND 调用 | 沿用原调用 | 可选 | 沿用原调用 |
| `BSND` | `[B,T,H,D]` | `[B,T,Hv]` | 省略 | `[B,T,Hv,128]` |
| `BNSD` | `[B,H,T,D]` | `[B,T,Hv]` | 省略 | `[B,T,Hv,128]` |
| `TND` | `[T,H,D]` | `[T,Hv]` | 必选 | `[T,Hv,128]` |
| `NTD` | `[H,T,D]` | `[T,Hv]` | 必选 | `[T,Hv,128]` |

`layout` 只描述 Q/K/V，沿用 main@1358c20 的门控和输出次序。packed 接口使用三维容器，main 大接口的 packed 调用使用四维且 `B=1`。

现有范围为 arch22、BF16 Q/K/V/O、FP32 g/beta、`K=V=128`、chunk32、正整数 `Hv/Hk`。g 是自然对数增量，beta 是有效值。初态可选，初态与末态均为 FP32 `[N,Hv,128,128]`，末两维为 K/V；定长 `N=B`，packed `N=len(cu_seqlens)-1`。`scale=None` 取 `128**-0.5`；其余 scale 和参数约束由现有 ACLNN 校验。返回 `(O, HT)`。

显式 layout 会作为属性传入 ACLNN/L2，layout、rank 和 `cu_seqlens` 组合不合法时由后端返回结构化参数错误。Python 入口只在 rank 已满足对应布局时交换共享存储的 view，避免提前复制数据。

BNSD/NTD 通过 Python 交换 token/head 轴的 view 适配到现有 BSND/TND ABI，保留 storage、offset 和 stride。连续 head-major Q/K/V 可由现有 kernel 直接读取；尾轴非连续等其他 stride 继续由原 ACLNN 处理。g/beta 采用 token-major 存储；mask24 的候选实现由 Prepare 分块读取，验证进展见工程交接。
