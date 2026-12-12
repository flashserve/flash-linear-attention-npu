# GlmKdaPdVerify

## 接口签名

```python
npu_glm_kda_pd_verify(
    qkv, g1, beta, g2, conv_taps, conv_history, a_log, dt_bias,
    norm_weight, checkpoint, query_start_loc, state_indices, conv_num_accepted,
    correction, key_gate, decay_cache, normalized_key_cache, *,
    lower_bound=-5.0, norm_eps=1e-6,
) -> Tensor
```

普通 PD 的 Decode rank 在 `KDAInputProjectionTP.project` 返回后调用一次。输入为通信完成后的完整 head。返回值是连续 BF16 `[C,64,128]`，可直接展平交给模型的 `o_proj`。卷积历史和四份 Verify 记录就地更新。采样后模型按接受长度执行 Triton Commit。

| 参数 | dtype | shape 和布局 |
|---|---|---|
| qkv | BF16 | `[C,24576]`，按 Q、K、V 排列的未卷积投影 |
| g1、beta、g2 | BF16 | `[1,C,64,128]`、`[1,C,64]`、`[C,64,128]`，依次为 raw forget、raw beta、输出门 |
| conv_taps | BF16 | `[4,24576]`，沿用模型已经舍入的卷积权重 |
| conv_history | BF16 | `[P,8,24576]`，可带页或行 padding，channel 连续 |
| a_log、dt_bias、norm_weight | FP32；norm_weight 亦可为 BF16 | `[64]`、`[8192]`、`[128]` |
| checkpoint | BF16 | `[P,64,128,128]`，最后两维 V、K 连续，可带页或 head padding。Verify 仅读取 |
| query_start_loc、state_indices、conv_num_accepted | INT32 | `[B+1]`、`[B]`、`[B]`，均在设备上。页号支持列视图 |
| correction | FP32 | `[R,64,6,128]` |
| key_gate | BF16 | `[R,64,6,256]`，前半写卷积后的原始 K，后半保留 |
| decay_cache、normalized_key_cache | BF16 | 各为 `[R,64,6,128]` |
| lower_bound、norm_eps | float | 有界 sigmoid 门下界 [-5,0)，RMSNorm 的正有限 epsilon |

四抽头 depthwise SiLU 卷积以 FP32 累加并舍入 BF16。按请求页和上一轮接受数，在八行历史中选择连续三行；保留后两行，并追加本轮原始 QKV。归一化后的 Q 乘以 `128**-0.5`。FP32 状态更新和门控输出为

```text
d = exp(lower_bound * sigmoid(exp(a_log) * (g1 + dt_bias)))
M = S * d[None, :]
u = sigmoid(beta) * (v - M @ k)
S = M + u[:, None] * k[None, :]
y = bf16(S @ q)
gated = bf16(rmsnorm(fp32(y), norm_eps) * norm_weight * sigmoid(fp32(g2)))
```

## 支持范围

算法家族 `linear_attention`，目标架构 `atlas_a2_a3`。输入来自 BF16 SSM、MTP5、PCP1、模型 TP1、输入投影 TP8 的纯 speculative Verify。支持请求长度 0–6，R 至少为 B。C 为通信后的 token 容量，活动 token 总数来自最后一个设备端前缀。原模型负责集合通信、输出投影、KV connector 和 Commit。页面和历史的非稠密 stride 必须按 16 个 BF16 元素对齐。其余张量默认连续。模型应将不兼容配置或混合批次路由给已有实现。

## 边界行为

前缀从 0 开始、单调不降且不越过 C。每个活动写入请求持有独立历史页。等值前缀表示空请求。SD 布局保留物理页 0。空请求及空页不更新历史或记录，空页输出和图尾 padding 返回零。记录按请求行写入，与物理页号独立。零范数 Q/K 保持零。Host 校验静态形状、dtype、stride 及容量。运行时前缀和页号保留在设备上，同一捕图容量可回放不同活动请求。精度验收输入为模型域内有限值；NaN 和正负无穷不在支持的输入域内。

## 主 case

用户明确选择整段融合与整段 2× 的验收边界。来源为用户提供的普通 A3 PD profiler：C=192，B=1，有效 T=6，N=64，Dk=Dv=128，历史页池样例 `[592,8,24576]`。原始算子时长为卷积 24.16 µs、Verify 53.96 µs、门控归一化 21.82 µs。三项合计 99.94 µs。独立 PR 的正式指标为指定验证机上，同卡相同输入、写回和图回放口径的 **原模型整段 P50 / 新算子 P50 ≥ 2**。同时校验输出、卷积历史、四份记录、只读 checkpoint 与采样后 Commit 结果。

模型对照版本为 [vLLM Ascend 4310b23](https://github.com/vllm-project/vllm-ascend/blob/4310b23329f736a5b06f6fd679f8a9f7de3ed0f3/vllm_ascend/models/glm5next/kda.py)。短窗算法基于 [FLA #1375 的 84d8fcd](https://github.com/flashserve/flash-linear-attention-npu/pull/1375)。
