# A5 接口与模型 Triton 调用映射

模型源固定为 a0d43a9d4a3281f7c92b75f16dbdddd179f581c4，原件位于 `sources/model-baseline/`。目标接口是三段计算链的融合接口，不是单个 `kda_recoverssm_verify` 函数的同名参数复制。

| 文档参数 | 原模型计算链的对应位置 | 核对结果 |
|---|---|---|
| qkv | 投影后的 packed Q/K/V → causal_conv1d.x → split 为 q/k/v | 卷积后才传入 Verify；各段 12288 元素 |
| g1、beta | Verify.raw_g、raw_beta | 保留前导 1 与 BF16 原始投影；内部计算门函数 |
| g2 | rms_norm_gated.g | 模型 `FusedRMSNormGated(..., activation="sigmoid")`，不使用函数默认 swish |
| conv_taps | causal_conv1d.weight | 加载时缓存 BF16 [4,36864]；无运行时权重重排 |
| conv_history | causal_conv1d.conv_state | [P,8,36864] 末维连续，页/行 stride 独立，选三行历史并原地更新前 2+L 行 |
| a_log、dt_bias | Verify.A_log、dt_bias | FP32，衰减下界作为 lower_bound 传递 |
| norm_weight | rms_norm_gated.weight | 共享 [128]，原生接口 FP32 |
| checkpoint | Verify.checkpoint_state | [P,96,V,K]，BF16/FP32 均只读，不发生 Verify 提交 |
| query_start_loc | convolution.query_start_loc、Verify.query_start_loc | 相同请求前缀，设备动态消费 |
| state_indices | convolution.cache_indices、Verify.state_indices | 页0空页，卷积包装允许连续化，Verify 接受向量 stride |
| conv_num_accepted | convolution.num_accepted_tokens | 仅用于历史窗口选取，不是本轮 Commit 接受数 |
| correction | Verify.correction_cache | FP32 [R,96,6,128]，按请求行写 |
| key_gate | Verify.kg_cache | BF16 [R,96,6,256]，A5 设置 store_raw_gate=False，后半区不写 |
| decay_cache、normalized_key_cache | Verify 同名参数 | BF16 记录，窗内计算仍使用 FP32 原值 |
| lower_bound、norm_eps | Verify.lower_bound、rms_norm_gated.eps | 显式传递，默认 -5 与 1e-6 |
| gated | rms_norm_gated 返回值 | 连续 BF16 [C,96,128]，再交给模型现有 O 投影 |

容量适配：原 Verify 对 activation tokens 施加 `<=B*6` 检查。文档允许 C 更大；包装使用 `min(C,B*6)` 的静态视图，将 core 预清零，原 RMSNorm 的 padded-output 功能补零到 C。没有 `.item()` 或设备元数据读回。B 限定 1–16；合法 B 下 C=0 返回零容量输出。

## 已交付的调用适配

`npu_glm_kda_pd_verify` 的 17 个位置参数及两个 keyword-only 属性顺序与 A5 文档一致。
norm_weight 的公开接口同时接受 BF16/FP32，进入原生 ACLNN 前转换为 FP32。
文档描述的是 causal_conv1d → ordinary RecoverSSM Verify → sigmoid gated RMSNorm 的融合边界；
原模型三个调用所消费的张量，通过上表逐项映射到这一边界。

`vllm-ascend-a0d43a9.patch` 已在固定原模型 commit 上执行 git apply --check 和实际应用，
应用后的模型文件与测试使用文件逐字一致（规范化 LF）。补丁在 QKV/gate 投影后调用融合接口，
保持 connector wait/start/save 顺序、O 投影及 TP 输出裁剪，原模型 Commit 不变。
优化路径要求 local H=96、D=128、卷积宽4、speculative tokens=5、PCP=1、无LoRA，
且本批只有 ordinary speculative Verify；其他情况使用原路径。

模型方法测试脚本直接加载补丁中的实际方法，核对传入 17 张量的对象身份、形状与顺序，
设有 FP32/BF16 的 B2/C6、B2/C192（长度1和5）及 B1/B12/B16 满窗共十项算子调用和 CPU 比较；当前H96补丁的方法级NPU测试全部通过。
独立公开入口与性能验收覆盖 B1–16；模型适配的静态选择器也拒绝 B=0/B>16。
非连续版本的正式 wheel 完成18次更换 starts/pages/accepted 的 graph replay、两组原模型 Commit 接续验证。
独立模型 PR #25571 已同步六个张量末维连续、外层可非连续的约束，其实际权重准备和 forward 方法有76项NPU调用、71项CPU单测通过；
对应源码和 wheel 指纹见 [非连续验收报告](noncontiguous-validation.md) 与 [模型调用明细](noncontiguous-model-data.json)。
checkpoint 保持只读；conv_history 与四份 request-row 记录的 mutation alias 均已核对。
这是调用级接入验证，未运行模型权重、完整模型或 HCCL。

## 来源和复现

- 原模型：vllm-project/vllm-ascend，commit a0d43a9d4a3281f7c92b75f16dbdddd179f581c4。
- 9 个原始文件的 Git blob、路径和源链接保存在 standalone 包的 sources/model-baseline/provenance.json。
- test/baseline.py 提供同形同序的 17 张量基线；卷积、Verify、sigmoid RMSNorm 均调用原实现。
- test/check_model_call.py 执行上述补丁方法验证；test/check_contract.py 执行 graph 与 Commit。
- 复现步骤见 [standalone README](../../../../../../tests/standalone/glm_kda_pd_verify/README.md)。
- 统一安装包与成对实测结果见 [验收报告](validation.md)。
