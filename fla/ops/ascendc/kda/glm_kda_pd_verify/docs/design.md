# GLM-5.3-Flash 普通 PD 的 Verify

PD 将 Prefill 和 Decode 放在独立的推理引擎。普通 A3 部署的 Decode 由 16 个 TP1 引擎组成。每 8 个引擎协作完成输入投影，随后每个请求的所有 KDA head 回到持有其状态页的引擎。单机 A3 示例使用 TP16、DP1、MTP5 和 `FULL_DECODE_ONLY`，启动命令没有开启 `--use-replayssm`。普通 PD 的 Decode 开启了这个开关，默认 Verify 后端为 Triton。[官方部署说明](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.3-Flash.html)

## 分发和接口

#1375 的入口接受 hidden states 和投影权重，内部执行投影、卷积、Verify、门控归一化及输出投影。在对应的模型实现中，`projection_tp is None` 和没有整图捕获都是进入该分支的必要条件。普通 PD 的输入投影需要集合通信，且请求 rank 只持有部分输入投影权重；直接交给旧入口无法得到完整 QKV。[原模型分发](https://github.com/vllm-project/vllm-ascend/blob/4310b23329f736a5b06f6fd679f8a9f7de3ed0f3/vllm_ascend/models/glm5next/kda.py)

```text
#1375 可用的单机 FLA 路径
hidden + 本地权重 → FLA 输入投影 → 卷积 → RecoverSSM Verify
                  → 门控 RMSNorm → FLA 输出投影 → hidden

普通 PD Decode
hidden → TP8 all-gather → 分片输入投影 → QKV/beta all-to-all
                                        与 owner 上的 g1/g2 投影重叠
      → owner 上完整 QKV、g1、beta、g2
      → GlmKdaPdVerify [卷积 → Verify → 门控 RMSNorm]
      → [C,64,128] → 模型 o_proj → 截取 rank 本地 token

采样完成 → 原模型按接受长度 Commit → 下一步的 SSM 和卷积状态
```

部署时将 [模型适配补丁](vllm-ascend-24276.patch) 应用到 vLLM Ascend `4310b23`，安装含新算子的 FLA 包，在普通 PD Decode 启动命令已有的 `--additional-config` 根对象中加入 `"kda_verify_backend": "fla"`。沿用 `--use-replayssm`、BF16 SSM、MTP5、输入投影 TP8 和 `FULL_DECODE_ONLY`。纯 Verify、SD 卷积历史和支持的状态 stride 走新分支。混合批次等其他组合继续使用模型现有实现。模型的输出 buffer、KV connector 调用和采样后的 Commit 均由请求所在的 rank 管理。

## 计算和写回

每个任务处理一个请求的一个 head。AIV 根据设备端前缀、物理页号和接受数取出短窗，以 FP32 累加四抽头 depthwise 卷积，应用 SiLU，再舍入为 BF16。Q/K 和 V 的通道互不重叠，分别在准备与收尾阶段处理。卷积历史保存原始投影，后续 Commit 可以按原协议压缩历史。

AIV 对 Q/K 作 L2 归一化，为各步生成累计衰减后的 K/Q 及窗内修正系数。每个 FP32 探测向量拆成 BF16 高位和舍入后的残差。AIC 用 CATLASS `BlockMmadTla` 和 `MmadPingpong` 将这些行与只读的 BF16 checkpoint 相乘，输出 FP32。L1/L0 tile 均为 `32 × 128 × 128`，六步最多使用 24 行。同一个矩阵乘覆盖全部时间步，避免逐 token 将完整状态矩阵写回设备内存。

AIV 合并高低位乘积，按时间顺序求 correction 和输出，保留模型在 RMSNorm 前的 BF16 舍入。各请求写入自己的卷积页和四份 Verify 记录，图容量尾部输出清零。MIX AIC/AIV 的三个阶段按请求/head 分组复用 workspace，设备同步保证 AIC 点积完成后 AIV 才读取结果。完整输入、可变状态和无效行约定见 [接口](api.md)。
