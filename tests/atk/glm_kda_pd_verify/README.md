# GlmKdaPdVerify 对照测试

计时区间从 TP8 投影返回后开始，到门控 RMSNorm 输出为止。基线调用 GLM-5.3-Flash 使用的 FLA CausalConv1d、模型 Triton RecoverSSM Verify 和模型 Triton gated RMSNorm。两条路径均产生容量大小的输出并更新历史和记录。TP 通信、输出投影、采样和 Commit 位于计时之外。

## 结果

Ascend 910B3、CANN 9.2.0、PyTorch / torch_npu 2.12.0、Triton Ascend 3.6.0.post2。B=1，活动 token 数 6，图容量 192，状态池 592 页，64 heads，K=V=128。两条路径用相同的随机输入和初始历史。每张图连续调用 8 次，预热 6 轮，再交替测 30 轮。表中为 NPU event 时间除以 8 后的中位数。

| 基线的卷积输出缓冲区 | 原模型组合 P50 | 新算子 P50 | 加速比 |
|---|---:|---:|---:|
| 按给定 profiler 清零活动区 | 116.27 µs | 41.57 µs | 2.80× |
| 预分配并跨层复用 | 106.66 µs | 40.90 µs | 2.61× |

主 case 的图回放 gated 输出最大绝对误差为 0.000977，卷积历史和 BF16 的三份记录逐元素相同。改变同一张图的前缀、页号和接受数后，原模型的对齐边界 Commit 产生的 checkpoint 最大绝对误差为 0.000244，卷积历史逐元素相同。40 个六步请求也通过了输出和记录对照。独立 CPU 标杆覆盖带 padding 的状态、非连续页号列、空请求和空页。A3 目标完成交叉构建和 ACLNN ABI 检查，表中数字来自 A2。

## 复现

在安装该 FLA 提交及兼容 torch_npu 的机器上，指定模型源码提交 `4310b23329f736a5b06f6fd679f8a9f7de3ed0f3`。如果已安装对应的 vllm-ascend，直接运行 `compare_model.py`。独立模式从用户指定的 Git checkout 提取同一版本的 Triton 函数，保留 kernel 原文；测试提供设备属性查询、192 KiB UB 和 SD 卷积布局。

```bash
cd tests/atk/glm_kda_pd_verify
python extract_triton.py "$VLLM_ASCEND_DIR" model_triton.py
python compare_model.py --standalone-model-module model_triton --pages 592 --report measured.json
python compare_model.py --standalone-model-module model_triton --pages 592 --shared-conv
python compare_model.py --standalone-model-module model_triton --lengths 6 3 --lifecycle
python compare_model.py --standalone-model-module model_triton --lengths 6 0 3 --null --padded --cpu --accuracy-only
```

八卡通信测试使用应用该 PR 模型补丁的 checkout、HCCL TP8 和合成投影权重。它直接调用 checkout 中的 `project`、`_forward`、`_pd_verify`，在固定容量图中切换活动长度、输入、物理页和卷积接受数，并对照原模型算子的输出投影结果。八张 A2 卡上的两轮回放均通过，各 rank 输出投影的最大绝对误差为 0.00006104。该测试用进程内元数据和空 connector 回调替代服务调度器及远端 KV 传输。

```bash
torchrun --standalone --nproc-per-node=8 tp_replay.py "$VLLM_ASCEND_DIR"
```
