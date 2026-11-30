# GlmKdaRecoverSsm 单算子验证

## A5 普通 Verify 与 vLLM-Ascend Triton 对照

在同一张 Ascend 950PR 上按 GLM 的纯 Verify 路径重放单层，从输入投影到输出投影。B=1、T=Q=6、H=4096、N=64、D=128，BF16 激活与权重、FP32 checkpoint。两边使用同一批输入、记录槽和预分配的两块 BF16 缓存，关闭 raw gate 写入。卷积权重使用相同的模型加载后取值。测试范围包含卷积、递推、门控和模型路径的结果回填。跨层 Commit、TP 通信和模型服务单独计量。[模型 forward](https://github.com/vllm-project/vllm-ascend/blob/1db05aa0fa7a17bcca953f2aaea28b39d17e169c/vllm_ascend/models/glm5next/kda.py#L623-L659) · [Verify 调用](https://github.com/vllm-project/vllm-ascend/blob/1db05aa0fa7a17bcca953f2aaea28b39d17e169c/vllm_ascend/models/glm5next/kda.py#L831-L875)

使用 Triton-Ascend 3.6.0.post2。先分别校验七项结果，再用 NPU event 交替测两种实现，状态重置和预热放在计时区间外。两轮独立运行，每轮每种实现采 40 次，下表为合并 80 次的中位数。

| 执行方式 | 模型算子链，含 Triton Verify | CATLASS DSL，单 kernel | 加速比（模型链 / CATLASS） |
|---|---:|---:|---:|
| 图重放 | 221.79 µs | 342.74 µs | 0.65× |
| Eager | 217.33 µs | 369.34 µs | 0.59× |

图重放时融合路径多用 120.95 µs。独立 profiler 在八次调用中记录到八个 `glm_verify`。模型链四次 MatMul 的设备时长中位数依次为 124.99、3.21、3.17、20.40 µs，Triton 递推为 24.79 µs。单 kernel 的 profiler 时长为 308.19 µs；表内使用整段调用计时。

普通 Verify 的记录可直接交给该版本的 A5 Triton Commit。对接受前缀 0、1、3、6，覆盖原始 key_gate 后再提交，FP32 checkpoint 与使用融合算子实际写出的两份 BF16 记录逐 token 计算的参考结果最大绝对误差为 7.46e-9。

用同一批 BF16 输入和权重比较公开 Python 入口与独立 CPU 标杆的五项结果：本 rank 的输出投影、卷积历史、checkpoint、correction 和 key_gate。启用 A5 派生记录时还比较 decay 和归一化 K。普通 Verify 必须保留 checkpoint 原值。延迟 Verify 先提交上轮接受前缀，再写本轮记录。[接口与状态布局](../../../fla/ops/ascendc/kda/glm_kda_recover_ssm/docs/api.md) · [CPU 标杆](scripts/glm_kda_recover_ssm.py)

## 精度与分支覆盖

目标为 Ascend 950，head 维度为 128。精度集使用三个固定种子，每个种子覆盖下列五行。权重、输入和初态在 [-0.1, 0.1] 采样，RMSNorm 权重在 [0.8, 1.2] 采样。ATK 采用 `mixed_tolerance_bm`。另用公开入口测试逐位核对普通模式的 checkpoint、非活动页和未写记录。[精度集](atk_glm_kda_recover_ssm.json) · [公开入口测试](../../stable_abi/test_glm_kda_recover_ssm.py)

| 精度 case ID | Verify 模式 | checkpoint / RMSNorm 权重 | 主要边界 |
|---|---|---|---|
| 0、5、10 | 普通 | FP32 / FP32 | 同批两条请求，长度分别为 3、6 |
| 1、6、11 | 普通 | BF16 / BF16 | 页 0 占位，时间维在通道维之前的卷积缓存 |
| 2、7、12 | 延迟 | FP32 / FP32 | 每条 6 个 token，上轮接受 0 或 6 个 |
| 3、8、13 | 延迟 | FP32 / BF16 | 每条 8 个 token，记录行与页索引独立 |
| 4、9、14 | 普通 | BF16 / FP32 | 同批两条请求，长度分别为 3、4 |

上述五行通过公开 ACLNN 入口分派。Host 按 checkpoint 和 RMSNorm 权重 dtype 选择四种递推设备程序，普通和延迟模式共用相同 dtype 的程序。该 DirectInvoke 实现没有 GE TilingKey。确定性和内存检查使用 case 0–4。

CPU 标杆的普通 Verify 对照 vLLM #66551 的 Triton 递推核，在 Q=6、8 上核对递推输出及两项记录。延迟 Verify 另用显式提交与连续两轮验证核对接受 0、1、部分及全部的状态更新。[上游版本](https://github.com/vllm-project/vllm/pull/66551) · [CPU 回归](scripts/test_reference.py)

## 复现

安装包含该算子的 Ascend 950 wheel，加载对应 CANN 环境，从仓库根目录执行：

```bash
python -m pytest -q tests/atk/glm_kda_recover_ssm/scripts/test_reference.py
python tests/stable_abi/test_glm_kda_recover_ssm.py --device 0 --model
for scope in accuracy determinism mssanitizer performance; do
    bash tests/atk/run_test_cpu.sh -op=glm_kda_recover_ssm -soc=ascend950 -scope="$scope" -npu_device_id=0 || exit 1
done
```

CPU 回归 13/13。此前 Ascend 950 wheel 的 ATK 精度 15/15，确定性 5/5（每例 50 次）。该 wheel 的公开入口通过普通 Verify、连续两轮延迟 Verify、四项非法输入和模型形状的五输出对照。另测 N=15、16、17、32、48、63、64、65、80、96，覆盖 head 分组、非对齐行距及跨 16 行的尾块。

全核 mssanitizer 检查尚未通过。ATK 任务汇总为 5/5，但设备检查出现通信超时。独立调用复现了记录解析错误和 Vector 片上 UB 越界警告。另一份诊断构建在状态、归约和临时向量三个 UB 缓冲前后放置保护区，模型与上述十种 head 数均通过，主动破坏保护区能触发输出对照失败。

## 原始记录模式的历史性能

合成 BF16 权重，B=1、T=S=6、H=4096、N=64、D=128。测量单个 TP rank 的完整 ACLNN 第二段，从输入投影到输出投影。设备事件在调用前后打点。两版 workspace 均为 894,976 B。旧版预热 4 次、测量 10 次，新版分 4 轮，各预热 4 次、测量 10 次，表中取各版本全部样本的中位数。[性能集](atk_glm_kda_recover_ssm_perf.json)

| Verify 模式 | 七 kernel 基线 | 单 kernel 正式 wheel | 加速比 |
|---|---:|---:|---:|
| 普通 | 2,145.3 µs | 405.9 µs | 5.29× |
| 延迟，上轮接受 3 个 token | 2,401.8 µs | 457.8 µs | 5.25× |

ATK profiler 在两种模式各 20 次调用中均记录到 20 个 `glm_verify` 任务。普通和延迟的 kernel 时长中位数分别为 364.0 和 407.3 µs。表内加速比使用相同的完整调用口径，模型服务和跨 rank 归约耗时另行测量。

### 原始记录版本的 AIC MTE2 搬运诊断

在同一 A5 上保留模型形状、权重布局、分块、核数及跨核同步，仅替换设备侧工作，用完整设备事件做对照。两份投影对照都关闭 Vector 卷积和递推，并给输出投影提供同布局的输入。

| 普通 Verify 诊断 | 设备事件中位数 | GM → L1 数据量（profiler KB） | AIC MTE2 指令数（28 核合计） |
|---|---:|---:|---:|
| 只执行四个矩阵投影 | 279.6 µs | 294,080.5 | 9,352 |
| 只执行相同面板的 GM → L1 读取 | 263.2 µs | 294,063.0 | 9,352 |
| 只保留调度和同步 | 28.7 µs | — | — |

投影达到同访存模式纯读取有效带宽的 94.1%。扣除公共同步时间后约为 93.5%。在保留递推的另一个诊断中，将 QKV 投影的 K 维工作减半，完整调用降至普通 352.6 µs、延迟 387.7 µs，说明投影位于整层关键路径。减半实验只用于定位，不生成可用输出。正式版本保留完整 K 维、逐 token 递推与延迟提交语义。
