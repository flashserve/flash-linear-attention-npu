# 六个外层非连续 view：A5 验收

接口约定和一段式写法见 [非连续实现约定](noncontiguous.md)。H96、B1–16、末维 stride=1，保留原始 view、storage_offset 和原地写回；数据计算与精度政策保持不变。

2026-12-11，在原 A5 环境使用 CANN 9.2.0、torch/torch_npu 2.12.0、官方最新 CATLASS daily 2.3.1.dev20261207 构建并安装新 wheel。

- 非连续精度与完整存储保护：50 项通过，包括 B1–16 × 两种 checkpoint dtype、奇数 padding/offset、外层轴置换/反转、大 V stride、变长、空页和 C0。
- 连续/原有精度：22 项；最终边界/确定性：16 项；静态非法输入拒绝：26 项。
- 直接 ACLNN：70 项（14 项合法，56 项拒绝），保留旧一维兼容入口并检查真实 storage 大小、偏移、越界与重叠。
- 图回放：18 次（原布局、padded、permuted，各两种 dtype × 三组动态元数据）；原模型 Commit 接续：2 种 dtype。
- 固定模型补丁 NPU 调用：10 项。独立 PR25571 实际方法 → 真算子：76 项（原布局34、六张量 padded34、permuted8；原布局的 history/checkpoint 已带 padding），覆盖权重准备、准入、17 实参和别名、connector、O 投影/输出缓冲。
- 算子 CPU：79 passed、1 skipped、152 subtests；模型调用级 CPU：71 passed、74 deselected。独立模型使用合成投影和 identity O 投影，未加载整模型或运行多卡 HCCL。
- 9 个原模型 blob、34 个来源 hash、固定模型补丁应用一致性检查通过；构建生成的两个资源 manifest 和 kernel/builder 源码 hash 相符，公开 Python wrapper 与 wheel 内文件一致。
- 模型 Ruff、格式、拼写、Markdown、Actions、package、logger、长函数、symbolic meta 和文档5条链接检查通过。已运行 format.sh ci；Windows 缺少 /bin/bash、shellcheck 及部分 python3 hook，完整 Linux/仓库 NPU CI 待完成。

回归中发现连续 checkpoint 带 offset 时通用 nd_tensor 使用逻辑 storage shape，已在本算子 Stable 桥接显式保留真实 storage 大小；修复后重新构建并执行本页全部检查。共享 helper 未修改。

## 连续输入性能回归

32 组均达到 2×，范围 **2.347–2.984×**。新 wheel 每点五个独立进程样本，十次预热，完整调用设备 kernel 耗时之和的中位数；包含 metadata 准备，排除输入恢复、投影、通信和 Python 提交间隙。Triton 复用同环境/同 fixture 的冻结 H96 样本。这是连续输入性能，不声称非连续布局或整模吞吐也有相同加速。

| checkpoint | B | Triton μs | CATLASS μs | 加速 |
|---|---:|---:|---:|---:|
| FP32 | 1 | 46.751 | 15.667 | 2.984× |
| BF16 | 1 | 46.228 | 15.706 | 2.943× |
| FP32 | 12 | 228.292 | 96.794 | 2.359× |
| BF16 | 12 | 227.628 | 85.637 | 2.658× |
| FP32 | 16 | 301.994 | 123.995 | 2.436× |
| BF16 | 16 | 300.825 | 117.881 | 2.552× |

## 身份与复现

- wheel SHA256：`bf70fcb503f802d02f718e2d4a37685702a788ccc711937d696e0f4b174f0ca8`。
- 证据包 SHA256：`b1deec1d828f5e9dcc61758a849aca52692a5f24e4bcf1b657b38d1cf7b07208`。
- A5 证据：`/home/z00879345/a5-glm-pd-verify-20261211/pr1590-strided/strided-evidence.tar.gz`。
- [逐项结果、32组性能与源文件身份](noncontiguous-validation-data.json)；[独立模型76项结果](noncontiguous-model-data.json)。
- 运行 [测试目录](../../../../../../tests/standalone/glm_kda_pd_verify/README.md) 中的 check_strided、check_workspace、check_native、check_contract、check_final_edges、check_model_call 与 collect-grid。
- 既有整层/Prepared 的历史 sanitizer 告警和仓库全量 CI 边界仍见 [先前验收](validation.md)，本次普通 PD 布局验证不代替它们。
