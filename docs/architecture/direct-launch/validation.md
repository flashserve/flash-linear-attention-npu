# 开发验证记录：未完成正式验收

接口与设计基线：`da487f99bcdcc73a65ffb61773eb45d41d2a91c2`。
本文件是开发期证据，不能替代四个算子的 ATK 验收记录。

## 已执行检查

| 检查 | 2026-12-07 实际结果 | 结论边界 |
| --- | --- | --- |
| 四个函数签名与当前 `_stable.py` 的 AST 比较 | 4/4 一致 | 仅覆盖参数、参数种类和默认值；公开函数尚未改动 |
| `python tests/test_cann_direct_launcher.py` | 6/6 通过 | CPU 上的生成器边界和 device 参数顺序检查 |
| 生成器、构建器、ABI 检查器语法检查 | 通过 | 不代表 Ascend C 编译或运行通过 |
| C11 / C++17 编译两份 C ABI header，并检查 stage envelope 大小 | 通过 | A5 host，`sizeof(FlaDirectStage)=56`；不代表完整 SDK 已实现 |
| CANN host serializer 与生成 wire 的全部字段、大小一致性检查 | 通过 | 真实 CANN serializer，wire 328 字节 |
| 当前 `kda_fwd`/FP32 beta 直接启动库的干净目录编译 | 通过（exit 0，有 warning） | CANN 9.2.0-beta.2、DAV_3510；原型，无 PyTorch C++ ABI |
| CANN host tiling fixture 调用 | 成功 | 最小 dense case；wire 328 字节、blockDim=28、key=2；绕过 L2 |
| 最小 case 的 workspace 地址探针 | 通过 | 核内读取的 workspace 基址等于传入值，user workspace 偏移 16MiB |
| 当前源码的独立设备冒烟 | **1/1 通过** | o / Aqk / Akk 全部有限，仅为开发冒烟，不是公开入口精度验收 |
| 已保存输入与现有 FP64 数学标杆的完整数组误差统计 | 已执行，见下表 | 原始误差诊断，没有 ATK 精度 PASS/FAIL 结论 |
| NPU 执行的生成器、构建器、ABI 检查器、C header、smoke.py、fixture.cpp 与本地文件 SHA-256 比较 | 6/6 一致 | 锁定开发冒烟实际测试的源码 |

设备冒烟的完整复现命令见 [tests/cann_direct_launch](../../../tests/cann_direct_launch/README.md)。
固定 B=1、T=64、HK=HV=1、K=V=128、BSND、BF16 QKV、FP32 g/beta；无初态、
packed 或 gate/norm/sigmoid 融合。seed=20260810，QKV 均匀分布 `[-0.1, 0.1)`，
g=-0.01，beta=0.5，scale=0.125。该输入没有替换或修改正式 ATK 生成器。
本次原 tiler 返回 workspace=34,112,512 bytes；它是分配容量，不是峰值显存实测。

| 输出 | 完整比较元素数 | 非有限值数 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| o | 8192 | 0 | 1.313855e-5 | 1.767122e-6 | 0.003726777 |
| Aqk | 4096 | 0 | 4.713907e-5 | 4.342339e-6 | 0.002831054 |
| Akk | 4096 | 0 | 2.018088e-4 | 1.641884e-5 | 0.000239864 |

上述诊断复用现有 KDA forward executor 的 FP64 数学函数，不加载 ATK runner，
不执行 `mixed_tolerance_bm`，不能算作正式精度验收通过。没有屏蔽任何已请求输出区域。
正式四算子公开入口 ATK 执行 **0 条**；通过数尚未产生。

开发期早期原型曾同步报 507015（MTE 非法 GM 地址）；后续还出现过输出未写入的 NaN。
后者定位为 bisheng 默认 `TILING_KEY_VAR=0` 使原文件实例化了空 A5 分支。
当前版本在包含 CANN 头前固定 Key=2，保留 workspace/tiling 尾参数顺序、
`may_alias` word copy 与 `--cce-auto-sync=off`，在干净目录重新编译及冒烟成功。
前期失败没有计入任何验收通过数。

当前 standalone 编译保留 26 条 warning，来自 GM_ADDR host cast 的 ignored attribute
及现有 Catlass header 的 duplicate inline。它们不影响此次构建退出码，但不能据此声明
全产品、全版本编译门禁通过。

## 环境阻塞与失败

测试使用独立 conda 环境，不修改共用环境。

- A5：Ascend950PR / DAV_3510，CANN `9.2.0-beta.2`，PyTorch `2.9.0+cpu`，
  torch_npu `2.9.0.post9`。
- 当前主线的选定算子 wheel 构建未成功。命令：

  ```bash
  FLA_NPU_SOC=ascend950 \
  FLA_NPU_OPS=chunk_kda_fwd,chunk_kda_bwd,chunk_gated_delta_rule_fwd,chunk_gated_delta_rule_bwd \
  FLA_NPU_BUILD_ARGS=-j8 \
  python -m pip wheel --no-build-isolation --no-deps . -w "$TASK_ROOT/baseline-dist"
  ```

  `ChunkKdaFwdFused` 的编译报：
  `The total stack object size (14368) exceeded vf stack size (6144)`。
  随后 fatbin 链接找不到该失败编译的 AIV object，并返回构建失败。此结论针对上述
  固定基线和环境，不能外推为所有 CANN 版本均失败。
- A2：提供的测试节点能完成 SSH 密钥认证，但 session channel 无法打开，未执行设备测试。

## 剩余交付条件

以下每项都必须完成，才可把四个 issue 作为已解决提交验收：

1. 实现设计中的四项完整 C SDK、共享 host tiling/plan、常量准备与异步资源所有权。
2. 实现 KDA backward 的 GVA Q/K 唯一写入和确定序归约；不能放开校验后直接使用
   当前要求 HK=HV 的实现。
3. 完成 GDN 的全部 stage 调度，逐 stage 覆盖 A2/A5 和 GVA 1…16。
4. 实现并验证有界 workspace。现有全序列中间缓冲区不能自动满足绝对 200M 口径。
5. 从 Stable ABI 接入公开 `fla_npu.ops.ascendc`，显式 direct 模式不静默回退。
6. 在可构建当前主线的环境完成全套 ATK 精度、确定性、mssanitizer、目标模型
   profiling 和显存峰值测量；归档用例总数与通过数。

所有正式精度、模型性能、峰值显存与确定性结果目前均为**未完成**。没有修改输入值域、
比较阈值、跳过策略或现有 ATK 资产。
