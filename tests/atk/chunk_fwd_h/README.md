# ChunkFwdH ATK 工程

本目录提供 `chunk_fwd_h` 的 ATK 单算子工程，包含 `executor_chunk_fwd_h.py`、
`gen_chunk_fwd_h.py`、`chunk_fwd_h.yaml`、`atk_chunk_fwd_h.json`、
`atk_chunk_fwd_h_perf.json` 和 `atk_chunk_fwd_h_mss.json`。测试仅通过稳定入口
`fla_npu.ops.ascendc.chunk_fwd_h` 调用算子，不加载 legacy dispatcher。

## 输入约束

- `k/w/u` 均为 BF16 BNSD rank-4 tensor；`k=[B,HK,T,128]`，`w/u=[B,HV,T,128]`。
- `K` 和 `V` 固定为 `128`，`chunk_size` 固定为 `64`，`save_new_value` 固定为 `true`。
- `g` 与 `gk` 必须且只能提供一个；二者均支持 BF16/FP32。
- g-only 模式使用 `g=[B,HV,T]` 和 raw key，要求 `HV >= HK` 且 `HV % HK == 0`。
- gk-only 模式使用 `gk=[B,HV,T,128]`，且 `k` 为 prepared `kg`，要求 `HK=HV`。
- `initial_state` 支持空、BF16 或 FP32；`state_v_first=false/true` 时末两维分别为
  `[K,V]`/`[V,K]`。
- 变长模式使用 BNSD 容器且要求 `B=1`；`cu_seqlens` 从 0 开始、以 `T` 结束并严格递增。
- `chunk_indices` 为空时由稳定入口生成；非空时必须使用 sequence-major 规范顺序。
- 正向矩阵覆盖连续 tensor 和非连续 ND view；私有 NPU format 不属于本接口范围。

## 标杆来源

`torch_custom/fla_npu/test/test_fwd_h.py`；
`fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/README.md`

CPU 标杆、输入构造、`run_cpu`、`run_npu` 和 `FunctionApi` 均在本目录的
`executor_chunk_fwd_h.py` 中实现；公共文件只提供基础工具函数。标杆按 sequence、value head
和 chunk 展开递推，并复现 kernel 的 BF16 写回、FP32 矩阵乘累加、state dtype 转换和
`use_exp2` 计算语义。CPU 与 NPU 节点使用相同 seed 和量化输入，ATK 使用
`mixed_tolerance_bm` 比较全部可见输出。

## SOC 支持

YAML 元信息覆盖 `ascend910b`、`ascend910_93` 和 `ascend950`，可配合统一脚本的
`-soc=ascend910b|ascend910_93|ascend950` 使用。提交的 JSON 用例使用 `soc=all`，同一矩阵
用于 A2、A3、A5。

## 默认用例

| 文件 | 用例数 | 用途 | 关键覆盖 |
| --- | ---: | --- | --- |
| `atk_chunk_fwd_h.json` | 200 | 精度 | 40 条功能/边界专项 + 5 组完整 32 项模板矩阵 |
| `atk_chunk_fwd_h_perf.json` | 44 | 性能 | 12 条模型/专项场景 + 32 项模板矩阵 |
| `atk_chunk_fwd_h_mss.json` | 32 | 确定性与内存检测 | 每个顶层模板实例一条 |

精度矩阵的 case 0-39 覆盖最小输入、分核、g/gk、state 生命周期、tail、变长和非连续 view；
case 40-71、72-103、104-135、136-167、168-199 分别覆盖 dense tail=1、整 chunk、
dense tail=63、terminal no-final 和 varlen explicit-index 的完整模板矩阵。性能矩阵包含
`B=2,HK=16,HV=32,T=11264` 目标场景、对应 B=1/initial-state 对照、完整模板矩阵和变长/模型
shape。`atk_chunk_fwd_h_mss.json` 同时供 determinism 与 mssanitizer scope 使用，默认均执行
完整 32 项模板矩阵。

### TilingKey 覆盖

顶层模板参数依次为 gate dtype、`V_DIM`、g/gk、exp/exp2、state dtype 和 state layout。
`V_DIM=128` 固定，其余五项各有两个取值，共 `2 x 1 x 2 x 2 x 2 x 2 = 32` 个实例。
下表数值来自当前 CANN 9.1 构建产物，不作为跨版本公共语义；选择条件依次表示
`gate dtype / gate mode / exponent / state dtype / state layout`。普通 accuracy 使用整 chunk，
边界 accuracy 列依次为 tail=1、tail=63、no-final 和 varlen case。A2/A3/A5 clean build
均确认 32-key metadata 与 wrapper 映射；实际选择只记录 host/runtime 已加载的 key，未执行的
组合明确标为未验证。

| TilingKey | 选择条件 | 普通 accuracy | 边界 accuracy | performance | determinism / MSS | 适用 SOC | 编译映射证据 | 实际选择证据 |
| ---: | --- | ---: | --- | ---: | ---: | --- | --- | --- |
| 10 | BF16 / g / exp / BF16 / `[K,V]` | 72 | 40/104/136/168 | 7 | 0 | A2/A3/A5 | A2/A3/A5 | A2 runtime |
| 4106 | BF16 / g / exp / BF16 / `[V,K]` | 73 | 41/105/137/169 | 8 | 1 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 2058 | BF16 / g / exp / FP32 / `[K,V]` | 74 | 42/106/138/170 | 9 | 2 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 6154 | BF16 / g / exp / FP32 / `[V,K]` | 75 | 43/107/139/171 | 10 | 3 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 1034 | BF16 / g / exp2 / BF16 / `[K,V]` | 76 | 44/108/140/172 | 11 | 4 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 5130 | BF16 / g / exp2 / BF16 / `[V,K]` | 77 | 45/109/141/173 | 12 | 5 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 3082 | BF16 / g / exp2 / FP32 / `[K,V]` | 78 | 46/110/142/174 | 13 | 6 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 7178 | BF16 / g / exp2 / FP32 / `[V,K]` | 79 | 47/111/143/175 | 14 | 7 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 522 | BF16 / gk / exp / BF16 / `[K,V]` | 80 | 48/112/144/176 | 15 | 8 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 4618 | BF16 / gk / exp / BF16 / `[V,K]` | 81 | 49/113/145/177 | 16 | 9 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 2570 | BF16 / gk / exp / FP32 / `[K,V]` | 82 | 50/114/146/178 | 17 | 10 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 6666 | BF16 / gk / exp / FP32 / `[V,K]` | 83 | 51/115/147/179 | 18 | 11 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 1546 | BF16 / gk / exp2 / BF16 / `[K,V]` | 84 | 52/116/148/180 | 19 | 12 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 5642 | BF16 / gk / exp2 / BF16 / `[V,K]` | 85 | 53/117/149/181 | 20 | 13 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 3594 | BF16 / gk / exp2 / FP32 / `[K,V]` | 86 | 54/118/150/182 | 21 | 14 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 7690 | BF16 / gk / exp2 / FP32 / `[V,K]` | 87 | 55/119/151/183 | 22 | 15 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 30 | FP32 / g / exp / BF16 / `[K,V]` | 88 | 56/120/152/184 | 23 | 16 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 4126 | FP32 / g / exp / BF16 / `[V,K]` | 89 | 57/121/153/185 | 24 | 17 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 2078 | FP32 / g / exp / FP32 / `[K,V]` | 90 | 58/122/154/186 | 25 | 18 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 6174 | FP32 / g / exp / FP32 / `[V,K]` | 91 | 59/123/155/187 | 26 | 19 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 1054 | FP32 / g / exp2 / BF16 / `[K,V]` | 92 | 60/124/156/188 | 27 | 20 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 5150 | FP32 / g / exp2 / BF16 / `[V,K]` | 93 | 61/125/157/189 | 28 | 21 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 3102 | FP32 / g / exp2 / FP32 / `[K,V]` | 94 | 62/126/158/190 | 29 | 22 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 7198 | FP32 / g / exp2 / FP32 / `[V,K]` | 95 | 63/127/159/191 | 30 | 23 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 542 | FP32 / gk / exp / BF16 / `[K,V]` | 96 | 64/128/160/192 | 31 | 24 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 4638 | FP32 / gk / exp / BF16 / `[V,K]` | 97 | 65/129/161/193 | 32 | 25 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 2590 | FP32 / gk / exp / FP32 / `[K,V]` | 98 | 66/130/162/194 | 33 | 26 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 6686 | FP32 / gk / exp / FP32 / `[V,K]` | 99 | 67/131/163/195 | 34 | 27 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 1566 | FP32 / gk / exp2 / BF16 / `[K,V]` | 100 | 68/132/164/196 | 35 | 28 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 5662 | FP32 / gk / exp2 / BF16 / `[V,K]` | 101 | 69/133/165/197 | 36 | 29 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 3614 | FP32 / gk / exp2 / FP32 / `[K,V]` | 102 | 70/134/166/198 | 37 | 30 | A2/A3/A5 | A2/A3/A5 | 未验证 |
| 7710 | FP32 / gk / exp2 / FP32 / `[V,K]` | 103 | 71/135/167/199 | 38 | 31 | A2/A3/A5 | A2/A3/A5 | A2 runtime |

## 执行方式

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_fwd_h -npu_device_id=0
bash tests/atk/run_test_cpu.sh -op=chunk_fwd_h -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=chunk_fwd_h -npu_device_id=0 -scope=performance
bash tests/atk/run_test_cpu.sh -op=chunk_fwd_h -npu_device_id=0 -scope=determinism
bash tests/atk/run_test_cpu.sh -op=chunk_fwd_h -npu_device_id=0 -scope=mssanitizer
bash tests/atk/run_test_cpu.sh -op=chunk_fwd_h -scope=gen_cases
```

`gen_cases` 默认传入 `-dt 100 -en 0`，只执行 ATK case 模板生成。仓内三份冻结 JSON 由以下
命令重建：

```bash
python3 tests/atk/chunk_fwd_h/gen_chunk_fwd_h.py \
  --output-dir tests/atk/chunk_fwd_h \
  --summary
```

冻结 JSON 的 case id、`case_key` 和 seed 由生成器固定；修改矩阵后需要重建并复核三份 JSON。

## A5 CP 首段融合验证（2026-12-10）

本轮使用外部冻结的 accuracy200.json 和 checks20.json，通过公开 Stable-ABI 入口和
原 ATK mixed_tolerance_bm 标杆验证，未更改值域或容差。设备为 28 AIC / 56 AIV 的
Ascend950PR，CANN 9.2.0-beta.2。CP 保留独立 key 266 和半核准入；中间段用原递推
两遍生成 R/M，首段正式计算后不重放；全部 Vector 算术采用 VF。

200 例精度、518 项输出比较全部通过；20 例各 50 次重复全部逐位一致；同 20 例的
instrumented mssanitizer 共 66 次 kernel 检查均无错误。8 组独立输入双 stream 检查
通过。主 case 不含正式输出的显存峰值增量为 38MiB，同口径基线为 54MiB。

B=1、HV=8、T=11264、K=V=128、BT=64 的 12 个 g/gk、gate/state dtype 模型配置，
在上述门禁通过后用 msprof 测量：5 次预热、20 次采样，每次调用全部目标 kernel 的
Task Duration(us) 求和取中位数。g-only HK=4，gk-only HK=8；exp2、VK 布局、输出 final。
最终按 70/35/35/36 chunk 分四段，三阶段 blockDim 为 24/16/24。
基线 535.685–571.443μs，CP 363.643–380.157μs，逐例加速 1.462–1.515×。
12 组中 4 组达到 1.5×，全部未达到延迟减半；性能目标未全部满足。
次级 ACL event 口径加速约 1.17–1.26×，不替代上述 kernel 口径。

CPU 规划回归可在仓库根执行，不依赖 CANN：

```sh
g++ -std=c++17 -O2 \
  -I fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host \
  tests/atk/chunk_fwd_h/host/cp_planner_test.cpp -o /tmp/chunk_fwd_h_cp_planner_test
/tmp/chunk_fwd_h_cp_planner_test
```

本轮冻结验收资产 SHA256（与仓内默认用例矩阵分开）：

- accuracy200.json：`a0833e919d3d660065eb1285230600180348b68b3b0876c087abd3dd9141ca49`
- checks20.json：`36aa0d52f2fc96f2d5f8f0d63c7bcd58c2a072bcf1aaf6e35a54d178c03b0015`

A2/A3 编译、双平台 NPU CI 和 GDN Example/ST 未在本轮执行，不能由上述 A5 单算子结果代替。

## A5 CP 单 head 预取对照实验（2026-12-11）

恢复 Cube/Vector 两侧 FP32 scalar-g 单 head work unit 的跨 chunk lookahead，移除
`!cpReplay` 排除条件，Summary 和 Replay 均适用。独立 CP key 266、半核准入、分段、
VF 算术、workspace 和公开接口沿用前一版本。

在相同 CANN、Ascend950PR_9579（28 AIC / 56 AIV）上重新构建 release/sanitizer，
安装后的 op_api 与 kernel 文件均与本轮产物一致。沿用上述冻结 accuracy200/checks20
及相同双标杆标准：正式 ATK 精度 200/200、完整输出比较 518/518 通过；20 例各 50 次
逐位确定性通过；20 例插桩 memcheck 的 66 次 kernel 检查全部无错误。8 组独立输入
双 stream 检查通过，主模型不含正式输出的显存峰值增量仍为 38MiB。

正确性门禁通过后，同一卡分别重测恢复前 CP、恢复后 CP、原始基线，每组覆盖全部
12 个原模型配置，固定 5 次预热、20 次采样及每次目标 kernel 耗时之和的中位数。
第二轮交换恢复前/恢复后的采集顺序。原模型 shape、gate/state dtype 和属性均未更改。

两轮均未观察到恢复预取的性能收益。第二轮无初态和 FP32 初态的四个 g-only 配置
耗时增加 2.17%–3.24%；BF16 初态的两个配置增加约 0.30%，gk 六个配置变化在
±0.18% 内。主模型（g、无初态、FP32 gate）恢复前 377.797μs，恢复后 386.006μs，
原始基线 568.559μs；恢复后对基线为 1.473×。本轮 12 个配置均未达到 1.5×。

恢复版本通过正确性门禁。根据两轮实测，最终保留 `!cpReplay` 条件，CP 使用通用逐 chunk 流水。
A2/A3、其他 SoC 和端到端 Example/ST 未在本轮执行。

## A5 CP 分段摘要优化（2026-12-12）

中间段两趟原递推在 Stage1 VF 中直接生成 Stage2 的右矩阵。转移矩阵递推在寄存器中
计算 `+0.0 - P`，省去清零 U 缓冲区及对应同步。gk-only 首段和重放复用已写回的
`v_new` 作为右矩阵。中间段在重放阶段沿用摘要阶段的核数，尾段接替首段的核数。
28 AIC 的模型按 64/32/32/15/33 chunk 分五段，三阶段 blockDim 为 28/16/28。
主机分段回归通过 768 组。

Ascend950PR_9579、CANN 9.2.0-beta.2 上正式 ATK 精度 200/200，双标杆比较 518/518。
20 例各 50 次逐位一致，20 例 mssanitizer 的 66 次 kernel 检查均无错误。
8 组双 stream 检查通过，主模型不含正式输出的显存峰值增量为 40,768,512 B。

通过门禁后，在物理卡 1 上重测原始基线、优化前 CP 和优化后 CP。
每例预热 5 次、采样 20 次，取每次公开调用全部目标 kernel 的 Task Duration(us)
之和的中位数。

| case | 原始基线 μs | 优化前 CP μs | 优化后 CP μs | 对原始基线加速比 |
| --- | ---: | ---: | ---: | ---: |
| 2170 | 563.640 | 377.155 | 365.327 | 1.543× |
| 2171 | 563.958 | 378.178 | 365.831 | 1.542× |
| 2172 | 550.176 | 378.627 | 365.818 | 1.504× |
| 2173 | 550.216 | 378.640 | 365.708 | 1.505× |
| 2174 | 565.572 | 378.757 | 366.525 | 1.543× |
| 2175 | 565.966 | 378.931 | 368.149 | 1.537× |
| 2176 | 548.731 | 375.901 | 364.475 | 1.506× |
| 2177 | 553.381 | 377.220 | 365.239 | 1.515× |
| 2178 | 532.483 | 366.675 | 354.205 | 1.503× |
| 2179 | 537.176 | 368.075 | 355.350 | 1.512× |
| 2180 | 550.072 | 377.340 | 365.601 | 1.505× |
| 2181 | 555.285 | 379.256 | 366.921 | 1.513× |

物理卡 1 的 12 组加速比为 1.503–1.543×，物理卡 5 的验收后复测为 1.504–1.546×。
物理卡 5 的早期筛选中 2178 和 2180 分别为 1.498× 和 1.492×，两例接近 1.5×。
结果及原始 msprof 索引位于服务器
`/home/annyqw/requirement/chunk_fwd_h_T01_20261209/acceptance_200_20/v9_summary_share_20261212/`，
文件为 `gate.json`、`performance_comparison_card1_final.json` 和
`performance_comparison_share_final.json`。
