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


## 2026-12-12 检视修复版独立重验

基于 beb4fed0c1e17e9b1273b7bad9c1eb1a1e9ac110 的本地修复。BF16 StateT 仅 CP S=1，FP32 StateT 28 AIC 主 case 五段切点 `[0,64,96,128,143,176]`，blockDim `28/16/28`。此前四段数据为历史版本，不用于本轮验收。host 回归与 planner 头文件现位于同一 checkout，编译命令见 [host/README.md](host/README.md)。

普通/sanitizer 两版源码哈希相同，各 129 个 key。精度冻结原 18 条与接入补充 182 条，共 200/200；确定性 20/20 各 50 次；memcheck 20/20；附加 racecheck 5/5；BF16 衰减反例 8/8；distinct-input 多流 8/8。未改变标杆、阈值、seed 或随机值域。memcheck 58 次、racecheck 25 次 kernel 均有无错误结束记录。

Ascend950PR_9579，28 AIC/56 AIV，CANN 9.2 beta2，物理卡 5；额外分配峰值（扣除输出）40,768,512 B。普通对象 SHA256 `2565583da154999107f93cb85831e0bbb17de735a43fcf3583a4ad2012578547`，sanitizer 对象 `87d9566767b72a10392eb58dfec00b2250042db0cb9e4a9bd6a6dc2258fb7a81`。

门禁全部通过后，同卡三版对照 msprof：每项 5 次预热、20 次采样，表为整次调用目标 kernel 耗时和的中位数。

| ID / 模式 / gate / state | 原始基线 μs | 修复前五段 μs | 修复版 μs | 对基线加速 | 相对修复前耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2170 / g / bf16 / none | 562.403 | 366.707 | 366.168 | 1.536× | -0.15% |
| 2171 / g / fp32 / none | 563.203 | 366.171 | 366.450 | 1.537× | +0.08% |
| 2172 / g / bf16 / bf16 | 549.003 | 366.887 | 554.629 | 0.990× | +51.17% |
| 2173 / g / fp32 / bf16 | 549.462 | 366.098 | 554.538 | 0.991× | +51.47% |
| 2174 / g / bf16 / fp32 | 563.021 | 368.156 | 368.539 | 1.528× | +0.10% |
| 2175 / g / fp32 / fp32 | 564.538 | 368.465 | 368.305 | 1.533× | -0.04% |
| 2176 / gk / bf16 / none | 550.030 | 364.072 | 362.944 | 1.515× | -0.31% |
| 2177 / gk / fp32 / none | 549.599 | 364.318 | 365.083 | 1.505× | +0.21% |
| 2178 / gk / bf16 / bf16 | 536.288 | 352.942 | 533.474 | 1.005× | +51.15% |
| 2179 / gk / fp32 / bf16 | 533.818 | 354.197 | 533.374 | 1.001× | +50.59% |
| 2180 / gk / bf16 / fp32 | 551.509 | 362.560 | 365.849 | 1.507× | +0.91% |
| 2181 / gk / fp32 / fp32 | 551.921 | 366.654 | 366.433 | 1.506× | -0.06% |

原始 msprof CSV 和验收日志已随本轮验证归档。这些是单算子模型 shape 结果；A2/A3 本轮硬件回归、跨版本 ABI owner 审核及完整模型链路尚未完成。BF16 恢复舍入语义后多段提速消失，不能将精度通过等同于所有性能目标达标。
