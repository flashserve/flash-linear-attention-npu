# ChunkGatedDeltaRuleFwd A2 路由性能记录

本记录对 `chunk_gated_delta_rule_fwd` 在 Ascend 910B（DAV_2201）上的两条前向路径做同条件对比：
Prepare/H/O 三段式路径与单 kernel Phase6 路径。接口、数学语义和支持范围不变，只调整稠密小规模
调用在 ACLNN 层的路径选择。

## 1. 环境与口径

| 项目 | 值 |
| --- | --- |
| 设备 | Ascend910B3（A2，64 GB HBM，20 AIC） |
| 驱动 / CANN | npu-smi 25.5.6 / CANN 9.2.0 |
| Python / 框架 | Python 3.12.13，torch 2.10.0+cpu，torch_npu 2.10.0.post7 |
| 软件基线 | `flash-linear-attention-npu` `92a96f3` |
| 构建 | `FLA_NPU_OPS=chunk_gated_delta_rule_fwd FLA_NPU_SOC=ascend910b python3 scripts/build_wheel.py` |
| 计时 | `torch.npu.Event` 同步前后打点，预热 5 次，采样 40 次，取中位数 |
| 精度 | 仓库 `tests/atk/chunk_gated_delta_rule_fwd/gdn_reference.py` 的 FP64 recurrence |

本机未安装 ATK，因此没有执行 `tests/atk/run_test_cpu.sh` 的正式精度/性能/mss 入口；精度使用
ATK executor 同一份 CPU FP64 标杆直接比对，性能使用同一输入、同进程外独立进程、同统计口径。

## 2. 基线：三段式路径的 stage 拆分

`B=1, Hv=8, T=2433, K=V=128, chunk=64, BNSD`，单次调用约 408 µs。按 kernel 拆分为：

| 阶段 | 耗时 | 说明 |
| --- | ---: | --- |
| `ChunkGatedDeltaRuleFwdPrepare` | 93.4 µs | cumsum、KKT、Solve、W/U |
| `ChunkFwdH` | 205.4 µs | 8 条递推链，仅占 8/20 个 AIC |
| `ChunkFwdO` | 58.1 µs | 304 个 chunk×head 任务，可用满核 |
| 转置 / Cast / 拷贝 | 41.0 µs | `g`/`beta` 转 BHT，输出搬运 |
| 合计 | ~398 µs | 与 event 中位数 408 µs 一致 |

`ChunkFwdH` 的任务数是 `B*Hv`，小 head 场景只有 8 个核工作；`ChunkFwdH` 与 `ChunkFwdO` 串行
提交，无法互相重叠。

## 3. 候选对比

Phase6 是单 kernel 融合实现：`BSND/TND` 由 kernel 按 token-major 直读，不需要 QKV 转置；
当 `P = B*Hv*ceil(V/128) < C` 且 `P <= C-P` 时，设备侧启用 HO 空闲流水，由 `P` 个生产者核执行
H 递推、其余 `C-P` 个核并发执行 O，天然覆盖小 head 场景。

同一构建内通过临时开关强制两条路径，逐 shape 对比（单位 µs，负数表示 Phase6 更快）：

| Shape（B, Hv, T, layout） | 三段式 | Phase6 | 变化 |
| --- | ---: | ---: | ---: |
| 1, 8, 2433, BNSD | 404.9 | 378.6 | +6.5% |
| 1, 8, 2433, BSND | 466.0 | 374.7 | +19.6% |
| 1, 16, 2433, BNSD | 516.5 | 493.7 | +4.4% |
| 1, 32, 2433, BNSD | 736.9 | 664.4 | +9.8% |
| 1, 8, 8192, BNSD | 1058.6 | 1018.5 | +3.8% |
| 1, 16, 8192, BNSD | 1385.2 | 1352.9 | +2.3% |
| 1, 32, 8192, BNSD | 2179.5 | 2057.5 | +5.6% |
| 2, 16, 8192, BNSD | 2168.9 | 2108.0 | +2.8% |
| 2, 8, 4096, BNSD | 762.4 | 755.3 | +0.9% |
| 8, 4, 8192, BNSD | 2269.1 | 2177.3 | +4.0% |
| 4, 16, 8192, BNSD | 3966.5 | 4126.6 | -4.0% |
| 2, 32, 4096, BNSD | 2082.6 | 2123.3 | -2.0% |
| 1, 48, 8192, BNSD | 3308.9 | 3321.2 | -0.4% |
| 1, 64, 16384, BNSD | 7744.3 | 8077.2 | -4.3% |
| 1, 32, 16384, BNSD | 3968.1 | 3986.9 | -0.5% |
| 1, 16, 32768, BNSD | 5025.3 | 5229.1 | -4.1% |

结论：

- `B*Hv<=32` 且 `T<=8192` 时 Phase6 稳定更快，`BSND` 收益最大（免去 QKV 转置）。
- `B*Hv>=64` 或 `T>=16384` 时三段式摊薄启动和 prepare 成本后反超，保持原路由。
- 变长（`cu_seqlens`）不套用该规则：`BSND` 变长 Phase6 实测慢 22%~25%，部分来自 varlen 任务轴差异。

## 4. 采用的规则

在 `aclnn_chunk_gated_delta_rule_fwd.cpp` 的 `UseA2PreparePath` 中，满足以下全部条件时选择原
Phase6 kernel：

1. 稠密调用（未提供 `cuSeqlensOptional`）；
2. 未携带仅三段式支持的扩展开关：`useExp2`、`useQkL2norm`、gate-in-kernel、beta sigmoid、
   `allowNegEigval`、`hOut`、`stateVFirst`；
3. `B*Hv <= 32`；
4. `T <= 8192`。

其余情况维持三段式路径，接口、输出顺序、dtype、layout 和支持范围均不变。

## 5. 精度

`B=1, Hk=Hv=8, T=512, K=V=128, chunk=64`，零初态、输出 final state，与 FP64 recurrence 对比：

| 输出 | max abs | mean abs |
| --- | ---: | ---: |
| `o` | 6.10e-05 | 1.08e-06 |
| `final_state` | 3.64e-04 | 1.11e-05 |
| `g_cumsum` | 1.91e-05 | 1.99e-06 |
| `A` | 9.77e-04 | 4.82e-07 |

在同一输入上分别执行两条路径，所有输出逐位一致（SHA-256 相同），说明路由切换不改变数值结果。

## 6. 复现

```bash
FLA_NPU_OPS=chunk_gated_delta_rule_fwd FLA_NPU_SOC=ascend910b python3 scripts/build_wheel.py
python -m pip install --force-reinstall --no-cache-dir --no-deps dist/<wheel>.whl

# 单 shape 计时；layout 可用 BNSD/BSND
python - <<'PY'
import torch, torch_npu
from fla_npu.ops import ascendc
B, H, T, K, V = 1, 8, 2433, 128, 128
...
PY
```

逐 stage 拆分使用 `torch_npu.profiler` 的 chrome trace，筛选
`ChunkGatedDeltaRuleFwdPrepare` / `ChunkFwdH` / `ChunkFwdO` kernel。

## 7. 限制

- A3（`ascend910_93`）与 A2 共用 DAV_2201/arch22 实现，但本地无 A3，未实测；行为应与 A2 一致。
- A5/A6 不走该路由，未受影响。
- 扩展开关、变长和 `V=256` 路径未改变，仍需 ATK 全量回归与 NPU CI 验证。
