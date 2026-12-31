# FlashGdnFwd 测试

DUT 只调用 `fla_npu.ops.ascendc.npu_flashgdn_fwd`。目标为 arch22 的 `ascend910b` / `ascend910_93`。
CPU 标杆和开发诊断不依赖 ATK；开发诊断不能替代 ATK 验收。

## 输入与结果

- Q/K/V 为 BF16，K=V=128，Hv 是 Hk 的正整数倍。定长 BSND/BNSD 是 `[B,T,H,128]` /
  `[B,H,T,128]`；三维 packed TND/NTD 去掉物理 B=1，`cu_seqlens` 从 0 到 T，重复边界表示空序列。
- g/beta 各自取 FP32 或 BF16，均为 `[B,T,Hv]` 或 `[T,Hv]`。核内 gate 要求传入 `a_log`，
  `dt_bias` 可省略（按零偏置计算）；两者均为 `[Hv]`，各支持 FP32、BF16 或 FP16。固化用例只传 FP32，
  其余两种 dtype 在候选空间中。不支持 `use_exp2=True`，负特征值选项依赖 beta sigmoid。
- 初态形状 `[N,Hv,128,128]`，定长 N=B，packed N 为序列数；`state_v_first` 时末两轴为 V,K。
  HT 跟随初态 dtype；无初态时 FP32。空序列保留初态，无初态则为零。
- `scale=None` 取 `128**-0.5`，仅支持 `chunk_size=32`。默认 `layout="BNSD"`、`disable_recompute=True`、`output_final_state=False`。
  显式传 `layout=None` 时，定长按 BSND、变长按 TND 解释，区别于省略该参数。
- 所有模式固定返回十元组，未请求的输出为 `None`。O 以 token 为先，维数随 Q/K/V。三维变长输入使用 `TND/NTD`，四维变长保留首维 1，也可传 `BSND/BNSD`。g/beta 同步保留首维。
- 可按照 `cu_seqlens` 提供展平的 `(序列号, 段内块号)`，每个非空段单独从块号 0 开始，省略时自动生成。

| 槽位 | 条件与物理形状 | CPU 计算 |
| --- | --- | --- |
| 0–1 `o,ht` | O 必返且与 V 同 dtype，HT 按 `output_final_state` 返回 | FP64 逐 token 递推，不使用 A 计算 O/HT |
| 2–3 `g_cumsum,A` | `disable_recompute`，FP32 `[B,T,Hv]`、BF16 `[B,Hv,T,C]` | 每个序列按公开 C=32 重置前缀和，独立求单位下三角逆，尾列清零 |
| 4 `beta_eff` | 核内 sigmoid，FP32 `[B,T,Hv]` | `sigmoid(beta)`，允许负特征值时乘 2 |
| 5 `h` | `return_intermediate_states`，BF16 `[B,NT,Hv,128,128]` | 每个真实块首 token 更新前的状态；packed NT 为各序列块数之和 |
| 6–7 `q_hat,k_hat` | `disable_recompute`，保留 Q/K 布局及物理 B 轴 | 核内归一化后转 BF16，否则与输入共用存储 |
| 8–9 `q_rstd,k_rstd` | 保存且核内归一化，FP32 `[B,Hk,T]` | `rsqrt(sum(x²)+1e-6)` |

[CPU 标杆](scripts/flashgdn_reference.py) 对照仓内 [GDN 递推](../chunk_gated_delta_rule_fwd/gdn_reference.py)
及 [Prepare 数学定义](../chunk_gated_delta_rule_fwd_prepare/scripts/cpu_golden.py)。令 `g` 为自然对数增量；
核内 gate 将其替换为 `-exp(a_log)*softplus(g+dt_bias)`。对每个 value head，按 `head // (Hv/Hk)` 选择 Q/K。
设 `D=exp(g_t)*S_prev`，则 `S_t=D+k_t⊗(beta_eff_t*(v_t-k_tᵀD))`，`o_t=scale*q_tᵀS_t`。
以 G 表示块内自然对数前缀和，A 是 `I+tril(beta_eff_i * <k_i,k_j> * exp(G_i-G_j), -1)` 的逆。

## 在仓库根执行

```bash
python -B tests/operators/flashgdn_fwd/test_flashgdn_reference.py -v

# 已安装本轮 wheel、OPP 并加载环境的 NPU 主机；默认 22 例、seed 1462、每例两次
python tests/atk/flashgdn_fwd/scripts/verify.py --device 0 --json /tmp/flashgdn.json

# 开发期跨 tile 复用回归；NTD 长序列按 FP16 a_log/dt_bias 复现历史首差输入
python tests/atk/flashgdn_fwd/scripts/verify.py --device 0 --seed 178326 --repeat 50 \
    --case reuse_ntd --case reuse_dense --case reuse_tnd --json /tmp/flashgdn-reuse.json

# 超过 40 条状态链，覆盖同一 AIV 多轮复用、同槽/异槽、空段及 HT→h 转置
python tests/atk/flashgdn_fwd/scripts/verify.py --device 0 --seed 178326 --repeat 50 \
    --case state_fp32_vk --case state_bf16_vk --case state_bf16_kv --case state_zero_vk \
    --case state_seed --json /tmp/flashgdn-states.json

# 单 token 的 VK 初态和 BHT 门控在同一 AIV 上接替使用索引区
python tests/atk/flashgdn_fwd/scripts/verify.py --device 0 --seed 177542 --repeat 200 \
    --case state_gate_index --json /tmp/flashgdn-index.json

# 供 msprof 包裹；仅调用 DUT，不算 CPU 标杆，不做 D2H 对比
python tests/atk/flashgdn_fwd/scripts/verify.py --mode route --device 0 \
    --case default --case initial --case full32 --case full_ntd --case full_tnd \
    --repeat 1 --json /tmp/flashgdn-route.json

# 六个默认模型，按 H20 对照的预热、采集次数调用
python tests/atk/flashgdn_fwd/scripts/verify.py --mode route --device 0 \
    --case perf1 --case perf2 --case perf3 --case perf4 --case perf5 --case perf6 \
    --warmup 2 --repeat 10 --json /tmp/flashgdn-models.json
```

`--case` 和 `--seed` 可重复。`--repeat` 包括首次调用。`route` 可增加 `--warmup`，记录同步前后墙钟均值，
不等同设备 kernel 时间或实际路由证据；需核对 msprof 任务表。模型 `perf1` 至 `perf6` 仅支持 `route`。
开发精度逐槽验证数量、None、设备、shape、dtype、有限性及无归一化时的 Q/K 别名。每个元素必须满足
`abs(actual-reference) <= atol + rtol*abs(reference)`，首次之后逐槽核对原始字节（包括正负零）。
任一错误即退出非零，JSON 分例记录首个超差位置、数量、最大绝差、复调差异轮次或异常。

| 输出 | atol | rtol |
| --- | ---: | ---: |
| O | 0.0005 | 0.02 |
| HT、h | 0.003 | 0.02 |
| A | 0.001 | 0.02 |
| 归一化后的 Q/K | 0.0005 | 0.01 |
| g_cumsum、beta_eff、rstd | 0.00002 | 0.00002 |
| A 对角、上三角和尾列，空序列 HT，未归一化的 Q/K | 0 | 0 |

## ATK 用例映射

按[公共说明](../README.md)准备 ATK、CANN、OPP 和 Python 包。以下按 ATK 26.9.8 说明，在仓库根执行：

```bash
GEN_CASES_DTYPE_NUMBERS=22 GEN_CASES_EXTRA_NUMBERS=0 GEN_CASES_SEED=20260813 \
    bash tests/atk/run_test_cpu.sh -op=flashgdn_fwd -scope=gen_cases
bash tests/atk/run_test_cpu.sh -op=flashgdn_fwd -scope=accuracy -npu_device_id=0
bash tests/atk/run_test_cpu.sh -op=flashgdn_fwd -scope=all -npu_device_id=0
```

`gen_cases` 调用 `atk case`，按[参数空间](flashgdn_fwd.yaml)中单个输入最多的 dtype 数（3）乘以 `-dt 22`，
生成 66 条精度候选，写入本目录下 `result/flashgdn_fwd/json/all_flashgdn_fwd.json`。
[生成器](gen_flashgdn_fwd.py)只修正跨参数约束，不按行号重放固定矩阵。候选需按下表筛选、补充和固定种子，
不可直接覆盖[精度集](atk_flashgdn_fwd.json)，也不生成性能集和 MSS 集。统计见[用例设计报告](test_case_design_report.md)。

精度集共 22 组，每组连续 3 行，`default_seed` 依次为 1462、1463、1464。**ATK 26.9.8 默认用行内 `id` 作采样种子**；
统一脚本沿用此行为。例如 `dense` 三行为 3、4、5。要按 `default_seed` 另跑一次精度，在本目录执行：

```bash
atk node --name npu_dut --backend npu --devices 0 --output_path ./atk_output/seed_accuracy \
    node --name cpu_golden --backend cpu --output_path ./atk_output/seed_accuracy \
    task -c ./atk_flashgdn_fwd.json -p ./executor_flashgdn_fwd.py \
    --task accuracy --bm_device cpu --disable_id_seed --gm_init_flag -to 14400
```

两种种子口径分开记录，`GEN_CASES_SEED` 只控制候选参数采样。ATK 原生 `mixed_tolerance_bm` 比较 NPU DUT 与独立 CPU 标杆。
`cu_seqlens`、`chunk_indices` 使用 ATK `attrs` 整数列表，缺省时省略；`scale` 和 `layout` 的 `default` 由 ATK 解为 `None`。
自定义[执行器](executor_flashgdn_fwd.py)逐次使用 ATK 提供的浮点输入，CPU 在 FP64 计算前恢复声明的输入 dtype，
两端均不重采样。执行器检查十槽返回掩码，再按槽序返回非空输出，因此 `outputs` 为 `null`。
`step2` 和 `g1_step2` 用 `api_type=executor_flashgdn_fwd_step2`：上板后将 Q/K/V 拷入尾维加倍的设备存储，
用 `[..., ::2]` 构造 view 并确认末轴步长为 2。CPU 侧保留同值连续输入。

精度用例均匀分布：Q/K 不开归一化时 ±0.15、
开启时 ±1，V ±0.5，g 原始增量 `[-0.1,-0.005]` 或 gate logits `[-2,1]`，beta 有效值 `[0.2,0.8]`
或 logits `[-1,1]`，非对称初态 ±0.125，a_log `[-3,-1]`，dt_bias ±0.5。

| 精度 ID | 开发用例名 | 分支 |
| --- | --- | --- |
| 0–14 | default、dense、heads、packed、packed_heads | 默认十元组、四种布局、头比 1/2、尾块、空序列、自定义 scale |
| 15–23 | initial、packed_bnsd、states | 仅初态、四维变长及显式块索引、独立 h 及 BF16 V-first |
| 24–29 | alias32、alias_dense | 无 norm 的 packed/dense 别名、混合 gate dtype |
| 30–35 | sigmoid、recompute | 单 token、负特征值、重算时保留 beta_eff |
| 36–44 | full32、full_ntd、full_tnd | 十槽全开，非对称 FP32/BF16 初态及无初态，跨块、空序列、GVA |
| 45–50 | norm、gate | 独立 L2、独立 gate，非默认输入布局 |
| 51–59 | g1、noht、vk_noht | 只传 a_log、仅关闭 HT、带偏置与非对称初态的 V-first 无 HT |
| 60–65 | step2、g1_step2 | 真实尾维步长 2，dense 与 packed 无偏置、无 HT、空序列、别名组合 |

### TilingKey 与内存检测

按 [host 选键](../../../fla/ops/ascendc/gdn/flashgdn_fwd/op_host/flash_gdn_fwd_tiling.cpp)和
[模板声明](../../../fla/ops/ascendc/gdn/flashgdn_fwd/op_kernel/flashgdn_fwd_tiling_key.h)中的 `KEEP_INTERMEDIATES`
分档。[MSS / 确定性集](atk_flashgdn_fwd_mss.json)按两档和状态、变长、非连续路径选取。下表将用例映射与独立采集的 A2 路由分列。后者以 22 个开发场景各 2 次预热和 10 次正式发射统计，不能当作每条 ATK 用例均已独立抓取 profiler。

| TilingKey | `disable_recompute` | 普通 / 边界精度 ID | MSS / 确定性 ID | SoC | 实际选择证据 |
| --- | --- | --- | --- | --- | --- |
| 0 | `False` | 3–5、15–17、21–23、33–35 / 6–14、30–32、54–56、60–62 | 1 heads、2 packed、5 initial、6 states、11 noht、13 step2 | A2/A3 | A2：10 个场景，120 次主核后缀 `_0`；A3 仅构建 |
| 1 | `True` | 0–2、36–38、45–50 / 18–20、24–29、39–44、51–53、57–59、63–65 | 0 default、3 alias32、4 alias_dense、7 full32、8 full_ntd、9 full_tnd、10 g1、12 vk_noht、14 g1_step2 | A2/A3 | A2：12 个场景，144 次主核后缀 `_1`；A3 仅构建 |

### 性能模型与目标

[性能集](atk_flashgdn_fwd_perf.json)只测 DUT，沿用六个模型规格。均显式指定 `disable_recompute=False, output_final_state=True`，预期 key 0，取 O/HT。使用 chunk32、无初态、FP32 g/beta、默认 scale；packed 长度为 `(769,1279)×8`。
Q/K/V 服从零均值正态分布，Q/K 标准差为 `128**-0.5`，V 为 1；g、beta 分别均匀分布于 `[-0.1,-0.01]`、`[0.1,0.9]`。
对照 H20 应选择 `bt=32, mode=L0B0G0` 的 `gpu` 列，按例排除 2 次预热，取 10 次调用内全部对应设备任务耗时之和的平均值。
计算倍数为 H20 `gpu` 除以 A2 910B3 同范围设备时间，逐例要求 ≥ 0.8。主核时间单列，不与墙钟或全设备任务时间混用。

| 性能 ID | 模型 | 布局 | B,T,Hk,Hv | H20 基线 μs | A2 上限 μs | A2 实测 μs | 倍数 | 结论 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 0 | perf1 | BSND | 1,8192,16,32 | 859.9 | 1074.875 | 569.106 | 1.511 | 达到 |
| 1 | perf2 | BSND | 2,16384,8,16 | 1678.0 | 2097.5 | 1086.574 | 1.544 | 达到 |
| 2 | perf3 | BSND | 4,32768,4,8 | 3377.8 | 4222.25 | 2142.995 | 1.576 | 达到 |
| 3 | perf4 | TND | 1,16384,16,32 | 1514.8 | 1893.5 | 1138.475 | 1.331 | 达到 |
| 4 | perf5 | TND | 1,16384,16,48 | 2259.8 | 2824.75 | 1679.014 | 1.346 | 达到 |
| 5 | perf6 | TND | 1,16384,16,128 | 5707.4 | 7134.25 | 4356.791 | 1.310 | 达到 |

表中为 `d323ef197` 的 910B3 独立 msprof 实测（2+10），每个模型每次只有一条算子设备任务。另一次 ATK `performance_device` 每组 20 条主核，工作簿均值依序为 564.873、1079.706、2135.477、1133.296、1663.774、4339.778 μs。两套样本未混合。

## 验证状态

CPU 单测覆盖手算递推、逆矩阵、初态转置、空序列、非法开关、返回槽、错误检测和三份 JSON 的签名、种子与分布。
配置迁移沿用 `5a363f075` 的独立 CPU 标杆及浮点输入。2026-12-31 对 `d323ef197` 在 A2 910B3、CANN 9.2.0-beta.2 和 ATK 26.9.8 下实测，A3 仅构建。**正式精度及内存检测未通过**。

- 候选生成 66 条，确定性 15/15 通过。普通精度全部 66 条均执行成功，按 `mixed_tolerance_bm` 只有 21 条通过。失败 ID 为 3–17、24–38、42–53、60–62，失败输出均为 FP32 HT；O 66/66、BF16 HT 6/6 及其余启用槽均通过。独立 CPU 开发容差较宽，不能替代该结果。
- MSS 工作簿 `statistic` 页逐行判定通过 13/15，失败 ID 13、14。内存检测器在 `ViewCopy` 和 `StridedSlice` 分别报告 516、248 条 ERROR，另有 40 条 `FlashGdnFwd` 状态写入 WARNING。不能仅依据主核没有 ERROR 判定整体通过。公共汇总脚本在缺失通过数且总体失败时会将通过数回填为 0，这里按实际逐例布尔列计数。
