# chunk_gated_delta_rule_fwd ATK 验证

本目录验证公开接口 `fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd`。融合算子在 A2/A3
使用私有 `arch22` 实现，在 A5 使用私有 `arch35` 实现；A3 当前只具备注册和编译验收环境。

## 支持范围

- `q/k`：`[B,Hk,T,128]`，BF16/FP16。
- `v`：`[B,Hv,T,V]`，BF16/FP16，`V=128/256`，`Hv % Hk == 0`。
- `g/beta`：`[B,T,Hv]`；`g` 为 FP32，`beta` 与 q/k/v 同 dtype。
- `chunk_size`：64 或 128。
- 支持定长、变长、GVA、可选初始状态和可选最终状态。
- SoC：A2 (`ascend910b`)、A3 (`ascend910_93`)、A5 (`ascend950`)。

## 精度标杆

精度使用 ATK 原生 `cv_fused_double_benchmark`：

1. NPU DUT：`chunk_gated_delta_rule_fwd`；
2. NPU benchmark：公开算子链 `chunk_local_cumsum`、`chunk_scaled_dot_kkt`、`solve_tri`、
   `recompute_w_u_fwd`、`chunk_gated_delta_rule_fwd_h`、`chunk_fwd_o`；
3. CPU golden：相同冻结输入上的 FP64 recurrence。

公开 `solve_tri` 来自 main 已合入的 PR 398；融合 kernel 不引用该公开实现，只有双标杆链路调用它。
benchmark 使用公开 Python 接口的 `layout="bnsd"`。`bhtd` 是底层 ACLNN 的别名，
不能直接传给该 Python wrapper；二者均表示此处的 head-major 张量，修改调用拼写不改变数据布局。
比较阈值为最大相对误差比例 5、平均相对误差比例 1.5、均方根误差比例 1.5。

## 用例

- `atk_chunk_gated_delta_rule_fwd.json`：既有泛化 500 条冻结矩阵，五种场景各 100 条，
  覆盖 BF16/FP16、MHA/GVA、V128/V256、chunk 64/128、定长/变长及状态组合。
- `scripts/cases/legacy500_adapted.json`：既有 BF16/MHA 历史 500 条回归矩阵，不作为默认入口。
- `atk_chunk_gated_delta_rule_fwd_perf.json`：A5 两条模型 case：
  - 推理：`B=1,Hk=16,Hv=32,T=11274,K=V=128,chunk=64`，变长并输出最终状态；
  - 训练：`B=2,Hk=Hv=32,T=8192,K=V=128,chunk=64`，定长无状态输出。
- `atk_chunk_gated_delta_rule_fwd_mss.json`：从冻结矩阵抽取 6 条精简用例，覆盖 V128/V256、
  chunk 64/128、定长/变长、FP16/BF16 和状态输出。

A5 模型 shape 分别来源于 `推理model.csv` 和 `训练model.csv`，原文件 SHA256 为
`a8f21a5ddc23b824b2b5ccc625d33db95dd9441b33f2b0c0e3e313e72aeaa363` 与
`87e9bb1027c44eaf8cc2f5fc4d24256b22e0ff00c16162b5fb11aaaf24aca8ca`。

## TilingKey 覆盖

路由以 [arch22 host tiling](../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_host/op_tiling/arch22/chunk_gated_delta_rule_fwd_arch22_tiling.cpp)
和 [arch35 host tiling](../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_host/op_tiling/arch35/chunk_gated_delta_rule_fwd_arch35_tiling.cpp) 为准。
`BT` 表示 `chunk_size`；`raw_g_layout`、`o_layout`、`qkv_layout` 为内部 L0 属性。
在 DAV_2201 上，`raw_g_layout=1` 且 `o_layout=1` 时选择静态 key：
`100 + (V=256 ? 4 : 0) + (BT=128 ? 2 : 0) + qkv_layout`。
其中 native BSND/TND 的 `qkv_layout=1`，BNSD/NTD 为 0。下表条件均以通过 host 校验为前提。

| TilingKey | 选择条件 | SoC |
| --- | --- | --- |
| 1 | arch22：`raw_g_layout=0,V=128`；arch35：`V=128` 且未命中 301 | A2/A3/A5 |
| 2 | arch22：`raw_g_layout=0,V=256`；arch35：`V=256` | A2/A3/A5 |
| 3 | `raw_g_layout=1,o_layout=0,V=128` | A2/A3（DAV_2201） |
| 4 | `raw_g_layout=1,o_layout=0,V=256` | A2/A3（DAV_2201） |
| 100 | 静态条件，`V=128,BT=64,qkv_layout=0` | A2/A3（DAV_2201） |
| 101 | 静态条件，`V=128,BT=64,qkv_layout=1` | A2/A3（DAV_2201） |
| 102 | 静态条件，`V=128,BT=128,qkv_layout=0` | A2/A3（DAV_2201） |
| 103 | 静态条件，`V=128,BT=128,qkv_layout=1` | A2/A3（DAV_2201） |
| 104 | 静态条件，`V=256,BT=64,qkv_layout=0` | A2/A3（DAV_2201） |
| 105 | 静态条件，`V=256,BT=64,qkv_layout=1` | A2/A3（DAV_2201） |
| 106 | 静态条件，`V=256,BT=128,qkv_layout=0` | A2/A3（DAV_2201） |
| 107 | 静态条件，`V=256,BT=128,qkv_layout=1` | A2/A3（DAV_2201） |
| 301 | A5 性能 case 0 的 BF16 推理模型特化，初态为 BF16/FP32 | A5 |

当前 executor 未传 `layout`，使用公开 wrapper 默认的 BNSD。DAV_2201 默认入口使用
`raw_g_layout=1,o_layout=1,qkv_layout=0`，现有精度矩阵和 MSS 用例按参数推导如下。
case id 分别属于精度 JSON 和 `_mss.json`；精度栏只列整块、尾块或变长代表用例。

| TilingKey | 精度代表用例 | MSS 用例 | 实际选择证据 |
| --- | --- | --- | --- |
| 100 | 67（整块）、0（尾块）、1（变长） | 0、2、4 | 按参数推导 |
| 102 | 126（整块）、22（尾块）、2（变长） | 无 | 按参数推导 |
| 104 | 21（尾块）、43（变长） | 1 | 按参数推导 |
| 106 | 30（尾块）、50（变长） | 3、5 | 按参数推导 |
| 101、103、105、107 | 无 native QKV 布局定向用例 | 无 | 本表未关联 ATK 逐 case key 记录 |
| 1、2、3、4（arch22） | 无内部 L0 属性定向用例 | 无 | 本表未关联 ATK 逐 case key 记录 |

参数推导不等于 host tiling UT 或运行时 key 记录；实际执行范围和结果以对应原始报告为准。
现有六条 MSS 只对应 100/104/106，缺少 102、native QKV 静态实例和 arch22 兼容实例的定向用例；
已有精度结果不能替代 MSS 结果。A5 的 301 原模型 shape 已实测命中，当前 MSS 尚未覆盖；
A5 的独立 prepare 组合路径应与上述 DAV_2201 分派分别记录。

## 执行

公开 `aclnnChunkGatedDeltaRuleFwd` 保留完整扩展 ABI。当前 Phase6 默认路径使用
`layout=BNSD`、`useExp2=false`、`allowNegEigval=false`、`stateVFirst=false`，且
`aLog/dtBias` 与扩展中间输出为空；`finalStateOutOptional` 是否为空决定是否输出 final state。
尚未实现的扩展组合会显式返回参数错误，不会静默忽略。

正式 500 条双标杆精度使用可恢复分片入口；默认每 25 条启动一个 fresh ATK 进程，避免
六算子 benchmark 长进程状态累积：

```bash
bash tests/atk/chunk_gated_delta_rule_fwd/scripts/run_matrix.sh 0
```

冒烟或单分片可直接使用三节点入口（默认 `-mt 5`）：

```bash
bash tests/atk/chunk_gated_delta_rule_fwd/scripts/run_double_benchmark.sh 0
```

入口在 ATK 执行或三角色检查失败后仍尝试解析已生成的 XLSX，分别保存
`summary.json`、`runtime_role_contract.json` 和 `execution_status.json`。
最后一份记录 ATK、角色检查和报告检查各自的退出码；整体只有三项均为 0 才通过。
失败分片的正式逐 case 结果可用于定位，不能把分片完成或报告存在当作精度通过。
矩阵聚合同时核对每个 summary、对应 case ID 的角色检查及新增的执行状态；完整 ID 集合
仍有任一检查失败或缺角色证据时，矩阵不会判为通过。

复跑历史矩阵：

```bash
GDN_ATK_CASE_JSON="$PWD/tests/atk/chunk_gated_delta_rule_fwd/scripts/cases/legacy500_adapted.json" \
bash tests/atk/chunk_gated_delta_rule_fwd/scripts/run_matrix.sh 0
```

性能、确定性和内存检测仍使用仓内统一入口：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_gated_delta_rule_fwd -npu_device_id=0 -scope=performance
bash tests/atk/run_test_cpu.sh -op=chunk_gated_delta_rule_fwd -npu_device_id=0 -scope=determinism
bash tests/atk/run_test_cpu.sh -op=chunk_gated_delta_rule_fwd -npu_device_id=0 -scope=mssanitizer
```

正式结论必须记录代码 commit、ATK/CANN 版本、SoC、实际加载的 OPP、case JSON 哈希和原始报告。

## 2026-12-08 A5 原矩阵执行记录

CANN 9.2.1、PyTorch/torch_npu 2.12、ATK 26.11.11；使用正常 wheel 的公开
ACLNN 路径和六 ACLNN benchmark，未接入生产 direct 后端。
修复大融合内部 O 的因果 gate 指数后，四算子 wheel 构建、隔离安装成功，SHA-256 为
`0f04901c51e87bf84521f671516c787e727dd691eee5d3d59adb975ebf370b5a`。
原始 500 条 JSON、输入值域、CPU 标杆、比较区域和 5/1.5/1.5 阈值均未修改。

原分片入口的前 50 条通过，随后 case 64 因 DUT/benchmark 输出非有限值而终止。
该例是 FP16、B=1、HK=4、HV=16、T=129、C=128、zero initial/final state；
同一保存输入的 CPU golden 四项输出有限。逐阶段采数首先在 FP16 w 中出现非有限值，
之后传到 h/v_new/final_state/o；修复前 wheel 对同一输入也复现。
另有 case 160/176 的 CPU FP64 结果超出既定 FP16 输出可表示范围，转换后 golden
也非有限。完整覆盖与后续逐 case 结果见
[本次验证记录](../../../docs/architecture/direct-launch/validation.md)。

补充续跑已逐项核对 500/500 均有三角色尝试记录：正式 summary 通过 75 条、精度失败 0 条，
执行错误 134 条（均为 FP16），另 291 条所在错误分片未形成完整 summary，不计正式通过。
原矩阵脚本退出 1；覆盖采集脚本退出 0 只表示完成尝试，不表示精度通过。

**本轮原 500 条矩阵未通过**；没有过滤 FP16、收窄值域、允许非有限值或放宽阈值。
这些默认 ACLNN 路径结果也不能替代 `<<<>>>` 公开入口的精度、显存或性能验收。

## 2026-12-09 A2 原矩阵执行记录

Ascend910B3、CANN 9.2.1、PyTorch 2.7.1 / torch_npu 2.7.1.post5、ATK 26.11.11。
正常四算子 base wheel 与 benchmark 正常 overlay，原始 500 条全部执行并核对 XLSX：
365 条通过、1 条精度失败、134 条执行错误，整体 exit 1。134 条错误均为 FP16 NaN/Inf；
精度失败为 BF16 case 311（B3、HK1/HV16、T385、C128）。原 BF16/C64/V128 的 68 条全部通过。
复用已完成分片后续跑，无重复、遗漏或跳过；输入、标杆、5/1.5/1.5 阈值及比较区域未改。
失败分片的报告经原 XLSX 解析器读取，逐项核对覆盖 ID；完整矩阵仍未通过。
产物哈希、失败与开发直调诊断见[验证记录](../../../docs/architecture/direct-launch/validation.md)。

## 十项返回接口回归

历史测试文件名保留，当前内容验证 Stable 参数转发和实际输出契约；ACLNN 原型由共享 ABI 检查器验证。

前向十元组的后四项是 q_hat、k_hat、q_rstd、k_rstd。`disable_recompute=false` 时 g_cumsum、A、q_hat、k_hat 和两个 rstd 为 None。`true` 且核内做了 L2 时后四项是新张量，rstd 为 FP32 `[B,Hk,T]`；`chunkSize=64/128` 关闭核内 L2 时 q_hat、k_hat 是输入别名，rstd 为 None。本目录的 64/128 套只比较 o、final_state、g_cumsum 和 A，因此调用时保持 `disable_recompute=true`。chunkSize=32 的导出见 `chunk32/README.md`。

安装包含本次修改的完整 wheel 后运行：

```bash
python torch_custom/fla_npu/test/test_aclnn_ctypes_abi.py
python torch_custom/fla_npu/test/test_aclnn_ctypes_abi.py --npu
```

开发回归结果（基于 main `e22e0bf4` 的接口修改）：

- Ascend 950 完整 wheel 构建、安装通过。
- ctypes 单元测试 10 项通过；ACLNN ABI 参数数量与顺序检查通过。
- 16 组设备回归通过：BNSD/BSND/NTD/TND × L2Norm 开关 × 定长/变长，T=65、Hk=2、Hv=4，包含尾块及 GVA。
- 开启归一化时四项输出与独立 prepare 调用逐元素完全一致；关闭时验证 Python 对象别名。
- 原始输入加核内归一化与显式复用 hats 的前向 O/final_state 逐元素完全一致。
- 全部组合的反向均同步完成，输出与梯度有限值检查通过。

以上是接口回归，不是 ATK 全量精度、梯度精度、确定性、内存或性能验收。
本轮未执行这些正式验收项目，不能据此宣称完整 ATK 验收通过。
