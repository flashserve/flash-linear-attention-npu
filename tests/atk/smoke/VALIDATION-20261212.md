# 12 月 12 日增量冒烟与失败复现

本次在 12 月 9 日已接入的 GDN 前向 3 条和 KDA fused 200 条之外补测 129 条平台用例。每个平台按组、ID 和名称识别用例。表中仅含增量。

| 算子 | A2 通过 / 实跑 | A5 通过 / 实跑 | 检查内容 |
|---|---:|---:|---|
| `chunk_gated_delta_rule_fwd` | — | 27 / 33 | `chunk_size=32/64/128`、块边界、变长、初态及末态 |
| `chunk_kda_fwd_fused` | — | 12 / 12 | 四种布局、`T=31/32/33`、`H=2, HV=2/4`、定长 `B=2` |
| `chunk_kda_fwd_prepare` | 14 / 14 | 14 / 14 | `T=63/64/65/127/128/129`、分段和显式索引 |
| `chunk_kda_fwd` | 5 / 5 | 5 / 5 | `initial_state`、`output_final_state`、`return_intermediate_states` |
| `chunk_kda_fwd_finalize` | 8 / 8 | 8 / 8 | `cu_seqlens=[0,3,67,132]`、可选 `chunk_indices` |
| `causal_conv1d_bwd` | 10 / 15 | 10 / 15 | 五种布局，比较 `dx,dw,db,dh0` |
| 合计 | 37 / 42 | 76 / 87 | 113 条登记到默认冒烟，16 条保留在各算子的 `diagnostics-arch*.json` |

## 失败记录

- A5 GDN 前向的 63003、63004、63006、63010、63011、63013 仅 `final_state` 超差。同种子重放仍为 6/6 失败。CPU 低精度路径按 FP32 逐 token 递推，中间舍入与融合内核的差异还需定位。
- 卷积反向的 63502、63505、63508、63511、63514 在 A2、A5 均只在 `dh0` 失败。输入均为 `initial_state=None, dht!=None`。参考值为零，公开接口分配第四输出后该路径未写入。独立重放 A2 仍失败 2 条，A5 仍失败 1 条。返回约定有待确认，保留两个平台的全部 10 条记录。A2 早期参考把 `dht` 加到末尾 W 行，修正为 W−1 行后整组重跑，表中采用修正后的结果。
- 共检查 507 个输出，491 个通过。没有将单项超差直接归因于内核。旧卷积组保留原三输出检查。KDA 前向各平台另有 48 条展示字段修正，计算参数与种子不变，不计为本轮实跑。

## 测试基线

- 构建 wheel 使用合并预览 `efd88421e78d784f7a1edfbbbab40bd8effe5671`，父提交为 main `ff095ca681d7eefb8f3b892b216a78f4127e5f45` 和 #1579 `752454aafac89baeb24a6b9f262c7b43c0cb266a`。
- 在此基线上应用测试侧增量后实跑。提交 `f502181b989296c3e77e3e18564ac660bfc98102` 保存了这批测试代码与 129 条输入。已逐组核对实际送入 ATK 的 `pending.json`。后续提交将失败输入移出默认清单，未重新运行全量 NPU 冒烟。
- 两平台均使用 CANN 9.2.1、ATK 26.11.11、Python 3.12.16、PyTorch 2.12.0+cpu 和 torch_npu 2.12.0。A2 为 aarch64 / Ascend910B3，A5 为 x86_64 / Ascend950PR_957c。
- 每条检查 NPU、CPU 同精度和 CPU FP64 的执行事件、形状及各有效输出。新增组要求原始高精度结果为 FP64。比较器为 `cv_fused_double_benchmark`，GDN 和 KDA 增量显式设置最大相对误差比、平均相对误差比、均方根误差比上限为 5、1.5、1.5。卷积沿用 ATK 默认值，所有组保留 ATK 的其他判定项。

## 复测

在已安装对应平台 wheel 和 ATK 的容器内，从仓库根目录运行。以下三条诊断命令按平台分别执行，超差时进程返回非零。追加 `--validate-only` 可离线检查诊断输入。

```bash
source /usr/local/Ascend/cann/set_env.sh
source ci/installed_opp.sh
configure_installed_fla_npu_opp
unset CI_CPU_REFERENCE_DIR CI_CPU_REFERENCE_BASE CI_ATK_BASE_SHA
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ATEN_CPU_CAPABILITY=default
python3 tests/atk/smoke/run.py validate

# A2
python3 tests/atk/replay_smoke.py --op causal_conv1d_bwd --platform arch22
# A5
python3 tests/atk/replay_smoke.py --op causal_conv1d_bwd --platform arch35
python3 tests/atk/replay_smoke.py --op chunk_gated_delta_rule_fwd --platform arch35
```

若要还原整组执行顺序或按 ID 重放，在上述 `f502181b` 快照中使用原始入口。删除 `--case-id 63003` 即执行该组全部 33 条。其他组按表中算子名和架构替换。

```bash
python3 tests/atk/smoke/run.py run --op chunk_gated_delta_rule_fwd --platform arch35 \
    --group chunk_gated_delta_rule_fwd-arch35-gap63 --case-id 63003 --device 0 --output atk-results
```
