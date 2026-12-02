# ChunkKdaBwdFused ATK：worktool 一致性与可信度报告

## 1. 当前实现与结论

当前 fused executor 已改为 **worktool A2 executor/generator 的派生版本**，不再维护独立的 `make_golden.py` 和 `kda_reference.py`。

基线来源：

```text
work_tool/FLA_ATK/chunk_kda_bwd/executor_chunk_kda_bwd_A2.py
work_tool/FLA_ATK/chunk_kda_bwd/gen_chunk_kda_bwd_A2.py
```

当前 executor 相对基线只有 **33 行新增、35 行删除**，变更集中在 chunk32 必需差异。代码已 vendored 到本目录，运行时不依赖 `/home/w00982176/work_tool` 的绝对路径。

这一结构比原先独立的 NumPy golden 更容易审计：数学公式、public cache 生成、FP64/FP32 角色、BF16 舍入和输出布局均沿用同一套 worktool 实现，只替换 fused route 必需部分。

**可信度边界：当前检查已经证明 reference 之间的一致性以及 DUT 输入契约正确，但新 executor 仍必须在包含本 PR fused route 的公开 OPP 包上重跑 ATK。旧自定义 executor 的 ATK 通过记录不能直接当作新 executor 的通过证据。**

## 2. 文件职责

| 文件 | 作用 | 是否可删除 |
|---|---|---|
| `executor_chunk_kda_bwd_fused.py` | worktool 派生的输入生成、DUT 调用、FP64 golden、FP32/BF16 benchmark | 公共 ATK 必需 |
| `gen_chunk_kda_bwd_fused.py` | 生成并校验两个 frozen case，复用 worktool `_profile` 和 `case_payload` | 用于保证 case 可重现 |
| `atk_chunk_kda_bwd_fused.json` | 由上述 generator 生成的两个 case | 公共 ATK 必需 |
| `test_chunk32_fused.py` | 独立公开 V2 smoke、非法输入负例和 chunk64 回归 | 可选，但有独立价值 |

原来的 `make_golden.py` 和 `kda_reference.py` 已删除，避免两套 golden 逐渐分叉。

## 3. 从 worktool 原样继承的内容

### 3.1 输入和 public cache

`build_inputs` 保持 worktool 行为：

- q/k/v、beta、raw_g 等按 profile 生成；
- 普通路径用 FP32 计算 forward cache，再将公开 saved caches 落成 BF16；
- `exact_caches=True` 的 self-test 路径才使用 FP64 cache；
- gk 使用 FP32，Aqk/Akk/w/qg/kg/v_new/h 使用 BF16；
- 不用 DUT 或其他 NPU 子算子生成 reference。

因此当前 golden 从 **public BF16 cache 契约** 出发，不再使用原先自定义实现中的“未量化 FP64 forward cache”。

### 3.2 FP64 数学 golden

`cpu_reference(..., high_precision=True)` 保留 worktool 的 FP64 解析反向：

- Prepare、Dhu 和逆 chunk state scan；
- WY 逆矩阵及 state 贡献；
- chunk 内 QK/KK 因果修正；
- gate suffix、SafeSigmoid、beta 和 layout 处理。

它没有被替换成 fused kernel 的 ReWY/W-free 实现。这样可以独立检查：

```text
旧 WY 数学公式 == fused ReWY/W-free 设备实现的预期数学结果
```

DUT 使用 W-free 并不要求 golden 也改成 W-free；二者应当在相同数学容差内一致。

### 3.3 FP32/BF16 benchmark

`cpu_benchmark` 保留 worktool 的低精度模型：

- FP32 算术；
- 明确的 BF16 stage handoff；
- BF16 dvScan、dh 和中间 state；
- `_finalize_reference` 的输出 dtype、layout 和舍入；
- `round_bfloat16` 处理 FP64→BF16 的直接舍入，避免不必要的 FP32 中间舍入。

仅将 Dhu 的 qg 部分改为 fused 必需的 qgScaled 语义，详见下一节。

### 3.4 输出布局与高低精度角色

ATK CPU 角色仍按 `is_benchmark_task` 选择：

- 高精度角色：FP64 数学 backward；
- 低精度角色：FP32/BF16 benchmark，再按公开 ABI dtype 输出。

dq/dk/dv 的 head-major 布局以及 db/dg 的 token-major→head-major 恢复方式沿用 worktool。比较时不能把所有输出都用同一种 transpose 处理，否则会产生虚假的 db/dg 偏差。

## 4. 仅为 fused route 做出的修改

| 修改点 | 具体内容 | 原因 |
|---|---|---|
| 算子和注册名 | `chunk_kda_bwd_A2` → `chunk_kda_bwd_fused` | 匹配独立 ATK 目录和 case `api_type` |
| chunk 长度 | 64 → 32，覆盖 sequences、build_inputs、recompute、cpu_reference、cpu_benchmark 和 chunk metadata | chunk32 fused route |
| Aqk/Akk 尾维 | 64 → 32 | chunk32 矩阵形状 |
| DUT 的 W | `result["w"] = None` | fused L0 不读取 W |
| DUT 的 qg | `BF16(FP32(BF16(qg)) × scale)` | 匹配 forward Prepare 的 qgScaled 契约 |
| benchmark 的 termQ | 先形成 BF16 qgScaled，再算 `qgScaled.T@dO`，不再额外乘 scale | 与 DUT 的 qgScaled 输入一致 |
| frozen profile | 仅 H4/T256 和 H4/T8192，dense BNSD saved-cache、plain beta、无 L2、lower_bound=-5 | 当前 PR 明确支持范围 |
| profile 校验 | 不再读取通用 `chunk_kda_bwd_10000.json`，只接受 generator 中的两个完整 spec | 防止误跑不支持场景 |

没有修改的部分包括：FP64 公式、旧 WY 反向、FP32 benchmark 框架、beta 模式实现、layout/输出处理以及 `round_bfloat16`。

## 5. 原自定义实现中已消除的差异

本报告审计时发现，原自定义 `make_golden.py + kda_reference.py` 与 worktool 存在以下实质差异：

1. 原高精度 golden 使用未量化 forward caches；worktool 从 BF16 public caches 开始。
2. 原高低精度 backward 都主要使用 FP64；worktool 的低精度角色还模拟 FP32/BF16 stage。
3. 原 golden 先写 FP32 文件再读取；worktool 还区分直接 BF16 输出舍入和 FP64 数学输出。
4. 原实现与 worktool 的 cache 生成精度、低精度路径和输出 dtype 并不等价。

因此，**原两套 ATK 的 Pass 不能仅因使用相同的 5/1.5/1.5 判据就视为完全同口径。**当前实现已用 worktool 派生路径消除这些差异，而不是只修改文档解释。

## 6. 已执行的验证

### 6.1 相同 chunk32 caches 下的数学对照

将原 NumPy reference 与当前 worktool 派生 executor 放在完全相同的两个 chunk32 caches 上，逐输出比较。结果：

| 输出 | 最大绝对误差 |
|---|---:|
| dq | 1.149e-17 |
| dk | 1.279e-17 |
| dv | 0 |
| db | 3.469e-18 |
| dg | 6.776e-19 |
| dA | 5.551e-17 |
| dbias | 9.270e-18 |

这证明两者的数学 backward 在该对照中一致，不是仅凭代码名称推断等价。

同时验证：

- FP32/BF16 `cpu_benchmark` 可执行，全部输出有限；
- `npu_inputs` 的 Aqk/Akk 尾维均为 32；
- DUT 输入 `w is None`；
- DUT 输入 qg 与 `BF16(FP32(BF16(qg))×scale)` 完全一致；
- golden 仍使用原始未缩放 qg 和 W 公式，未被 DUT 的 qgScaled/W-free 改写。

### 6.2 继承的 self-test

```text
PASS: analytic golden, beta modes, boundary and layout formatting
```

### 6.3 case 可重现性

以下命令通过，JSON 中两个 case 的 `api_type` 均为 `executor_chunk_kda_bwd_fused`：

```bash
python3 -I tests/atk/chunk_kda_bwd_fused/gen_chunk_kda_bwd_fused.py --check
```

### 6.4 尚未完成的设备验证

本机现有公开 wrapper 只接受 `C=64`，不包含本 PR 的 chunk32 fused route，因此没有把当前安装包上的失败写成数值失败，也没有把它写成通过。

**在合入前，必须使用包含本 PR `ChunkKdaBwdFused` 的新 OPP 包执行下一节命令，并检查实际 ATK xlsx。**

## 7. 公共 ATK 入口

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
```

固定 case：

- H4/T256，seed=2026102836；
- H4/T8192，seed=2026102837。

不需要自定义 `nodes.yaml`、ATK wrapper 或额外报表脚本。

独立 smoke 和负例：

```bash
python3 tests/atk/chunk_kda_bwd_fused/test_chunk32_fused.py --device 0
```

## 8. 可以得出的结论与不能得出的结论

### 可以

- 当前 golden 与 worktool 使用相同的数学和精度基线，且只在明确的 fused 点发生变化。
- qgScaled 和 W-free 的 DUT 输入转换没有污染独立 golden。
- 旧 WY reference 与 worktool 派生 reference 在相同 caches 下数值一致。
- 当前两个 case 可由 generator 完整重现，case_spec 不是缺字段的简化字典。

### 不可以

- 不能据此证明 recompute、varlen、L2、sigmoid/two-sigmoid、其它 lower_bound、其它 dtype 或其它 layout。
- 不能把旧 executor 或旧公开包的 ATK 结果当作当前 executor 的设备验收。
- 不能把 FP64 公式一致等同于 BF16 kernel 每个中间排布和同步都正确。
- 不能用两个 case 推断全部 chunk32 输入都正确，更不能推断 chunk64 的行为被完整回归。

最终可信度应以 **当前 worktool 派生 executor + 新 OPP 包上的实际 ATK 报表 + 独立 smoke/负例** 共同判定。
