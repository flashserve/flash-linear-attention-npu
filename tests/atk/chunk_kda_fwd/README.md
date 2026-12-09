# ChunkKdaFwd ATK 工程

本目录提供 `chunk_kda_fwd` 的 ATK 单算子工程。通用版本要求、case 范围、测试动作和
结果检查规则见 [`../README.md`](../README.md)。

## 输入限制

- `layout` 支持 `BSND/BNSD/TND/NTD`；`layout` 只描述输入，输出布局由接口固定约定。
- `BSND` 下 `q/k=[B,T,H_k,K]`，`v=[B,T,H_v,V]`，`g=[B,T,H_v,K]`，`beta=[B,T,H_v]`。
- `BNSD` 下 `q/k=[B,H_k,T,K]`，`v=[B,H_v,T,V]`，`g=[B,H_v,T,K]`，`beta=[B,H_v,T]`。
- `TND/NTD` 使用打包 token；`cu_seqlens` 从 `0` 开始、以总 token 数结束且单调不减。
- head 映射满足 `0 < H_k <= H_v <= 128` 且 `H_v % H_k == 0`。
- `q/k/v` 支持 `BFLOAT16/FLOAT16`；`g` 支持 `FLOAT/BFLOAT16`；`beta` 支持 `FLOAT/BFLOAT16`。
- `K/V` 只支持两档且必须同档：`K=V=64` 或 `K=V=128`；混合档（如 `K=64,V=128`）与其它
  取值（含 `V=256`）返回 `ACLNN_ERR_PARAM_INVALID`，负向用例覆盖同类拦截。
- `chunk_size` 支持 `32` 和 `64`；chunk32 仅用于 Ascend950 的 `ChunkKdaFwdFused` 融合路径，
  并要求 `K=V=128`、BF16 q/k/v、safe gate、核内 q/k L2 norm 和 beta sigmoid。其它取值
  （含 `128`）在参数校验阶段返回 `ACLNN_ERR_PARAM_INVALID`，负向用例覆盖该类拦截；
  rank-4 变长输入要求 `B=1`，逻辑序列数最多 `1024`；chunk32 的 varlen 支持
  `BSND/BNSD`（均 `B=1`）、`TND/NTD`。
- `use_gate_in_kernel=true` 时必须提供 `A_log`；`safe_gate=true` 时 `lower_bound` 取 `[-5,0)`。
- `initial_state` 如提供，末两维由 `state_v_first` 解释为 `[K,V]` 或 `[V,K]`。

## 精度拓扑

精度标准统一使用 `mixed_tolerance_bm`。显式 CPU 节点调用 executor 的 FP64 路径生成
唯一 golden，显式 NPU 节点只运行 DUT。CPU golden 输出转换为 FP32，NPU 输出保持算子
原始 dtype，由 ATK 按混合容差规则比较。

```text
ATK accuracy task
|-- CPU FP64 golden (output FP32)
`-- NPU DUT
```

## 运行

在仓库根目录准备好 ATK、CANN、OPP 和 Python 包环境后执行：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=accuracy
```

只验证前 5 个 case：

```bash
CASE_START=0 CASE_END=5 \
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=accuracy
```

性能用例包含同 shape 的 chunk64 ID 250 和 chunk32 ID 508。确定性回归会重复运行 MSS 用例并逐位比较全部可见输出。MSS 包含 chunk64 ID 250/298 及对应 chunk32 ID 508/509；其中 ID 298/509 覆盖 #440 的 63-token 单序列
尾块场景，通过 96 个 value heads 放大并行调度覆盖。chunk32 不导出 recompute 中间量，其余
shape、varlen、dtype 和 final state 配置与来源用例一致：

```bash
DC_LOOP_NUMS=100 \
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=determinism
```

chunk32 负向回归已合并到父目录的 `negative_chunk32_guards.py`，覆盖零 head、head/lowerBound
上限、七项 V2 守卫和 V1 对 chunk32 的拒绝：

```bash
python3 tests/atk/chunk_kda_fwd/negative_chunk32_guards.py
```

性能、确定性、mssanitizer 和用例生成均通过统一脚本的对应 `-scope` 执行。

## A5 公开入口基线复检（2026-12-08）

在 CANN 9.2.1、PyTorch 2.12.0+cpu / torch_npu 2.12.0、ATK 26.9.8 的隔离环境，
按上述 `-scope=accuracy` 入口运行原 92 条冻结用例：**total=92、executed=92、pass=92、fail=0**，
脚本 exit 0。使用正常四算子 wheel，SHA-256 为
`9d0e41e74c3c3e68299fe96d07a3b572b1e2fe89df02900ebaf8198029afb22a`。

运行中核对输出筛选、允许非有限值和 case 范围环境变量均未设置；JSON、值域、
CPU 标杆、原混合容差和全部可见输出比较保持原样。这是默认 ACLNN 路径的公开入口
基线，不是新增 direct stage 的正式验收，也未包含性能、确定性或 mssanitizer 结论。

## A2 公开入口回归（2026-12-09）

Ascend910B3、CANN 9.2.1、PyTorch 2.7.1 / torch_npu 2.7.1.post5、ATK 26.9.8。
正常四算子 wheel 隔离安装后，原 92 条全部尝试：48 条通过、44 条执行错误、0 条数值失败，
脚本 exit 1。44 条均为现有 A2 不支持的 chunk_size=32（ID 508…551），其余 48 条通过。
JSON、输入、CPU 标杆、原混合容差和比较区域未改。
运行产物哈希及完整边界见[验证记录](../../../docs/architecture/direct-launch/validation.md)；
此为默认 ACLNN 回归，不能写成 92/92 或公开 direct 验收通过。
