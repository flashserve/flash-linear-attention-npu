# ChunkKdaBwdFused ATK

该目录是 chunk32 fused backward V2 的独立测试套件，不修改原有 `chunk_kda_bwd` 测试。

## 精度测试

直接使用公共 ATK 入口：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
```

固定两个 saved-cache case：

- H4/T256，seed=2026102836；
- H4/T8192，seed=2026102837。

`executor_chunk_kda_bwd_fused.py` 调用公开 `fla_npu.ops.ascendc.chunk_kda_bwd`，`make_golden.py` 和 `kda_reference.py` 用独立 NumPy FP64 recurrence 生成缓存与七项反向 golden。

## 其它验证

```bash
python3 tests/atk/chunk_kda_bwd_fused/test_chunk32_fused.py --device 0
python3 tests/atk/chunk_kda_bwd_fused/benchmark_chunk32_fused.py --device 0
```

前者覆盖公开 V2 smoke、非法输入负例和 chunk64 回归，后者测量 H96/T8192 性能。目录不需要自定义 `nodes.yaml`、ATK wrapper 或额外报表脚本。
