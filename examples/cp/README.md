# KCP SHMEM 实卡检查

使用安装后的 FLA-NPU wheel 和匹配的 CANN、SHMEM 1.7.0 运行。启动前将 `SHMEM_ROOT/lib` 加入 `LD_LIBRARY_PATH`，并确认可用设备。下面的 0、1 代表本机两张空闲卡。

```bash
export FLA_NPU_KCP_SHMEM_ENGINE=mte
export FLA_NPU_KCP_EXCHANGE_MODE=all_gather_em
torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
  --heads 5 --gather-layout BSND --check-h0

FLA_NPU_KCP_EXCHANGE_MODE=ptp_scan_em \
  torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
    --heads 5 --gather-layout NTD

torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_reverse32_distributed.py \
  --devices 0 1 --heads 3 --tokens 65 --recompute
```

把最后一项切成 `--full-cache` 验证另一档缓存策略。反向用例需要安装支持 A5 配对反向的 wheel。
