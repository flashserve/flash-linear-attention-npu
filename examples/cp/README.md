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

FLA_NPU_KCP_EXCHANGE_MODE=all_gather_em \
  torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
    --heads 5 --gather-layout BSND --check-h0 --check-training-caches
```

最后一条在 A5 上核对两个前向缓存档位。CPU 参考可以验证这些缓存
重建的状态和梯度。

状态布局、独立 `h` 和 gate 模式检查使用同一个 runner。
在 AllGather 和 PTP Scan 下分别复跑以下命令，按实际空闲卡替换 0、1。

```bash
for mode in bounded no-alpha softplus precomputed general-bounded; do
  torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
    --heads 3 --gather-layout BSND --forward-mode "$mode" \
    --state-v-first --return-intermediate-states
done
```
