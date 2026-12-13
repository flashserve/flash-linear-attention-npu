# KCP SHMEM 实卡检查

使用安装后的 FLA-NPU wheel 和匹配的 CANN、SHMEM 1.7.0 运行。启动前将 `SHMEM_ROOT/lib` 加入 `LD_LIBRARY_PATH`，并确认可用设备。下面的 0、1 代表本机两张空闲卡。

```bash
export FLA_NPU_KCP_SHMEM_ENGINE=mte
unset FLA_NPU_KCP_EXCHANGE_MODE
torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
  --heads 5 --gather-layout BSND --check-h0

FLA_NPU_KCP_EXCHANGE_MODE=ptp_scan_em \
  torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
    --heads 5 --gather-layout NTD

torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
  --heads 5 --gather-layout BSND --check-h0 --check-training-caches
```

默认 AllGather 仅向需要 E/M 的下游传载荷，保留全组 READY/FREE。
最后一条在 A5 上核对两个前向缓存档位。CPU 参考可以验证这些缓存
重建的状态和梯度。

### 与 FLA v0.6.0 对齐的默认输入

```python
# q/k 已按模型要求预处理，g 是逐 token 的对数衰减，beta 已生效。
fwd = flash_kda_cp(q, k, v, g, beta, cp_context=cp_context)

# 延续有界 raw gate 和核内 Q/K、beta 激活的旧调用。
fwd_raw = flash_kda_cp(
    q_raw, k_raw, v, g_raw, beta_raw, cp_context=cp_context, A_log=A_log,
    safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
    use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
)
```

默认输入和独立 `h` 的双卡检查使用如下命令。

```bash
torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
  --heads 3 --forward-mode precomputed --pre-normalized-qk --pre-activated-beta \
  --state-v-first --return-intermediate-states
```

状态布局、独立 `h` 和 gate 模式检查使用同一个 runner。
在 AllGather 和 PTP Scan 下分别复跑以下命令，按实际空闲卡替换 0、1。

```bash
for mode in bounded no-alpha softplus precomputed general-bounded; do
  torchrun --standalone --nproc-per-node=2 examples/cp/check_kcp_shmem_batches.py 0 1 \
    --heads 3 --gather-layout BSND --forward-mode "$mode" \
    --state-v-first --return-intermediate-states
done
```
