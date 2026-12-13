# KDA CP distributed validation

`reference.py` provides the independent FP64 CPU oracle for KDA
with gate activation, beta sigmoid and Q/K L2 normalization.
It also preserves autograd for the input and parameter gradients.

Run the CPU contract checks from the repository root.

```bash
python -m unittest discover -s tests -p test_kcp_contract.py -v
```

The [distributed SHMEM runners](../../../examples/cp/README.md) check
the wheel on real NPUs. They compare local output, optional final
state and saved forward caches to the CPU reference. CPU tests check gradients reconstructed from the caches. Include CP4 to exercise
ordered prefix composition across multiple sources.

[Interface](../../../fla/ops/ascendc/cp/flash_kda_cp_fwd/docs/api.md) ·
[Validation](../../../fla/ops/ascendc/cp/flash_kda_cp_fwd/docs/validation.md)
