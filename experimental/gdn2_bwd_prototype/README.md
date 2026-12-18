# GDN2 backward on Ascend A3

The registered A3 and Ascend 950 operator, host tiler and shared Ascend C kernel live in
[fla/ops/ascendc/gdn2/chunk_gdn2_bwd](../../fla/ops/ascendc/gdn2/chunk_gdn2_bwd).
The [public API](../../fla/ops/ascendc/gdn2/chunk_gdn2_bwd/docs/api.md)
describes the training caches, gate modes and gradient outputs. The
[ATK project](../../tests/atk/chunk_gdn2_bwd/README.md) contains the CPU
reference, acceptance cases and forward-cache integration tests.

This directory retains the direct ACL executable, historical 128-channel
design and the offline pipeline viewer. The direct executable supports both
PHASE and SEQ scheduling and consumes the same kernel headers as the registered
operator. To build it on A3, pass the repository's CATLASS checkout to
`-DCATLASS_ROOT` when configuring `operators/chunk_gdn2_bwd/implementation`.

From this directory, run the CPU reference and viewer checks with

```sh
python operators/chunk_gdn2_bwd/scripts/verify_reference.py
node viewer/tests/model.test.cjs
```

`viewer/dist/pipeline-viewer.html` displays the logical S0–S22 schedule. The
A5 scene illustrates the design. Run `python viewer/generate_plan.py` and
`python viewer/build.py` to regenerate the viewer from its source.
