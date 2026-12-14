# Pipelined VDN forward for Ascend 910B

The public entry is `fla_npu.ops.vdn.vdn_forward`. A single mixed AIC/AIV launch runs feature preparation, FP32 Newton–Schulz, the bidirectional scan, bridge and readout. Each scan bank has one writer per head and direction. During a paired-convolution forward, the vector cores prepare the remaining Q frames and form the log prefix while the cube cores scan. The bridge produces panels of 20 frames for 7 heads or 44 frames for 14 heads so readout can consume the preceding panel. Each call owns its workspace.

A device with 20 AICs and 40 AIVs uses a 5 × 4 spatial split across frame groups and channel groups. The 24 AIC / 48 AIV configuration uses 6 × 4. Within each projection, AICs produce the second spatial panel while AIVs unpack and apply the temporal convolution to the first. K defers the last two frames of its first panel for the right halo. V processes an initial eighth of the frames while the remaining spatial results arrive. Once the FP32 keys are ready, Gram A overlaps the remaining V temporal work. Both passes retain the five BF16 taps in their original order. Each AIC owns six 128 × 128 FP32 Newton scratch matrices, and the scan uses the same FP32 summation groups on both configurations.

The original 405-token schedule retains priority for eligible 64–96-frame, 4–16-head inputs and the two 27 × 15 grid orientations. Its workspace and chip code are kept separate from the dynamic implementation. Both schedules require BF16 token-major Q/K/V, contiguous BF16 beta, CPU int64 bounds, FP32 Newton–Schulz, SiLU, Q/K L2 normalization and disabled matmul and convolution HF32. Both run with PyTorch deterministic algorithms enabled or disabled and support paired K/V convolution or no convolution.

The dynamic mixed kernel accepts 1–1024 frames, 1–64 local heads, 128 features per head, and positive spatial token counts on a dense rectangular grid. It consumes projected text lengths 0–65536 independently of the product of frame and token counts. The alpha intermediate width remains 128. Frame blocks bound the feature and matrix workspaces. Spatial convolution uses a fixed-size on-chip tile and includes up to two additional input frames on either side of a temporal block. The complete input, output, and per-frame scan banks must still fit in device memory, and feature processing uses signed 32-bit offsets within each block. There is no separate 2048-token limit. A custom frame tile limits the block size. Host metadata, such as CPU bounds, may need a host-to-device copy before the one compute launch.

Small final matrix batches can use an installed native Gram schedule to preserve its FP32 accumulation order. Its tiling table occupies 256 device bytes per cached entry on the tested toolkit. Deterministic execution on one device does not guarantee identical rounding between the tiled implementation and the dynamic kernel for every new shape or text input.

The fused path keeps frame-wise workspaces live across stages. On shapes newly admitted to this path, peak allocation can exceed the tiled fallback even with the injection buffer removed. For example, 96 frames and 16 heads with K/V convolution used about 2.49 GiB of incremental NPU allocation on 910B3, compared with about 0.56 GiB for the fallback.

The A2 wheel builds the device library with the active CANN SDK (minimum 8.5). The Stable ABI launcher submits it on the caller's stream. The build uses the repository CATLASS headers. The five vector entry points for activation, the temporal stencil and Newton initialization retain their device IR. The build links the installed A2 vector bitcode from Triton or the active CANN compiler. Set `TRITON_METAOP_LIBRARY` to provide an explicit matching module. The spatial convolution and both Gram kernels compile from source as part of the same device library.

Run `VDN_TEST_DEVICE=7 python -m unittest discover -s tests/atk/vdn_forward` against the built wheel to check dispatch, CPU reference agreement, and bitwise equivalence to the existing implementation.

## Device validation

On Ascend 910B2C (24 AIC / 48 AIV) with CANN 8.5.0, the comparison uses PR #1394 at `41c3b5be` with its fused path enabled on the same SDK. Both packages used BF16 features, FP32 matmul, deterministic mode and 405 tokens per frame. Each public call was validated against the full CPU reference. Two independent processes alternated on the same NPU after eight warmups per case and collected 64 synchronized wall-clock measurements each. Peak allocated memory is the incremental allocation during one forward, including its output.

| Frames | Local heads | Paired convolution | Text input | PR P50 / P90 (ms) | Current P50 / P90 (ms) | Peak on both (MiB) |
|---:|---:|:---:|:---|---:|---:|---:|
| 87 | 7 | yes | state | 3.982 / 4.148 | 3.941 / 4.112 | 1018.8 |
| 85 | 7 | yes | state | 3.894 / 4.026 | 3.867 / 4.009 | 993.7 |
| 87 | 14 | yes | state | 8.205 / 8.376 | 8.195 / 8.391 | 2026.8 |
| 87 | 7 | no | state | 2.898 / 2.995 | 2.857 / 2.982 | 837.4 |
| 85 | 7 | no | state | 2.819 / 2.907 | 2.787 / 2.882 | 816.5 |
| 87 | 14 | no | state | 5.793 / 5.932 | 5.769 / 5.923 | 1663.9 |
| 85 | 7 | yes | 3797 | 4.379 / 4.512 | 4.322 / 4.459 | 994.4 |
| 87 | 14 | yes | 257 | 8.570 / 8.744 | 8.516 / 8.687 | 2028.3 |

Both paths matched the CPU reference within relative L2 0.00043 and peak-normalized error 0.0052. The 40-group PR prefix and the 48-group device prefix can round differently on B2C. The launcher retains the workspace on the caller thread until the host queue has submitted the mixed kernel. The device executes asynchronously on the caller stream.

In deterministic mode the tiled bridge and the mixed kernel both group the FP32 prefix additions by the number of vector cores. In particular this preserves repeatability on 8.5 after an application changes the PyTorch deterministic setting. The tiled implementation reuses its private logarithm buffer to hold the group totals.

### Earlier whole-forward baseline

On a 910B3 with CANN 9.2.1, the standard wheel matched the previous PR head (`0c5d2cb8`) bit for bit on 19 accelerated and 27 fallback cases. Each accelerated case was repeated 50 times. Two threads on independent NPU streams also matched their respective references for 50 calls each. These tests used the PR's CPU golden with its existing tolerances.

With paired K/V short convolution, the following numbers cover the complete public call. Each P50 pools 216 synchronized measurements per path across three fresh processes, after warmup and with alternating execution order. Peak memory is the maximum increase in allocated device memory during a call, including its output.

| Frames / heads | Previous PR P50 (ms) | Pipeline P50 (ms) | Previous / pipeline peak (MiB) |
|---|---:|---:|---:|
| 85 / 7 | 9.846 | 5.990 | 383.9 / 1035.8 |
| 87 / 7 | 10.056 | 6.205 | 384.0 / 1054.5 |
| 87 / 14 | 18.854 | 11.871 | 488.5 / 2099.9 |

The full-frame workspace accounts for the higher peak. The largest measured increase over the previous PR path was 1611.4 MiB.

## Frame means and text inputs

The optional `vdn_forward_from_features` entry includes the OpenVDN frame-alpha projections and projected-text initial state in the same device launch as video readout. Both alpha projections, softplus, exponential, the text key Gram and the Newton solve run with FP32 math. The B Gram preserves its native BF16 result before conversion to FP32. Text uses its own length as the spectral bound. K/V may be token-strided views of a packed projection. Text beta is already sigmoid-activated.

The installed CANN host tiler selects the projection and Gram schedules. The build generates the device functions from the installed OPP with `opc`. Projection tables are generated by the matching installed toolkit and cached per shape. The wheel records the toolkit version for this interface. When native frontend tiling is unavailable for the requested shape, eligible inputs use the dynamic kernel. Unsupported layouts and precision modes use the eager frontend and the existing video dispatch. A wheel built without the frontend payload can still use the eager frontend. The device implementation reuses the video workspaces before video processing starts. The original schedule preserves its native rounding points. The dynamic schedule retains FP32 Newton computation, the BF16 value Gram, and the additional long-text correction. The same kernel accepts contiguous FP32 or BF16 alpha operands and promotes BF16 into existing video scratch before projection.
