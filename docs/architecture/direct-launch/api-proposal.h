#ifndef FLA_NPU_DIRECT_LAUNCH_API_V1_H_
#define FLA_NPU_DIRECT_LAUNCH_API_V1_H_

/* Interface proposal, not an implemented SDK. See 01-interface.md.
 * No dependency on ATen, torch_npu C++ ABI, or CPython.
 * Tensor storage and device buffers belong to the caller.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLA_DIRECT_ABI_VERSION 1u
#define FLA_DIRECT_MAX_RANK 5u

typedef enum FlaStatus {
    FLA_SUCCESS = 0,
    FLA_INVALID_ARGUMENT = 1,
    FLA_UNSUPPORTED = 2,
    FLA_BUFFER_TOO_SMALL = 3,
    FLA_ABI_MISMATCH = 4,
    FLA_RUNTIME_ERROR = 5
} FlaStatus;

typedef enum FlaDType { FLA_BF16 = 0, FLA_FP32 = 1 } FlaDType;
typedef enum FlaLayout {
    FLA_BNSD = 0, FLA_BSND = 1, FLA_NTD = 2, FLA_TND = 3
} FlaLayout;
typedef enum FlaOp {
    FLA_KDA_FWD = 0, FLA_KDA_BWD = 1, FLA_GDN_FWD = 2, FLA_GDN_BWD = 3
} FlaOp;

/* data points at the first logical element, with storage_offset absorbed.
 * Strides are in elements; storage_bytes is the accessible extent from data.
 * Tensor arguments in V1 must be contiguous in their declared physical layout.
 * A null pointer to FlaTensor denotes an absent optional tensor.
 */
typedef struct FlaTensor {
    uint32_t struct_size;
    uint32_t rank;
    FlaDType dtype;
    int32_t device;
    void* data;
    uint64_t storage_bytes;
    int64_t sizes[FLA_DIRECT_MAX_RANK];
    int64_t strides[FLA_DIRECT_MAX_RANK];
} FlaTensor;

/* Host arrays; copied into the plan by CreatePlan. Counts are elements.
 * Dense: both pointers null, both counts zero.
 * Varlen: cu_seqlens provided; canonical chunk_indices may be omitted.
 */
typedef struct FlaSequenceMetadata {
    uint32_t struct_size;
    uint32_t reserved;
    const int64_t* cu_seqlens;
    uint64_t cu_seqlens_count;
    const int64_t* chunk_indices;
    uint64_t chunk_indices_count;
} FlaSequenceMetadata;

/* Explicit options: the Python adapter resolves all defaults before CreatePlan.
 * Boolean fields are uint32_t restricted to 0 or 1.
 * Unsupported options are rejected, never ignored.
 */
typedef struct FlaOptions {
    uint32_t struct_size;
    uint32_t abi_version;
    FlaOp op;
    FlaLayout layout;
    int64_t chunk_size;
    double scale;
    double epsilon;
    double lower_bound;
    uint32_t safe_gate;
    uint32_t use_exp2;
    uint32_t use_gate_in_kernel;
    uint32_t use_qk_l2norm_in_kernel;
    uint32_t use_beta_sigmoid_in_kernel;
    uint32_t allow_neg_eigval;
    uint32_t state_v_first;
    uint32_t disable_recompute;
    uint32_t output_final_state;
    uint32_t return_intermediate_states;
    uint32_t reserved[6];
} FlaOptions;

/* Each non-null output is preallocated. No hidden Tensor outputs are created. */
typedef struct FlaKdaFwdTensors {
    uint32_t struct_size;
    uint32_t reserved;
    const FlaTensor *q, *k, *v, *g, *beta;
    const FlaTensor *a_log, *dt_bias, *initial_state;
    const FlaTensor *attn_out, *final_state, *gk, *aqk, *akk;
    const FlaTensor *w, *u, *qg, *kg, *v_new, *h;
    const FlaTensor *q_hat, *k_hat, *q_rstd, *k_rstd, *beta_eff;
} FlaKdaFwdTensors;

typedef struct FlaKdaBwdTensors {
    uint32_t struct_size;
    uint32_t reserved;
    const FlaTensor *q, *k, *v, *beta, *gk, *aqk, *akk;
    const FlaTensor *w, *qg, *kg, *v_new, *h, *d_o;
    const FlaTensor *raw_g, *a_log, *dt_bias, *initial_state, *dht;
    const FlaTensor *q_rstd, *k_rstd, *beta_eff;
    const FlaTensor *dq, *dk, *dv, *d_beta, *d_g, *dh0, *d_a_log, *d_dt_bias;
} FlaKdaBwdTensors;

typedef struct FlaGdnFwdTensors {
    uint32_t struct_size;
    uint32_t reserved;
    const FlaTensor *q, *k, *v, *g, *beta, *initial_state;
    const FlaTensor *attn_out, *final_state, *g_cumsum, *a, *beta_eff, *h;
    const FlaTensor *q_hat, *k_hat, *q_rstd, *k_rstd;
} FlaGdnFwdTensors;

typedef struct FlaGdnBwdTensors {
    uint32_t struct_size;
    uint32_t reserved;
    const FlaTensor *q, *k, *v, *g, *beta, *a, *d_o;
    const FlaTensor *initial_state, *dht, *q_rstd, *k_rstd, *beta_raw;
    const FlaTensor *dq, *dk, *dv, *d_beta, *d_g, *dh0;
} FlaGdnBwdTensors;

typedef struct FlaDirectPlan FlaDirectPlan;
typedef void* FlaStream; /* aclrtStream passed through without conversion. */

typedef struct FlaBuffer {
    void* data;
    uint64_t bytes;
} FlaBuffer;

typedef struct FlaPlanInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t constant_bytes;
    uint64_t workspace_bytes;
    uint64_t buffer_alignment;
    uint64_t temporary_peak_bytes;
    uint32_t kernel_launch_count;
    uint32_t reserved;
} FlaPlanInfo;

/* tensor_bundle type must match options->op. Host-only planning/validation.
 * The plan copies all descriptors/options/host arrays, never tensor payloads.
 * Bundle struct_size and reserved are validated before reading op-specific fields.
 * Current device must match all tensor descriptors; it is queried through CANN
 * for capability/tiling selection. The same device is required for Launch.
 */
FlaStatus FlaCreateDirectPlan(const FlaOptions* options,
                             const void* tensor_bundle,
                             const FlaSequenceMetadata* sequences,
                             FlaDirectPlan** plan);
FlaStatus FlaGetDirectPlanInfo(const FlaDirectPlan* plan, FlaPlanInfo* info);

/* Upload immutable metadata/tiling before capture. The caller retains the
 * constant buffer unchanged until all launches/captured graphs finish.
 * Prepare must not overwrite a buffer still used by another execution.
 */
FlaStatus FlaPrepareDirectPlan(const FlaDirectPlan* plan,
                              FlaBuffer constants, FlaStream stream);

/* Launches enqueue work asynchronously. All tensor metadata and optional
 * presence must match the plan; data addresses may vary between executions.
 * Each concurrent execution requires a distinct workspace buffer.
 */
FlaStatus FlaLaunchKdaFwd(const FlaDirectPlan* plan,
                        const FlaKdaFwdTensors* tensors,
                        FlaBuffer constants, FlaBuffer workspace, FlaStream stream);
FlaStatus FlaLaunchKdaBwd(const FlaDirectPlan* plan,
                        const FlaKdaBwdTensors* tensors,
                        FlaBuffer constants, FlaBuffer workspace, FlaStream stream);
FlaStatus FlaLaunchGdnFwd(const FlaDirectPlan* plan,
                        const FlaGdnFwdTensors* tensors,
                        FlaBuffer constants, FlaBuffer workspace, FlaStream stream);
FlaStatus FlaLaunchGdnBwd(const FlaDirectPlan* plan,
                        const FlaGdnBwdTensors* tensors,
                        FlaBuffer constants, FlaBuffer workspace, FlaStream stream);

/* Diagnostic text is thread-local; overwritten by the next call on that thread.
 * DestroyPlan requires no outstanding Prepare DMA or graph/execution references.
 */
const char* FlaGetDirectLastError(void);
void FlaDestroyDirectPlan(FlaDirectPlan* plan);

#ifdef __cplusplus
}
#endif
#endif
