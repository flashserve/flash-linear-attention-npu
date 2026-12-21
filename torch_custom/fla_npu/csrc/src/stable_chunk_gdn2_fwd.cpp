// Stable-ABI adapter for npu_chunk_gdn2_fwd.
// aclnn: aclnnChunkGdn2Fwd
//
// One operator per file: csrc/src/stable_ops.cpp #includes this file into
// the single translation unit and registers it there.  The per-operator
// contract (schema == run_ == FLA_STABLE_EXEC == aclnn order) is in
// docs/architecture/适配层接入指南.md.

#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include "stable/layout_math.h"

namespace {

using fla_npu_stable::stable::allocate_sizes;
using fla_npu_stable::stable::cstr;
using fla_npu_stable::stable::int_array;
using fla_npu_stable::stable::int_values;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::optional_tensor;
using fla_npu_stable::stable::out_tensor;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::size_of;
using fla_npu_stable::stable::tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::at_shim::kFloat;
using torch::stable::Tensor;

constexpr const char* kChunkGdn2Layouts[] = {"BSND"};
constexpr const char* kSchema_chunk_gdn2_fwd =
    "npu_chunk_gdn2_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor b_gate, "
    "Tensor w_gate, "
    "Tensor? metadata, Tensor? initial_state, Tensor? A_log, Tensor? dt_bias, "
    "Tensor? cu_seqlens, "
    "Tensor? cu_seqlens_cpu, Tensor? seqused, float scale, bool "
    "use_qk_l2norm_in_kernel, "
    "bool use_gate_in_kernel, bool use_bw_sigmoid_in_kernel, bool "
    "allow_neg_eigval, "
    "bool has_lower_bound, float lower_bound, int layout, int chunk_size, bool "
    "safe_gate, "
    "bool state_v_first, bool output_final_state, bool "
    "return_intermediate_states, bool training_cache, int stream) "
    "-> (Tensor, Tensor?, Tensor?)";

std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>>
run_npu_chunk_gdn2_fwd(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor b_gate, Tensor w_gate,
    std::optional<Tensor> metadata, std::optional<Tensor> initial_state,
    std::optional<Tensor> A_log, std::optional<Tensor> dt_bias,
    std::optional<Tensor> cu_seqlens, std::optional<Tensor> cu_seqlens_cpu,
    std::optional<Tensor> seqused, double scale, bool use_qk_l2norm_in_kernel,
    bool use_gate_in_kernel, bool use_bw_sigmoid_in_kernel,
    bool allow_neg_eigval, bool has_lower_bound, double lower_bound,
    int64_t layout, int64_t chunk_size, bool safe_gate, bool state_v_first,
    bool output_final_state, bool return_intermediate_states,
    bool training_cache, int64_t stream) {
  const TensorMeta q_meta = meta_of(q);
  const TensorMeta v_meta = meta_of(v);
  const int64_t batch = SIZE_OF(q_meta, 0);
  const int64_t tokens = SIZE_OF(q_meta, 1);
  const int64_t heads = SIZE_OF(q_meta, 2);
  const int64_t keys = SIZE_OF(q_meta, 3);
  const int64_t values = SIZE_OF(v_meta, 3);
  const int64_t rows = state_v_first ? values : keys;
  const int64_t cols = state_v_first ? keys : values;
  if (chunk_size != 32 && chunk_size != 64)
    throw std::invalid_argument("GDN2 chunk_size must be 32 or 64");
  if (cu_seqlens_cpu) {
    const auto host = meta_of(*cu_seqlens_cpu);
    if (host.device_type != 0 || host.scalar_type != 4 || !host.contiguous ||
        host.ndim != 1 || host.storage_numel != SIZE_OF(host, 0))
      throw std::invalid_argument(
          "expected a contiguous CPU int64 offset vector");
  }
  const auto cu = int_values(cu_seqlens_cpu);
  int64_t sequences = batch;
  int64_t chunks = (tokens + chunk_size - 1) / chunk_size;
  if (cu_seqlens) {
    sequences = SIZE_OF(meta_of(*cu_seqlens), 0) - 1;
    if (return_intermediate_states || training_cache) {
      if (sequences < 1 || int64_t(cu.size()) != sequences + 1 ||
          cu.front() != 0)
        throw std::invalid_argument(
            "GDN2 needs packed offsets to size chunk states");
      chunks = 0;
      for (int64_t i = 1; i <= sequences; ++i) {
        if (cu[i] < cu[i - 1] || cu[i] > tokens)
          throw std::invalid_argument("invalid GDN2 packed offset");
        chunks += (cu[i] - cu[i - 1] + chunk_size - 1) / chunk_size;
      }
    }
  }
  Tensor out = allocate_sizes({batch, tokens, heads, values},
                              q_meta.scalar_type, q_meta);
  std::optional<Tensor> final_state, history;
  if (output_final_state)
    final_state =
        allocate_sizes({sequences, heads, rows, cols}, kFloat, q_meta);
  if (return_intermediate_states)
    history = allocate_sizes({batch, chunks, heads, rows, cols},
                             q_meta.scalar_type, q_meta);

  if (training_cache) {
    Tensor cache =
        allocate_sizes({batch, chunks, heads, rows, cols}, kFloat, q_meta);
    FLA_STABLE_EXEC(
        "aclnnChunkGdn2FwdWithCache", q_meta, stream, tensor(q_meta),
        tensor(meta_of(k)), tensor(v_meta), tensor(meta_of(g)),
        tensor(meta_of(b_gate)), tensor(meta_of(w_gate)),
        optional_tensor(metadata), optional_tensor(initial_state),
        optional_tensor(A_log), optional_tensor(dt_bias),
        optional_tensor(cu_seqlens), int_array(cu), optional_tensor(seqused),
        scalar(scale), scalar(use_qk_l2norm_in_kernel),
        scalar(use_gate_in_kernel), scalar(use_bw_sigmoid_in_kernel),
        scalar(allow_neg_eigval), scalar(has_lower_bound), scalar(lower_bound),
        cstr(kChunkGdn2Layouts, layout), scalar(chunk_size), scalar(safe_gate),
        scalar(state_v_first), out_tensor(meta_of(out)),
        out_tensor(final_state ? meta_of(*final_state) : TensorMeta()),
        out_tensor(TensorMeta()), out_tensor(meta_of(cache)));
    return {out, final_state, cache};
  }
  FLA_STABLE_EXEC(
      "aclnnChunkGdn2Fwd", q_meta, stream, tensor(q_meta), tensor(meta_of(k)),
      tensor(v_meta), tensor(meta_of(g)), tensor(meta_of(b_gate)),
      tensor(meta_of(w_gate)), optional_tensor(metadata),
      optional_tensor(initial_state), optional_tensor(A_log),
      optional_tensor(dt_bias), optional_tensor(cu_seqlens), int_array(cu),
      optional_tensor(seqused), scalar(scale), scalar(use_qk_l2norm_in_kernel),
      scalar(use_gate_in_kernel), scalar(use_bw_sigmoid_in_kernel),
      scalar(allow_neg_eigval), scalar(has_lower_bound), scalar(lower_bound),
      cstr(kChunkGdn2Layouts, layout), scalar(chunk_size), scalar(safe_gate),
      scalar(state_v_first), out_tensor(meta_of(out)),
      out_tensor(final_state ? meta_of(*final_state) : TensorMeta()),
      out_tensor(history ? meta_of(*history) : TensorMeta()));
  return {out, final_state, history};
}
}  // namespace
