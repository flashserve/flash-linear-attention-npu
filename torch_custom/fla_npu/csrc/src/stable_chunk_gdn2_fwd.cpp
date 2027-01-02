// Stable-ABI adapter for npu_chunk_gdn2_fwd.
// aclnn: aclnnChunkGdn2Fwd (A2/A3 fused and BF16 D128 three-stage paths)
//
// One operator per file: csrc/src/stable_ops.cpp #includes this file into
// the single translation unit and registers it there.  The per-operator
// contract (schema == run_ == FLA_STABLE_EXEC == aclnn order) is in
// docs/architecture/适配层接入指南.md.

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include "stable/layout_math.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::at_shim::kBFloat16;
using fla_npu_stable::stable::at_shim::kHalf;
using fla_npu_stable::stable::at_shim::kFloat;
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::allocate_sizes;
using fla_npu_stable::stable::cstr;
using fla_npu_stable::stable::int_array;
using fla_npu_stable::stable::int_values;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_optional_tensor;
using fla_npu_stable::stable::nd_out_tensor;
using fla_npu_stable::stable::nd_logical_out_tensor;
using fla_npu_stable::stable::nd_tensor;
using fla_npu_stable::stable::optional_tensor;
using fla_npu_stable::stable::out_tensor;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::size_of;
using fla_npu_stable::stable::tensor;

// ---------------------------------------------------------------------------
// npu_chunk_gdn2_fwd
// ---------------------------------------------------------------------------

constexpr const char* kChunkGdn2FwdLayoutNames[] = {"BSND", "BNSD", "TND",
                                                   "NTD"};

constexpr const char* kSchema_chunk_gdn2_fwd =
    "npu_chunk_gdn2_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor b_gate, Tensor w_gate, "
    "Tensor? A_log, Tensor? dt_bias, Tensor? initial_state, "
    "Tensor? cu_seqlens, Tensor? chunk_indices, int layout, float scale, "
    "int chunk_size, bool safe_gate, float lower_bound, "
    "bool use_gate_in_kernel, bool state_v_first, float epsilon, "
    "bool use_qk_l2norm_in_kernel, bool use_exp2, bool output_final_state, "
    "bool disable_recompute, bool return_intermediate_states, "
    "Tensor? q_hat_out, Tensor? k_hat_out, Tensor? q_rstd_out, "
    "Tensor? k_rstd_out, bool use_bounded_gate, int stream) "
    "-> (Tensor, Tensor?, Tensor?, Tensor, Tensor, Tensor?, Tensor?, Tensor?, "
    "Tensor?, Tensor?, Tensor?)";

std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>, Tensor, Tensor,
           std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>>
run_npu_chunk_gdn2_fwd(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor b_gate, Tensor w_gate,
    std::optional<Tensor> A_log, std::optional<Tensor> dt_bias,
    std::optional<Tensor> initial_state,
    std::optional<Tensor> cu_seqlens, std::optional<Tensor> chunk_indices,
    int64_t layout, double scale, int64_t chunk_size, bool safe_gate,
    double lower_bound, bool use_gate_in_kernel, bool state_v_first,
    double epsilon, bool use_qk_l2norm_in_kernel,
    bool use_exp2,
    bool output_final_state, bool disable_recompute,
    bool return_intermediate_states,
    std::optional<Tensor> q_hat_out, std::optional<Tensor> k_hat_out,
    std::optional<Tensor> q_rstd_out, std::optional<Tensor> k_rstd_out,
    bool use_bounded_gate, int64_t stream) {
  namespace layout_math = fla_npu_stable::stable::layout_math;
  const TensorMeta q_meta = meta_of(q);
  const TensorMeta v_meta = meta_of(v);
  const std::vector<int64_t> cu = int_values(cu_seqlens);
  const std::vector<int64_t> ci = int_values(chunk_indices);
  if (layout < 0 || layout > 3 || chunk_size != 64) {
    throw std::runtime_error("npu_chunk_gdn2_fwd: invalid layout or chunk_size");
  }
  const bool rank3 = layout_math::packed(layout);
  if (q_meta.ndim != (rank3 ? 3 : 4) || v_meta.ndim != q_meta.ndim) {
    throw std::runtime_error("npu_chunk_gdn2_fwd: qkv rank must match layout");
  }
  const int64_t tokens = SIZE_OF(q_meta, layout_math::token_axis(layout));
  const int64_t heads = SIZE_OF(v_meta, layout_math::head_axis(layout));
  const int64_t k_dim = SIZE_OF(q_meta, layout_math::dim_axis(layout));
  const int64_t v_dim = SIZE_OF(v_meta, layout_math::dim_axis(layout));
  // A packed spelling has no batch dimension; the shape math still wants one.
  const int64_t batch_size = rank3 ? 1 : SIZE_OF(q_meta, 0);

  const auto valid_width = [](int64_t width) {
    return width == 32 || width == 48 || width == 64 || width == 128 || width == 256;
  };
  if (tokens < 0 || (tokens == 0 && cu.empty()) || batch_size <= 0 ||
      heads <= 0 || heads > 128 || !valid_width(k_dim) || !valid_width(v_dim) ||
      (q_meta.scalar_type != kBFloat16 && q_meta.scalar_type != kHalf &&
       q_meta.scalar_type != kFloat)) {
    throw std::runtime_error("npu_chunk_gdn2_fwd: invalid K/V widths or qkv dtype");
  }
  if (!cu.empty()) {
    if (batch_size != 1 || cu.size() < 2 || cu.front() != 0 || cu.back() > tokens) {
      throw std::runtime_error("npu_chunk_gdn2_fwd: invalid cu_seqlens");
    }
    for (size_t i = 1; i < cu.size(); ++i) {
      if (cu[i] < cu[i-1]) throw std::runtime_error("npu_chunk_gdn2_fwd: cu_seqlens must be nondecreasing");
    }
  }
  if (!ci.empty()) {
    size_t index = 0;
    for (size_t i = 1; i < cu.size(); ++i) {
      for (int64_t c = 0; c < (cu[i]-cu[i-1]+63)/64; ++c) {
        if (index+1 >= ci.size() || ci[index] != static_cast<int64_t>(i-1) || ci[index+1] != c)
          throw std::runtime_error("npu_chunk_gdn2_fwd: chunk_indices must be canonical");
        index += 2;
      }
    }
    if (index != ci.size()) throw std::runtime_error("npu_chunk_gdn2_fwd: chunk_indices requires cu_seqlens");
  }

  // The head-major spellings put the batch dimension in front of the chunk
  // count; the packed ones do not have one.
  std::vector<int64_t> leading;
  if (!rank3) {
    leading.push_back(batch_size);
  }
  const int64_t q_dtype = q_meta.scalar_type;

  auto head_sizes = [&](int64_t channel_dim,
                        std::vector<int64_t> prefix) {
    prefix.insert(prefix.end(), {heads, tokens, channel_dim});
    return prefix;
  };

  Tensor out_attn = allocate_sizes(
      rank3 ? std::vector<int64_t>{tokens, heads, v_dim}
            : std::vector<int64_t>{batch_size, tokens, heads, v_dim},
      q_dtype, q_meta);
  std::optional<Tensor> out_final_state;
  if (output_final_state) {
    out_final_state = allocate_sizes(
        {layout_math::sequences(cu, batch_size), heads,
         state_v_first ? v_dim : k_dim, state_v_first ? k_dim : v_dim},
        kFloat, q_meta);
  }
  std::optional<Tensor> out_gk;
  if (!use_gate_in_kernel || disable_recompute) {
    out_gk = allocate_sizes(head_sizes(k_dim, leading), kFloat, q_meta);
  }
  Tensor out_aqk = allocate_sizes(head_sizes(chunk_size, leading), q_dtype,
                                  q_meta);
  Tensor out_akk = allocate_sizes(head_sizes(chunk_size, leading), q_dtype,
                                  q_meta);
  std::optional<Tensor> out_w;
  std::optional<Tensor> out_u;
  std::optional<Tensor> out_qg;
  std::optional<Tensor> out_kg;
  std::optional<Tensor> out_v_new;
  if (disable_recompute) {
    out_w = allocate_sizes(head_sizes(k_dim, leading), q_dtype, q_meta);
    out_u = allocate_sizes(head_sizes(v_dim, leading), q_dtype, q_meta);
    out_qg = allocate_sizes(head_sizes(k_dim, leading), q_dtype, q_meta);
    out_kg = allocate_sizes(head_sizes(k_dim, leading), q_dtype, q_meta);
    out_v_new = allocate_sizes(head_sizes(v_dim, leading), q_dtype, q_meta);
  }
  std::optional<Tensor> out_h;
  if (disable_recompute || return_intermediate_states) {
    std::vector<int64_t> h_sizes = leading;
    h_sizes.insert(h_sizes.end(),
                   {layout_math::chunks(cu, ci, chunk_size, tokens), heads,
                    state_v_first ? v_dim : k_dim,
                    state_v_first ? k_dim : v_dim});
    out_h = allocate_sizes(h_sizes, q_dtype, q_meta);
  }

    auto args = std::make_tuple(
        nd_tensor(q_meta),
        nd_tensor(meta_of(k)), nd_tensor(v_meta), nd_tensor(meta_of(g)),
        nd_tensor(meta_of(b_gate)), nd_tensor(meta_of(w_gate)), nd_optional_tensor(A_log), nd_optional_tensor(dt_bias),
        nd_optional_tensor(initial_state), int_array(cu), int_array(ci),
        cstr(kChunkGdn2FwdLayoutNames, layout), scalar(scale),
        scalar(chunk_size), scalar(safe_gate), scalar(lower_bound),
        scalar(use_gate_in_kernel), scalar(state_v_first), scalar(epsilon),
        scalar(use_qk_l2norm_in_kernel), scalar(use_exp2),
        nd_logical_out_tensor(meta_of(out_attn)),
        nd_logical_out_tensor(out_final_state.has_value() ? meta_of(*out_final_state)
                                               : TensorMeta()),
        nd_logical_out_tensor(out_gk.has_value() ? meta_of(*out_gk) : TensorMeta()),
        nd_logical_out_tensor(meta_of(out_aqk)), nd_logical_out_tensor(meta_of(out_akk)),
        nd_logical_out_tensor(out_w.has_value() ? meta_of(*out_w) : TensorMeta()),
        nd_logical_out_tensor(out_u.has_value() ? meta_of(*out_u) : TensorMeta()),
        nd_logical_out_tensor(out_qg.has_value() ? meta_of(*out_qg) : TensorMeta()),
        nd_logical_out_tensor(out_kg.has_value() ? meta_of(*out_kg) : TensorMeta()),
        nd_logical_out_tensor(out_v_new.has_value() ? meta_of(*out_v_new) : TensorMeta()),
        nd_logical_out_tensor(out_h.has_value() ? meta_of(*out_h) : TensorMeta()),
        nd_logical_out_tensor(q_hat_out.has_value() ? meta_of(*q_hat_out) : TensorMeta()),
        nd_logical_out_tensor(k_hat_out.has_value() ? meta_of(*k_hat_out) : TensorMeta()),
        nd_logical_out_tensor(q_rstd_out.has_value() ? meta_of(*q_rstd_out) : TensorMeta()),
        nd_logical_out_tensor(k_rstd_out.has_value() ? meta_of(*k_rstd_out) : TensorMeta()));
    if (use_bounded_gate) {
      ::fla_npu_stable::stable::exec("aclnnChunkGdn2FwdV2", q_meta, stream,
                                    std::tuple_cat(std::move(args), std::make_tuple(scalar(true))));
    } else {
      ::fla_npu_stable::stable::exec("aclnnChunkGdn2Fwd", q_meta, stream, args);
    }
    return std::make_tuple(out_attn, out_final_state, out_gk, out_aqk, out_akk,
                           out_w, out_u, out_qg, out_kg, out_v_new, out_h);
}

} // namespace
