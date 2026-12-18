// Stable launcher for the packed, contiguous ChunkGdn2Bwd kernel ABI.
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

namespace {
using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::allocate_sizes;
using fla_npu_stable::stable::at_shim::kFloat;
using fla_npu_stable::stable::int_array;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_logical_out_tensor;
using fla_npu_stable::stable::nd_optional_tensor;
using fla_npu_stable::stable::nd_tensor;
using fla_npu_stable::stable::scalar;

constexpr const char* kSchema_chunk_gdn2_bwd =
    "npu_chunk_gdn2_bwd(Tensor q, Tensor k, Tensor v, Tensor b, Tensor wg, Tensor g, "
    "Tensor d_o, Tensor akk, Tensor aqk, Tensor? h0, Tensor? dht, Tensor? q_rstd, "
    "Tensor? k_rstd, Tensor? a_log, Tensor? dt_bias, Tensor? w_wy, Tensor? v_new, Tensor? h, "
    "Tensor lengths, float scale, int gate_mode, float lower_bound, int chunk_size, int stream) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor?)";

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
           std::optional<Tensor>, std::optional<Tensor>>
run_npu_chunk_gdn2_bwd(Tensor q, Tensor k, Tensor v, Tensor b, Tensor wg, Tensor g,
    Tensor d_o, Tensor akk, Tensor aqk, std::optional<Tensor> h0, std::optional<Tensor> dht,
    std::optional<Tensor> q_rstd, std::optional<Tensor> k_rstd, std::optional<Tensor> a_log,
    std::optional<Tensor> dt_bias, std::optional<Tensor> w_wy, std::optional<Tensor> v_new,
    std::optional<Tensor> h, Tensor lengths, double scale, int64_t gate_mode, double lower_bound,
    int64_t chunk_size, int64_t stream) {
  const TensorMeta q_meta = meta_of(q);
  Tensor dq = allocate_like(q_meta);
  Tensor dk = allocate_like(meta_of(k));
  Tensor dv = allocate_like(meta_of(v));
  Tensor db = allocate_like(meta_of(b));
  Tensor dw = allocate_like(meta_of(wg));
  Tensor dg = allocate_like(meta_of(g));
  Tensor dh0 = allocate_sizes({meta_of(lengths).sizes.at(0), q_meta.sizes.at(1),
      q_meta.sizes.at(2), meta_of(v).sizes.at(2)}, kFloat, q_meta);
  std::optional<Tensor> da, dbias;
  if (a_log) da = allocate_like(meta_of(*a_log));
  if (dt_bias) dbias = allocate_like(meta_of(*dt_bias));
  FLA_STABLE_EXEC("aclnnChunkGdn2Bwd", q_meta, stream,
      nd_tensor(q_meta), nd_tensor(meta_of(k)), nd_tensor(meta_of(v)), nd_tensor(meta_of(b)),
      nd_tensor(meta_of(wg)), nd_tensor(meta_of(g)), nd_tensor(meta_of(d_o)),
      nd_tensor(meta_of(akk)), nd_tensor(meta_of(aqk)), nd_optional_tensor(h0),
      nd_optional_tensor(dht), nd_optional_tensor(q_rstd), nd_optional_tensor(k_rstd),
      nd_optional_tensor(a_log), nd_optional_tensor(dt_bias), nd_optional_tensor(w_wy),
      nd_optional_tensor(v_new), nd_optional_tensor(h), int_array(lengths), scalar(scale),
      scalar(gate_mode), scalar(lower_bound), scalar(chunk_size),
      nd_logical_out_tensor(meta_of(dq)),
      nd_logical_out_tensor(meta_of(dk)), nd_logical_out_tensor(meta_of(dv)),
      nd_logical_out_tensor(meta_of(db)), nd_logical_out_tensor(meta_of(dw)),
      nd_logical_out_tensor(meta_of(dg)), nd_logical_out_tensor(meta_of(dh0)),
      nd_logical_out_tensor(da ? meta_of(*da) : TensorMeta()),
      nd_logical_out_tensor(dbias ? meta_of(*dbias) : TensorMeta()));
  return std::make_tuple(dq, dk, dv, db, dw, dg, dh0, da, dbias);
}
}  // namespace
