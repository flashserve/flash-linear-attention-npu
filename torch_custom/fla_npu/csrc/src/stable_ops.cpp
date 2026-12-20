// Single translation unit for every Stable-ABI adapter.
//
// torch/csrc/stable/tensor_inl.h defines non-inline member functions (e.g.
// `Tensor::scalar_type()`), so including the stable headers from more than one
// TU fails at link time with "multiple definition of
// torch::stable::Tensor::scalar_type() const".  All adapters therefore live in
// one translation unit -- but each one keeps its own file, named after the
// operator it adapts (`stable_<op>.cpp`), so "which file does this operator
// live in" needs no rule.
//
// The helper files come first: they hold the private helpers a few operators
// share, and in a single translation unit a definition has to precede its use.
#include "stable_causal_conv1d_common.cpp"
#include "stable_fwd_h_common.cpp"
#include "stable_stream_probe.cpp"
#include "stable_kda_recoverssm_commit_compact_fused.cpp"

#include "stable_causal_conv1d.cpp"
#include "stable_causal_conv1d_bwd.cpp"
#include "stable_causal_conv1d_fn.cpp"
#include "stable_causal_conv1d_update.cpp"
#include "stable_chunk_bwd_dqkwg.cpp"
#include "stable_chunk_bwd_dv_local.cpp"
#include "stable_pre_process_bwd_kernel_merged.cpp"
#include "stable_chunk_fwd_h.cpp"
#include "stable_chunk_fwd_o.cpp"
#include "stable_chunk_gated_delta_rule_bwd.cpp"
#include "stable_chunk_gated_delta_rule_bwd_dhu.cpp"
#include "stable_chunk_gated_delta_rule_bwd_finalize.cpp"
#include "stable_chunk_gated_delta_rule_fwd.cpp"
#include "stable_chunk_gated_delta_rule_fwd_h.cpp"
#include "stable_chunk_gated_delta_rule_fwd_prepare.cpp"
#include "stable_chunk_gdn_bwd_intra.cpp"
#include "stable_chunk_kda_bwd.cpp"
#include "stable_chunk_kda_bwd_intra.cpp"
#include "stable_chunk_kda_bwd_prepare.cpp"
#include "stable_chunk_kda_bwd_finalize.cpp"
#include "stable_chunk_kda_bwd_recompute.cpp"
#include "stable_chunk_kda_fwd.cpp"
#include "stable_chunk_kda_fwd_finalize.cpp"
#include "stable_chunk_kda_fwd_prepare.cpp"
#include "stable_flash_kda_fwd.cpp"
#include "stable_chunk_local_cumsum.cpp"
#include "stable_chunk_scaled_dot_kkt.cpp"
#include "stable_fast_gelu_custom.cpp"
#include "stable_fast_gelu_custom_backward.cpp"
#include "stable_kda_gate_cumsum.cpp"
#include "stable_merge_fwd_bwd_kernel.cpp"
#include "stable_pre_process_fwd_kernel_merged.cpp"
#include "stable_prepare_wy_repr_bwd.cpp"
#include "stable_prepare_wy_repr_bwd_da.cpp"
#include "stable_prepare_wy_repr_bwd_full.cpp"
#include "stable_recompute_w_u_fwd.cpp"
#include "stable_recurrent_gated_delta_rule.cpp"
#include "stable_recurrent_kda.cpp"
#include "stable_solve_tri.cpp"

// Build stamp: the md5 of the adapter sources this library was compiled from,
// injected by csrc/build_stable.py.  fla_npu/ops/ascendc/_stable.py
// reads it (through ctypes, no torch needed) and refuses to run against a
// library built from different sources than the glue it was imported with, so
// a stale .so cannot silently drive kernels with old schemas or old stack
// indices.
#ifndef FLA_STABLE_SOURCE_HASH
#define FLA_STABLE_SOURCE_HASH "unknown"
#endif
// The library is built with -fvisibility=hidden, so the stamp has to ask for
// default visibility explicitly -- otherwise ctypes cannot find the symbol and
// the check would silently pass for every artifact.
extern "C" __attribute__((visibility("default")))
const char* fla_npu_stable_source_hash() {
  return FLA_STABLE_SOURCE_HASH;
}

// Whether this library hands its launches to torch_npu's task queue.  The
// Python glue asks this before it reads the stream: a queue-ordered launch may
// use torch_npu's non-flushing accessor, an inline launch may not, and asking
// the library instead of re-deriving the answer in Python is what keeps the two
// sides from disagreeing about it.
extern "C" __attribute__((visibility("default")))
int32_t fla_npu_stable_queue_enqueue_available() {
  return fla_npu_stable::Runtime::instance().enqueue_enabled() ? 1 : 0;
}

// The stream the most recent operator call on the calling thread launched on
// (see note_launch_stream).  The multi-stream regression reads it back after
// every call: it is the only way to see *which* stream a call used, and the
// value is per thread, which is exactly the property that has to hold when vLLM
// interleaves workers.
extern "C" __attribute__((visibility("default")))
int64_t fla_npu_stable_last_launch_stream() {
  return fla_npu_stable::stable::t_last_launch_stream;
}

// Exactly one library-definition block and one implementation block per
// namespace per TU: the macros expand to a fixed static-init symbol name, so a
// second block for the same namespace would be a redefinition.  Both lists are
// therefore kept here, and in the same order (tools/stable_coverage.py pairs
// them by position).
static void register_schemas(StableLibrary& m) {
  m.def(kSchema_kda_recoverssm_commit_compact_fused);
  m.def("_flash_kda_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
        "Tensor? initial_state, Tensor? a_log, Tensor? dt_bias, "
        "Tensor? cu_seqlens, Tensor? seqused, float scale, float epsilon, "
        "bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, "
        "bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, "
        "bool has_lower_bound, float lower_bound, bool state_v_first, int layout, "
        "Tensor(a!) attn, Tensor(b!)? final_state, Tensor(c!)? chunk_states, "
        "Tensor(d!)? aqk, Tensor(e!)? akk, Tensor(f!)? w, Tensor(g!)? u, "
        "Tensor(h!)? qg, Tensor(i!)? kg, Tensor(j!)? v_new, Tensor(k!)? g_cumsum, "
        "Tensor(l!)? q_norm, Tensor(m!)? q_rstd, Tensor(n!)? k_norm, "
        "Tensor(o!)? k_rstd, Tensor(p!)? beta_activated, int stream) -> ()");
  m.def("_kda_collect_layer(Tensor anchor, int call, Tensor? conv, Tensor? state, Tensor? correction, "
        "Tensor? key, Tensor? decay) -> ()");
  m.def("_kda_discard_layers(Tensor anchor, int call) -> ()");
  m.def("_kda_launch_layers(int call, Tensor state_indices, Tensor commit_lens, Tensor final_state_indices, "
        "Tensor? state_commit_lens, Tensor? boundary_commit_lens, Tensor? boundary_state_indices, "
        "Tensor? boundary_recovery_lens, bool align_mode, int null_block_id, int stream) -> ()");
  m.def(kSchemaRecurrentGdr);
  m.def(kSchemaRecurrentKda);
  m.def(kSchema_npu_fast_gelu_custom);
  m.def(kSchema_npu_fast_gelu_custom_backward);
  m.def(kSchema_kda_gate_cumsum);
  m.def(kSchema_chunk_kda_bwd_intra);
  m.def(kSchema_chunk_kda_bwd_prepare);
  m.def(kSchema_chunk_kda_bwd_finalize);
  m.def(kSchema_chunk_kda_bwd_recompute);
  m.def(kSchema_chunk_kda_fwd);
  m.def(kSchema_chunk_kda_fwd_finalize);
  m.def(kSchema_chunk_kda_fwd_prepare);
  m.def(kSchema_chunk_bwd_dv_local);
  m.def(kSchema_chunk_local_cumsum);
  m.def(kSchema_chunk_scaled_dot_kkt);
  m.def(kSchema_chunk_bwd_dqkwg);
  m.def(kSchema_prepare_wy_repr_bwd_da);
  m.def(kSchema_prepare_wy_repr_bwd_full);
  m.def(kSchema_prepare_wy_repr_bwd);
  m.def(kSchema_recompute_w_u_fwd);
  m.def(kSchema_causal_conv1d_bwd);
  m.def(kSchema_chunk_fwd_o);
  m.def(kSchema_chunk_gdn_bwd_intra);
  m.def(kSchema_causal_conv1d_fn);
  m.def(kSchema_causal_conv1d_update);
  m.def(kSchema_causal_conv1d);
  m.def(kSchema_chunk_fwd_h);
  m.def(kSchema_chunk_gated_delta_rule_fwd_h);
  m.def(kSchema_chunk_gated_delta_rule_bwd_dhu);
  m.def(kSchema_chunk_gated_delta_rule_fwd);
  m.def(kSchema_solve_tri);
  m.def(kSchema_chunk_gated_delta_rule_fwd_prepare);
  m.def(kSchema_chunk_gated_delta_rule_bwd_finalize);
  m.def(kSchema_chunk_kda_bwd);
  m.def(kSchema_chunk_gated_delta_rule_bwd);
  m.def(kSchema_merge_fwd_bwd_kernel);
  m.def(kSchema_pre_process_fwd_kernel_merged);
  m.def(kSchema_pre_process_bwd_kernel_merged);
#ifndef FLA_STABLE_NO_DEBUG_PROBE
  m.def("_stream_probe(int device_index) -> (int, int)");
#endif
}

static void register_implementations(StableLibrary& m) {
  m.impl("_flash_kda_fwd", &fla_npu_stable::stable::boxed_adapter<run_flash_kda_fwd>);
  m.impl("_kda_collect_layer", &fla_npu_stable::stable::boxed_adapter<kda_collect_layer>);
  m.impl("_kda_discard_layers", &fla_npu_stable::stable::boxed_adapter<kda_discard_layers>);
  m.impl("_kda_launch_layers", &fla_npu_stable::stable::boxed_adapter<kda_launch_layers>);
  m.impl("npu_recurrent_gated_delta_rule",
         &fla_npu_stable::stable::boxed_adapter<run_recurrent_gated_delta_rule>);
  m.impl("npu_recurrent_kda", &boxed_recurrent_kda);
  m.impl("npu_fast_gelu_custom",
         &fla_npu_stable::stable::boxed_adapter<run_npu_fast_gelu_custom>);
  m.impl("npu_fast_gelu_custom_backward",
         &fla_npu_stable::stable::boxed_adapter<
             run_npu_fast_gelu_custom_backward>);
  m.impl("npu_kda_gate_cumsum",
         &fla_npu_stable::stable::boxed_adapter<run_npu_kda_gate_cumsum>);
  m.impl("npu_chunk_kda_bwd_intra",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_kda_bwd_intra>);
  m.impl("npu_chunk_kda_bwd_prepare",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_kda_bwd_prepare>);
  m.impl("npu_chunk_kda_bwd_finalize",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_kda_bwd_finalize>);
  m.impl("npu_chunk_kda_bwd_recompute",
         &fla_npu_stable::stable::boxed_adapter<
             run_npu_chunk_kda_bwd_recompute>);
  m.impl("npu_chunk_kda_fwd",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_kda_fwd>);
  m.impl("npu_chunk_kda_fwd_finalize",
         &fla_npu_stable::stable::boxed_adapter<
             run_npu_chunk_kda_fwd_finalize>);
  m.impl("npu_chunk_kda_fwd_prepare",
         &fla_npu_stable::stable::boxed_adapter<
             run_npu_chunk_kda_fwd_prepare>);
  m.impl("npu_chunk_bwd_dv_local",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_bwd_dv_local>);
  m.impl("npu_chunk_local_cumsum",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_local_cumsum>);
  m.impl("npu_chunk_scaled_dot_kkt",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_scaled_dot_kkt>);
  m.impl("npu_chunk_bwd_dqkwg",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_bwd_dqkwg>);
  m.impl("npu_prepare_wy_repr_bwd_da",
         &fla_npu_stable::stable::boxed_adapter<run_npu_prepare_wy_repr_bwd_da>);
  m.impl(
      "npu_prepare_wy_repr_bwd_full",
      &fla_npu_stable::stable::boxed_adapter<run_npu_prepare_wy_repr_bwd_full>);
  m.impl("npu_prepare_wy_repr_bwd",
         &fla_npu_stable::stable::boxed_adapter<run_npu_prepare_wy_repr_bwd>);
  m.impl("npu_recompute_w_u_fwd",
         &fla_npu_stable::stable::boxed_adapter<run_npu_recompute_w_u_fwd>);
  m.impl("npu_causal_conv1d_bwd",
         &fla_npu_stable::stable::boxed_adapter<run_npu_causal_conv1d_bwd>);
  m.impl("npu_chunk_fwd_o",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_fwd_o>);
  m.impl("npu_chunk_gdn_bwd_intra",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_gdn_bwd_intra>);
  m.impl("npu_causal_conv1d_fn",
         &fla_npu_stable::stable::boxed_adapter<run_npu_causal_conv1d_fn>);
  m.impl("npu_causal_conv1d_update",
         &fla_npu_stable::stable::boxed_adapter<run_npu_causal_conv1d_update>);
  m.impl("npu_causal_conv1d",
         &fla_npu_stable::stable::boxed_adapter<run_npu_causal_conv1d>);
  m.impl("npu_chunk_fwd_h",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_fwd_h>);
  m.impl(
      "npu_chunk_gated_delta_rule_fwd_h",
      &fla_npu_stable::stable::boxed_adapter<
          run_npu_chunk_gated_delta_rule_fwd_h>);
  m.impl(
      "npu_chunk_gated_delta_rule_bwd_dhu",
      &fla_npu_stable::stable::boxed_adapter<
          run_npu_chunk_gated_delta_rule_bwd_dhu>);
  m.impl(
      "npu_chunk_gated_delta_rule_fwd",
      &fla_npu_stable::stable::boxed_adapter<
          run_npu_chunk_gated_delta_rule_fwd>);
  m.impl("npu_solve_tri",
         &fla_npu_stable::stable::boxed_adapter<run_npu_solve_tri>);
  m.impl(
      "npu_chunk_gated_delta_rule_fwd_prepare",
      &fla_npu_stable::stable::boxed_adapter<
          run_npu_chunk_gated_delta_rule_fwd_prepare>);
  m.impl(
      "npu_chunk_gated_delta_rule_bwd_finalize",
      &fla_npu_stable::stable::boxed_adapter<
          run_npu_chunk_gated_delta_rule_bwd_finalize>);
  m.impl("npu_chunk_kda_bwd",
         &fla_npu_stable::stable::boxed_adapter<run_npu_chunk_kda_bwd>);
  m.impl(
      "npu_chunk_gated_delta_rule_bwd",
      &fla_npu_stable::stable::boxed_adapter<
          run_npu_chunk_gated_delta_rule_bwd>);
  m.impl("npu_merge_fwd_bwd_kernel",
         &fla_npu_stable::stable::boxed_adapter<run_npu_merge_fwd_bwd_kernel>);
  m.impl("npu_pre_process_fwd_kernel_merged",
         &fla_npu_stable::stable::boxed_adapter<run_npu_pre_process_fwd_kernel_merged>);
  m.impl(
      "npu_pre_process_bwd_kernel_merged",
      &fla_npu_stable::stable::boxed_adapter<
          run_npu_pre_process_bwd_kernel_merged>);
#ifndef FLA_STABLE_NO_DEBUG_PROBE
  m.impl("_stream_probe", &boxed_stream_probe);
#endif
}

static void register_kda_tensor_list(KdaListRegistration& m) {
  m.impl("npu_kda_recoverssm_commit_compact_fused",
         &fla_npu_stable::stable::boxed_adapter<run_kda_recoverssm_commit_compact_fused>);
}

// Register only after Python selects an immutable layer/OPP binding. Two
// launchers may define different schemas for the same public Python name.
#include <memory>
#include <mutex>
#include <string>
extern "C" __attribute__((visibility("default")))
const char* fla_npu_stable_register(const char* ns, const char* paths) {
  static std::mutex mutex;
  static std::string registered_namespace, registered_paths;
  static std::unique_ptr<StableTorchLibraryInit> definitions, implementations;
  static thread_local std::string error;
  std::lock_guard<std::mutex> guard(mutex);
  try {
    if (!ns || !*ns || !paths || !*paths)
      throw std::runtime_error("registration requires a namespace and OPP paths");
    if (definitions) {
      if (registered_namespace != ns || registered_paths != paths)
        throw std::runtime_error("launcher already bound to another layer; restart the process");
      return nullptr;
    }
    fla_npu_stable::Runtime::instance().init(paths);
    auto defs = std::make_unique<StableTorchLibraryInit>(
        StableLibrary::Kind::DEF, &register_schemas, ns, nullptr, __FILE__, __LINE__);
    auto impls = std::make_unique<StableTorchLibraryInit>(
        StableLibrary::Kind::IMPL, &register_implementations, ns,
        "CompositeExplicitAutograd", __FILE__, __LINE__);
    const auto& listApi = fla_npu_stable::stable::KdaListShims::get();
    if (listApi.reg && listApi.size && listApi.item && listApi.destroy) {
      static std::unique_ptr<KdaListRegistration> listRegistration;
      auto owner = std::make_unique<KdaListRegistration>(ns);
      register_kda_tensor_list(*owner);
      listRegistration = std::move(owner);
    }
    registered_namespace = ns;
    registered_paths = paths;
    definitions = std::move(defs);
    implementations = std::move(impls);
    return nullptr;
  } catch (const std::exception& exc) {
    error = exc.what();
    return error.c_str();
  }
}
