// Stable-ABI launch helper: the ABI-free counterpart of vLLM's EXEC_NPU_CMD.
//
// Every adapter is the same three steps -- build an acl descriptor per argument,
// ask the operator for its workspace size, launch it on the caller's stream --
// and only the argument list differs.  This header owns the mechanical part so
// an adapter stays ~3 lines plus its own shape logic.
//
// Two properties matter and are easy to lose:
//
//   * Descriptors must outlive the launch, not just the GetWorkspaceSize call.
//     The holders are therefore collected in a tuple that lives for the whole
//     helper, never as temporaries inside one expression.
//   * The GetWorkspaceSize pointer has an operator-specific signature, so it is
//     reinterpret_cast to the type derived from the tuple's holder types.  A
//     `const aclTensor*` parameter is spelled `aclTensor*` here; the pointer
//     representation is identical, which is what makes the cast safe.
//
// `FLA_STABLE_EXEC` must be called with arguments in exactly the order the
// aclnn entry point declares them; tools/op_abi_parity.py checks that order
// against both the schema and the ctypes reference.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "runtime.h"
#include "stable/acl_meta.h"

namespace fla_npu_stable {
namespace stable {

// --- argument holders -------------------------------------------------------

class TensorArg {
 public:
  // `format` defaults to the rank-inferred one; pass `kAclFormatNd` for the
  // call sites whose reference asks for ND explicitly (see nd_tensor below).
  explicit TensorArg(const TensorMeta& meta,
                     int32_t format = kAclFormatAuto,
                     bool logical_storage = false)
      : view_(meta, format, logical_storage) {}
  aclTensor* get() const { return view_.get(); }

 private:
  AclTensorView view_;
};

// Same storage as an input view: aclnn declares outputs `const aclTensor*` in
// most operators and the cast below does not care, but naming it keeps the
// adapter readable.
using OutTensorArg = TensorArg;

class IntArrayArg {
 public:
  explicit IntArrayArg(std::vector<int64_t> values) : view_(values) {}
  aclIntArray* get() const { return view_.get(); }

 private:
  AclIntArrayView view_;
};

class CStrArg {
 public:
  explicit CStrArg(std::string name) : name_(std::move(name)) {}
  const char* get() const { return name_.c_str(); }

 private:
  std::string name_;
};

template <class T>
class ScalarArg {
 public:
  explicit ScalarArg(T value) : value_(value) {}
  T get() const { return value_; }

 private:
  T value_;
};

// --- constructors used at the call site ------------------------------------

inline TensorArg tensor(const TensorMeta& meta) { return TensorArg(meta); }
inline TensorArg tensor(const torch::stable::Tensor& value) {
  return TensorArg(meta_of(value));
}

// The same holders again, with the descriptor forced to ND.  A handful of
// operators' references pass `acl_format_override=ACL_FORMAT_ND` (they say the
// tensors are row-major and the format tag should not be read from the tensor):
// `tools/op_abi_validate.py` cannot see this, so the list is kept explicit --
// chunk_fwd_h, chunk_gated_delta_rule_fwd_prepare, chunk_gdn_bwd_intra,
// chunk_kda_bwd, chunk_kda_bwd_intra and the two recurrent adapters.
inline TensorArg nd_tensor(const TensorMeta& meta) {
  return TensorArg(meta, kAclFormatNd, /*logical_storage=*/true);
}
inline TensorArg nd_tensor(const torch::stable::Tensor& value) {
  return TensorArg(meta_of(value), kAclFormatNd, /*logical_storage=*/true);
}
inline TensorArg nd_optional_tensor(const std::optional<TensorMeta>& meta) {
  return TensorArg(meta.value_or(TensorMeta()), kAclFormatNd,
                   /*logical_storage=*/true);
}
inline TensorArg nd_optional_tensor(std::nullopt_t) {
  return TensorArg(TensorMeta(), kAclFormatNd, /*logical_storage=*/true);
}
inline TensorArg nd_optional_tensor(
    const std::optional<torch::stable::Tensor>& value) {
  if (!value.has_value()) {
    return TensorArg(TensorMeta(), kAclFormatNd, /*logical_storage=*/true);
  }
  const TensorMeta meta = meta_of(*value);
  return TensorArg(meta.defined ? meta : TensorMeta(), kAclFormatNd,
                   /*logical_storage=*/true);
}

// The reference's third spelling: `storage_shape_override=_shape(tensor)` with
// the format left to the tensor.  Used by the operators that hand the tiling a
// logical storage shape without forcing ND: chunk_gated_delta_rule_bwd,
// chunk_gated_delta_rule_bwd_dhu and chunk_gated_delta_rule_bwd_finalize.
inline TensorArg logical_tensor(const TensorMeta& meta) {
  return TensorArg(meta, kAclFormatAuto, /*logical_storage=*/true);
}
inline TensorArg logical_tensor(const torch::stable::Tensor& value) {
  return TensorArg(meta_of(value), kAclFormatAuto, /*logical_storage=*/true);
}
inline TensorArg logical_optional_tensor(
    const std::optional<torch::stable::Tensor>& value) {
  if (!value.has_value()) {
    return TensorArg(TensorMeta(), kAclFormatAuto, /*logical_storage=*/true);
  }
  const TensorMeta meta = meta_of(*value);
  return TensorArg(meta.defined ? meta : TensorMeta(), kAclFormatAuto,
                   /*logical_storage=*/true);
}
inline TensorArg logical_optional_tensor(std::nullopt_t) {
  return TensorArg(TensorMeta(), kAclFormatAuto, /*logical_storage=*/true);
}
inline TensorArg logical_optional_tensor(
    const std::optional<TensorMeta>& meta) {
  return TensorArg(meta.value_or(TensorMeta()), kAclFormatAuto,
                   /*logical_storage=*/true);
}
inline OutTensorArg logical_out_tensor(const TensorMeta& meta) {
  return OutTensorArg(meta, kAclFormatAuto, /*logical_storage=*/true);
}

inline TensorArg optional_tensor(std::optional<TensorMeta> meta) {
  return TensorArg(meta.value_or(TensorMeta()));
}
// `std::nullopt` converts to both optional types, so the plain spelling is
// ambiguous; the adapters mean "no descriptor" when they pass it.
inline TensorArg optional_tensor(std::nullopt_t) {
  return TensorArg(TensorMeta());
}
inline TensorArg optional_tensor(
    const std::optional<torch::stable::Tensor>& value) {
  if (!value.has_value()) {
    return TensorArg(TensorMeta());
  }
  const TensorMeta meta = meta_of(*value);
  return TensorArg(meta.defined ? meta : TensorMeta());
}

inline OutTensorArg out_tensor(const TensorMeta& meta) {
  return OutTensorArg(meta);
}
inline OutTensorArg nd_out_tensor(const TensorMeta& meta) {
  return OutTensorArg(meta, kAclFormatNd);
}
// The same ND spelling with the reference's `storage_shape_override=` logical
// storage shape.  It is required whenever the operator itself reads an output
// back before the caller does, because a flat rank-1 storage shape changes what
// it sees: `aclnnChunkKdaFwdFinalize` fails its own tiling and reports
// ACLNN_ERR_INNER_NULLPTR (561103) instead of writing anything, and the KDA
// backward entry points hand the rank-1 storage to `KdaGateBwdPostVarlen`,
// which classifies the call as dense and rejects a packed one with 161002
// (ACLNN_ERR_PARAM_INVALID).
inline OutTensorArg nd_logical_out_tensor(const TensorMeta& meta) {
  return OutTensorArg(meta, kAclFormatNd, /*logical_storage=*/true);
}
inline OutTensorArg out_tensor(const torch::stable::Tensor& value) {
  return OutTensorArg(meta_of(value));
}

// `int_array` arguments cross the Python boundary as a host int64 tensor (the
// stable conversions have no int[]), so the adapter copies the values out of
// it.  An absent/empty value becomes a null aclIntArray, exactly like the
// ctypes path passing nullptr.
//
// Adapters that need the metadata *before* the call -- an output shape that
// counts segments, for instance -- take the values with `int_values` and hand
// the same vector to `int_array`, so the values are copied once.
inline std::vector<int64_t> int_values(
    const std::optional<torch::stable::Tensor>& value) {
  std::vector<int64_t> values;
  if (value.has_value()) {
    const TensorMeta meta = meta_of(*value);
    if (meta.defined) {
      const int64_t count = meta.storage_numel > 0 ? meta.storage_numel : 0;
      if (meta.scalar_type == 4) {  // kLong
        const auto* data = static_cast<const int64_t*>(meta.data);
        values.assign(data, data + count);
      } else if (meta.scalar_type == 3) {  // kInt
        const auto* data = static_cast<const int32_t*>(meta.data);
        values.reserve(static_cast<size_t>(count));
        for (int64_t index = 0; index < count; ++index) {
          values.push_back(static_cast<int64_t>(data[index]));
        }
      } else {
        throw std::runtime_error(
            "fla_npu(stable): int[] argument must be an int32/int64 "
            "tensor");
      }
    }
  }
  return values;
}

inline IntArrayArg int_array(const std::optional<torch::stable::Tensor>& value) {
  return IntArrayArg(int_values(value));
}
inline IntArrayArg int_array(std::vector<int64_t> values) {
  return IntArrayArg(std::move(values));
}

// Enum-coded `char*` argument: the name table is the single source of the legal
// values, so the same array feeds `cstr` and the coverage gate.
template <size_t N>
inline const char* enum_name(const char* const (&names)[N], int64_t code) {
  if (code >= 0 && static_cast<size_t>(code) < N) {
    return names[code];
  }
  throw std::runtime_error("fla_npu(stable): bad enum code " +
                           std::to_string(code));
}

template <size_t N>
inline CStrArg cstr(const char* const (&names)[N], int64_t code) {
  return CStrArg(enum_name(names, code));
}

template <class T>
inline ScalarArg<T> scalar(T value) {
  return ScalarArg<T>(value);
}

// --- the launch itself ------------------------------------------------------

namespace detail {

// The GetWorkspaceSize pointer type this argument list implies.  Elements may
// be references (the macro forwards a tuple of them), so every step strips the
// reference before asking a holder for its C value.
template <class Element>
using ArgCType = decltype(
    std::declval<const std::remove_reference_t<Element>&>().get());

template <class Tuple, size_t... I>
inline int call_get_workspace(void* address, Tuple& args,
                              std::index_sequence<I...>, uint64_t* workspace,
                              aclOpExecutor** executor) {
  using GetWorkspaceFn = int (*)(ArgCType<std::tuple_element_t<I, Tuple>>...,
                                 uint64_t*, aclOpExecutor**);
  auto fn = reinterpret_cast<GetWorkspaceFn>(address);
  return fn(std::get<I>(args).get()..., workspace, executor);
}

// A launch that runs on torch_npu's task queue returns to no caller, so its
// status cannot be thrown where the caller could catch it.  The code is left
// here instead and raised by the next operator call, on whichever thread makes
// it.  Errors that a caller can act on (a rejected shape, a bad dtype) come out
// of GetWorkspaceSize synchronously; this covers what is left.
inline std::mutex& async_failure_mutex() {
  static std::mutex mutex;
  return mutex;
}

inline std::string& async_failure_message() {
  static std::string message;
  return message;
}

inline void report_async_failure(const std::string& api, int code) {
  std::lock_guard<std::mutex> guard(async_failure_mutex());
  if (async_failure_message().empty()) {
    async_failure_message() =
        api + " failed asynchronously: " + std::to_string(code);
    const auto details = Runtime::instance().recent_error_message();
    if (!details.empty()) {
      async_failure_message() += ". Error message: " + details;
    }
  }
}

inline void check_async_failure() {
  std::string message;
  {
    std::lock_guard<std::mutex> guard(async_failure_mutex());
    if (async_failure_message().empty()) {
      return;
    }
    message.swap(async_failure_message());
  }
  throw std::runtime_error("fla_npu(stable): " + message);
}

// --- per-thread stream resource binding -------------------------------------
//
// A stream's Cube/Vector quota (torch_npu's stream limit, or a device limit) is
// only visible to a thread that has bound that stream's resources.  The ACLNN
// prepare call runs on the caller thread and the queued launch runs on
// torch_npu's consumer thread; neither necessarily inherits the binding the
// Python caller set.  This RAII scope binds the operator's own stream for the
// duration of one call and restores the previous thread state on exit.
//
// The size of the visible Cube/Vector budget does NOT identify a stream: an
// unbound thread already reports the device default (e.g. 24C/48V), so "the
// thread budget is at least the target stream's" proves nothing about which
// stream is bound.  The scope therefore always applies the target stream
// explicitly instead of borrowing whatever is currently visible.  An external
// binding the caller wants preserved must pass its stream as `preserved_parent`
// (see the constructor); if the caller only says it must be preserved without
// naming it, the scope refuses rather than silently clearing it.  Otherwise the
// class owns the thread binding (unified management).
//
// Nesting is tracked per thread so an inner scope never unbinds an outer one:
//   * first (outermost) scope on the thread: Use(stream), then Unuse(stream);
//   * nested scope on the same stream: no ACL calls, only depth bookkeeping;
//   * nested scope on a different stream: bind the inner stream, then re-bind
//     the outer stream on exit instead of clearing it.
// close()/the destructor clean up exactly once.  When the loaded CANN lacks the
// entry points the scope degrades to a no-op and says so once, so a caller is
// never told a quota was applied when it was not.
class StreamResourceScope {
 public:
  // Outcome of binding the stream for one call.
  //   kOk          - this scope applied the target stream binding; proceed.
  //   kUnavailable - this CANN has no resource entry points; the call proceeds
  //                  unquoted and the limitation is reported once (a no-op, not
  //                  a guarantee that soft partitioning took effect).
  //   kFailed      - a Use/Unuse/restore call failed; the caller must not launch.
  enum class Status { kOk, kUnavailable, kFailed };

  // Sentinel: the caller does not know the previous stream binding.
  static constexpr int64_t kNoPreservedParent = -1;

  // `preserved_parent` is the caller's known prior stream binding (>= 0).  When
  // given, close() restores that exact stream instead of returning the thread to
  // the CANN default.  `require_preserve` makes an unknown external binding a
  // hard error: the scope refuses to overwrite it when no parent stream is
  // supplied.  `require_quota` turns a missing CANN resource API into a hard
  // error instead of the compatibility no-op, for deployments that need an
  // actual quota guarantee.  The defaults are "unified management" plus the
  // compatibility no-op: this class owns the thread binding and Unuse()s back to
  // the CANN default on exit, and reports a missing API once.  (CANN's Unuse is
  // not a stack pop, and C/V budget values cannot identify a stream, so the
  // parent must be passed explicitly -- see the ownership note above.)
  explicit StreamResourceScope(int64_t stream,
                               int64_t preserved_parent = kNoPreservedParent,
                               bool require_preserve = false,
                               bool require_quota = false)
      : stream_(stream),
        preserved_parent_(preserved_parent),
        require_preserve_(require_preserve),
        require_quota_(require_quota) {
    if (preserved_parent_ < kNoPreservedParent) {
      status_ = Status::kFailed;
      fail_reason_ = "preserved parent must be a valid onnegative stream or"
                    "kNoPreservedParent";
      return;
    }
    Api& api = api_state();
    if (!api.available) {
      // A no-op must never be mistaken for "soft partitioning is in effect".
      // Strict callers fail here; others proceed unquoted with a one-time note.
      if (require_quota_) {
        status_ = Status::kFailed;
        fail_reason_ = "CANN stream resource entry points are unavailable and "
                       "a quota guarantee was required";
      } else {
        status_ = Status::kUnavailable;
        warn_unavailable_once();
      }
      return;
    }
    ThreadState& st = thread_state();
    prev_depth_ = st.depth;
    prev_stream_ = st.stream;
    // A previous close()/destructor that could not restore the thread leaves the
    // real binding unknown; refuse to build on top of it instead of guessing.
    if (st.polluted) {
      status_ = Status::kFailed;
      err_code_ = st.error_code != 0 ? st.error_code : -1;
      return;
    }
    if (st.depth > 0) {
      // Nesting managed by this class: the outer scope owns the binding.
      if (st.stream == stream) {
        ++st.depth;
        nested_ = true;
        status_ = Status::kOk;
        return;
      }
      const int ret = api.use(reinterpret_cast<void*>(stream));
      if (ret == 0) {
        ++st.depth;
        st.stream = stream;
        owned_ = true;
        rebound_ = true;
        status_ = Status::kOk;
      } else {
        status_ = Status::kFailed;
        err_code_ = ret;
      }
      return;
    }

    // Outermost scope: always apply the target stream.  The visible budget is
    // not evidence of a binding, so there is no "already covered" shortcut.
    // If the caller requires an external binding to survive and did not supply
    // the parent stream, refuse instead of silently clearing it on exit.
    if (require_preserve_ && preserved_parent_ == kNoPreservedParent) {
      status_ = Status::kFailed;
      fail_reason_ = "an external thread binding must be preserved but no "
                     "parent stream was provided";
      return;
    }
    const int ret = api.use(reinterpret_cast<void*>(stream));
    if (ret == 0) {
      st.depth = 1;
      st.stream = stream;
      owned_ = true;
      status_ = Status::kOk;
    } else {
      status_ = Status::kFailed;
      err_code_ = ret;
    }
  }

  StreamResourceScope(const StreamResourceScope&) = delete;
  StreamResourceScope& operator=(const StreamResourceScope&) = delete;

  ~StreamResourceScope() noexcept { (void)close(); }

  // Explicit close returns the real outcome so a normal path can react to a
  // failed restore instead of losing it in the destructor.  Idempotent: only
  // the first call touches CANN; later calls return the saved result.
  Status close() noexcept {
    if (closed_) {
      return close_result_;
    }
    closed_ = true;
    if (status_ != Status::kOk) {
      close_result_ = status_;
      return close_result_;
    }
    close_result_ = close_impl();
    if (close_result_ == Status::kFailed) {
      status_ = Status::kFailed;
    }
    return close_result_;
  }

  // True when the call may proceed: a binding was applied (or this CANN has no
  // resource entry points).  Once closed, the scope is no longer active.
  bool active() const {
    return !closed_ &&
           (status_ == Status::kOk || status_ == Status::kUnavailable);
  }

  Status status() const { return status_; }

  // Original CANN return code behind a kFailed status, or 0.
  int error_code() const { return err_code_; }

  std::string reason() const {
    switch (status_) {
      case Status::kOk:
        return "ok";
      case Status::kUnavailable:
        return "CANN stream resource entry points are unavailable";
      case Status::kFailed:
        if (fail_reason_ != nullptr) {
          return fail_reason_;
        }
        if (err_code_ != 0) {
          return std::string("stream resource binding failed (CANN ret ") +
                 std::to_string(err_code_) + ")";
        }
        return "stream resource binding failed";
    }
    return "unknown";
  }

 private:
  using UseFn = int (*)(void*);
  using UnuseFn = int (*)(void*);

  struct Api {
    UseFn use = nullptr;
    UnuseFn unuse = nullptr;
    bool available = false;
  };

  struct ThreadState {
    int depth = 0;
    int64_t stream = -1;
    bool polluted = false;
    int error_code = 0;
  };

  static Api& api_state() {
    static Api api = [] {
      Api result;
      auto& runtime = Runtime::instance();
      result.use = reinterpret_cast<UseFn>(
          runtime.acl_rt_symbol("aclrtUseStreamResInCurrentThread"));
      result.unuse = reinterpret_cast<UnuseFn>(
          runtime.acl_rt_symbol("aclrtUnuseStreamResInCurrentThread"));
      result.available = result.use != nullptr && result.unuse != nullptr;
      return result;
    }();
    return api;
  }

  static ThreadState& thread_state() {
    static thread_local ThreadState state;
    return state;
  }

  // A failed restore leaves the real binding unknown, so this thread is marked
  // polluted for the rest of its lifetime and every later scope refuses to
  // build on it.  This is intentionally terminal: a safe reset would have to
  // restore both the CANN resources and this class's thread-local depth/stream
  // while excluding active nesting, and there is no declared way to make the
  // thread serviceable again by resetting the CANN context alone.  Recovery is
  // the worker lifecycle's job (rebuild the execution thread or process), not a
  // silent in-place clear here.
  static void mark_polluted(int error_code) noexcept {
    ThreadState& st = thread_state();
    st.polluted = true;
    if (st.error_code == 0) {
      st.error_code = error_code;
    }
    static std::once_flag once;
    try {
      std::call_once(once, [] {
      std::fprintf(stderr,
                   "[fla_npu(stable)] stream resource restore failed; this "
                   "thread's resource binding is now unknown and further "
                   "launches on it are refused\n");
      });
    } catch(...) {
    std::fprintf(stderr,"[fla_npu(stable)] resource restore failed: %d\n",
                error_code);
    }
  }

  Status close_impl() noexcept {
    Api& api = api_state();
    if (!api.available) {
      return Status::kUnavailable;
    }
    ThreadState& st = thread_state();
    // An inner restore failure makes the whole thread binding uncertain.  An
    // outer close must not Unuse/rebind and fabricate a recovered parent state.
    if (st.polluted) {
      err_code_ = st.error_code != 0 ? st.error_code : -1;
      return Status::kFailed;
    }
    if (nested_) {
      st.depth = prev_depth_;
      return Status::kOk;
    }
    if (rebound_) {
      const int ret = api.use(reinterpret_cast<void*>(prev_stream_));
      if (ret == 0) {
        st.stream = prev_stream_;
        st.depth = prev_depth_;
        return Status::kOk;
      }
      // Keep the real state (still bound to the inner stream); do not pretend
      // the parent was restored.
      err_code_ = ret;
      mark_polluted(ret);
      return Status::kFailed;
    }
    if (owned_) {
      // Restore a caller-declared parent binding when we have one; otherwise
      // return the thread to the CANN default (unified management).
      if (preserved_parent_ >= 0) {
        const int ret = api.use(reinterpret_cast<void*>(preserved_parent_));
        if (ret == 0) {
          st.depth = 0;
          st.stream = -1;
          return Status::kOk;
        }
        err_code_ = ret;
        mark_polluted(ret);
        return Status::kFailed;
      }
      const int ret = api.unuse(reinterpret_cast<void*>(stream_));
      if (ret == 0) {
        st.depth = 0;
        st.stream = -1;
        return Status::kOk;
      }
      // Unuse failed: the binding is still present, so leave the bookkeeping in
      // place and flag the thread instead of clearing it to "unbound".
      err_code_ = ret;
      mark_polluted(ret);
      return Status::kFailed;
    }
    return Status::kOk;  // no-op
  }

  static void warn_unavailable_once() {
    static std::once_flag once;
    std::call_once(once, [] {
      std::fprintf(stderr,
                   "[fla_npu(stable)] aclrtUseStreamResInCurrentThread is "
                   "unavailable; CANN stream resource quotas are not applied "
                   "by this launcher\n");
    });
  }

  int64_t stream_;
  int64_t preserved_parent_;
  bool require_preserve_;
  bool require_quota_;
  int prev_depth_{0};
  int64_t prev_stream_{-1};
  bool owned_{false};
  bool rebound_{false};
  bool nested_{false};
  bool closed_{false};
  int err_code_{0};
  const char* fail_reason_{nullptr};
  Status status_{Status::kUnavailable};
  Status close_result_{Status::kOk};
};

// The argument tuple the macro builds is a tuple of references to holders, so
// it cannot be handed to the task queue as it stands: the queue runs the launch
// after the calling full-expression is gone.  These turn it into a tuple of
// values (the holders are movable) that the queue entry owns.
class PreparedExecutor {
  public:
    PreparedExecutor(): destroy_(destroy_api()) {
      if (destroy_ == nullptr) {
        throw std::runtime_error(
          "fla_npu(stable):aclDestroyAclOpExecutor is unavailable; "
          "cannot safely manage a prepared executor");
      }
    }
    PreparedExecutor(const PreparedExecutor&) = delete;
    PreparedExecutor& operator = (const PreparedExecutor&) = delete;
    ~PreparedExecutor() noexcept { cancel();}

    void adopt(aclOpExecutor* executor) noexcept { executor_ = executor; }
    aclOpExecutor* get() const noexcept { return executor_;}
    aclOpExecutor* release() noexcept {
      return std::exchange(executor_, nullptr);
    }
    void cancel() noexcept {
      aclOpExecutor* executor = release();
      if (executor == nullptr) {
        return;
      }
      const int32_t ret = destroy_(executor);
      if(ret != 0) {
        // Preserve the original exception ; never retry a pointer whose cleanup
        // outcome is unknown
        std::fprintf(stderr,
        "[fla_npu(stable)] prepared executor cleanup failed: %d\n", ret);
      }
    }

    private:
    using DestroyFn = int32_t (*)(aclOpExecutor*);
    static DestroyFn destroy_api() {
      static const auto destroy = reinterpret_cast<DestroyFn>(
        Runtime::instance().acl_rt_symbol("aclDestroyAclOpExecutor"));
        return destroy;
    }
    DestroyFn destroy_;
    aclOpExecutor* executor_ = nullptr;
};

template <class Tuple>
struct ValueTuple;

template <class... Elements>
struct ValueTuple<std::tuple<Elements...>> {
  using type = std::tuple<std::remove_reference_t<Elements>...>;
};

template <class Held, class Tuple, size_t... I>
inline Held hold_args(Tuple& args, std::index_sequence<I...>) {
  return Held(std::move(std::get<I>(args))...);
}

// What a queue entry owns while it waits its turn: the descriptors, which the
// launch reads when the consumer thread reaches it.
//
// The workspace is deliberately not owned here.  vLLM's EXEC_NPU_CMD allocates
// it as a local `at::Tensor` that dies on the calling thread as soon as the
// enqueue returns; keeping it in the entry instead moves that free onto the
// consumer thread, and on 910B that is what grew the caching allocator's
// reserved bytes by ~0.8 MiB per call (2000 decode-shaped recurrent calls:
// +1530 MiB, against 0 for the same calls submitted inline) until the service
// OOM'd.  Freeing on the calling thread costs no ordering: the launch joins the
// queue that every later operator on this stream also joins, so nothing can be
// submitted ahead of it.
template <class Held>
struct QueuedLaunch {
  explicit QueuedLaunch(aclOpExecutor* executor) : pending_executor(executor) {}
  ~QueuedLaunch()  noexcept {cancel_executor();}

  std::optional<Held> held;
  std::mutex mutex;
  bool callback_started = false;
  aclOpExecutor* pending_executor = nullptr;

  bool start_callback()  {
    std::lock_guard<std::mutex> lock(mutex);
    if (callback_started || !held.has_value()) {
      return false;
    }
    callback_started = true;
    return true;
  }

  bool restore_for_inline(Held& destination)  {
    std::lock_guard<std::mutex> lock(mutex);
    // The queued callback claims ownership by setting callback_started; if it has
    // already started, the descriptors must not be stolen back for an inline
    // launch.  Only an enqueue that never started may hand them back.
    if (callback_started || !held.has_value()) {
      return false;
    }
    destination = std::move(*held);
    held.reset();
    pending_executor = nullptr;
    return true;
  }

  void handoff_executor()  {
    std::lock_guard<std::mutex> lock(mutex);
    pending_executor = nullptr;
  }

  void cancel_executor() noexcept {
    aclOpExecutor* executor = nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex);
      executor = std::exchange(pending_executor, nullptr);
    }
    if (executor == nullptr) {
      return;
    }
    using DestroyExecutor = int32_t (*)(aclOpExecutor*);
    auto destroy = reinterpret_cast<DestroyExecutor>(
      Runtime::instance().acl_rt_symbol("aclDestroyAclOpExecutor"));
    if (destroy != nullptr) {
      const int32_t ret = destroy(executor);
      std::fprintf(stderr, "[fla_npu(stable)] cancel-before-launch: %d\n", ret);
    }else {
      std::fprintf(stderr, "[fla_npu(stable)] executor cleanup API unavailable\n");
    }
  }

  void release() {
    std::lock_guard<std::mutex> lock(mutex);
    held.reset();
  }
};



// Hand one launch to torch_npu's task queue, and say whether it went there.
//
// Both the macro and the two hand-written recurrent adapters submit through
// here, so "queued" means the same thing in every adapter: the entry owns the
// descriptors until the launch has been submitted, and the ordering the caller
// gave up by not taking the queue's barrier now comes from the queue itself.
//
// `held` is borrowed, not consumed: on a refusal it is handed back untouched,
// so the caller can still launch inline.  The workspace is not passed in at all
// -- it stays owned by the caller's frame (see QueuedLaunch).  That refusal is
// not hypothetical -- `enCurrentNPUStream` rejects an *external* stream
// ("External NPU stream is not supported by task queue enqueue") before it
// submits anything, and a launcher that dropped the descriptors there would
// turn "this stream is not queueable" into a dangling one.
//
// Returns false when the caller has to submit inline: this host has no queue
// entry point, or torch_npu refused the enqueue for this stream.  An inline
// submission needs a stream read that first drains the queue -- the
// barrier-taking accessor -- because it would otherwise overtake whatever the
// host enqueued before it.  The Python glue picks the non-flushing accessor
// exactly when this function reports that it did queue (see
// _stable._current_stream_ptr), so the two decisions cannot disagree.
template <class Held>
inline bool enqueue_launch(Runtime& runtime, const char* api, LaunchFn launch,
                           int64_t stream, void* workspace_ptr,
                           uint64_t workspace_size, PreparedExecutor& prepared,
                           Held& held) {
  if (!runtime.enqueue_enabled()) {
    return false;
  }
  aclOpExecutor* executor = prepared.get();
  auto state = std::make_shared<QueuedLaunch<std::remove_reference_t<Held>>>(nullptr);
  state->pending_executor = prepared.release();
  state->held.emplace(std::move(held));

  // `api` is a literal in every caller, so the pointer is enough to capture and
  // costs nothing per call.
  auto call = [state, launch, workspace_ptr, workspace_size, executor, api,
               stream]() -> int {
    if (!state->start_callback()) {
      return 0;
    }
    // The consumer thread does not inherit the caller's stream binding, so the
    // launch binds this stream's resources itself for the duration of the call.
    StreamResourceScope scope(stream);
    if (!scope.active()) {
      // A resource failure is not a queueable-retry condition: report it on the
      // async channel with the original CANN code and never submit unbound work.
      report_async_failure(api, scope.error_code() != 0 ? scope.error_code() : -1);
      {
        std::lock_guard<std::mutex> guard(async_failure_mutex());
        async_failure_message() += std::string(". Stream resource binding: ") +
                                  scope.reason();
      }
      state->cancel_executor();
      state->release();
      return -1;
    }
    state->handoff_executor();
    const int ret = launch(workspace_ptr, workspace_size, executor,
                           reinterpret_cast<void*>(stream));
    if (ret != 0) {
      report_async_failure(api, ret);
    }
    // Clean up explicitly so a failed restore is visible rather than lost in the
    // destructor.  The primary launch error (if any) keeps priority.
    const StreamResourceScope::Status close_status = scope.close();
    // The descriptors have done their job once the launch has been submitted.
    state->release();
    if (ret == 0 && close_status == StreamResourceScope::Status::kFailed) {
      report_async_failure(std::string(api) + " stream restore",
                           scope.error_code() != 0 ? scope.error_code() : -1);
    }
    return ret;
  };
  // The queue entry moves the callable out of `call`, so its state (and with it
  // every descriptor) lives exactly as long as the entry does.
  try {
    runtime.enqueue(api, call);
  } catch (const std::exception& error) {
    const bool stream_refused = std::string(error.what()).find("External NPU stream is not supported by task queue enqueue") != std::string::npos;
    if(!stream_refused || !state->restore_for_inline(held)) {
      check_async_failure();
      throw;
    }
    prepared.adopt(executor);
    return false;
  }
  check_async_failure();
  return true;
}

}  // namespace detail

// `FLA_NPU_STABLE_TRACE=1` prints one line per operator the first time each one
// runs: how much workspace its tiling asked for and which stream the glue read
// for it.  The environment is read once, so a traced build costs the same as an
// untraced one on the hot path.
inline bool trace_enabled() {
  static const bool enabled = std::getenv("FLA_NPU_STABLE_TRACE") != nullptr;
  return enabled;
}

inline void trace_once(const char* api, uint64_t workspace_size,
                       int64_t stream) {
  static std::mutex mutex;
  static std::set<std::string> seen;
  std::lock_guard<std::mutex> guard(mutex);
  if (!seen.insert(api).second) {
    return;
  }
  std::fprintf(stderr,
               "[fla_npu(stable)] %s workspace=%llu bytes stream=%#llx\n", api,
               static_cast<unsigned long long>(workspace_size),
               static_cast<unsigned long long>(stream));
}

// `Tuple` is whatever the macro's std::forward_as_tuple produced; the holders
// inside it live until the end of the calling full-expression, which is what
// keeps every descriptor alive across both aclnn calls.
//
// `stream` is read by the Python glue on every call -- never cached, because a
// cached stream pointer is what sent kernels to another thread's stream in the
// vLLM run.  Which accessor it may use depends on how the launch is submitted:
// see enqueue_launch below, and _stable._current_stream_ptr on the other side
// of the boundary.
//
// The value is kept per thread (see fla_npu_stable_last_launch_stream) so a test
// can read back *which* stream a call ran on, from the thread that made it.
inline thread_local int64_t t_last_launch_stream = -1;

// Remember which stream this call is about to launch on.
inline void note_launch_stream(int64_t stream) {
  t_last_launch_stream = stream;
}

template <class Tuple>
inline void exec(const char* api, const TensorMeta& workspace_meta,
                 int64_t stream, Tuple&& args) {
  using Elements = std::remove_reference_t<Tuple>;
  const std::string base(api);
  auto& runtime = Runtime::instance();
  void* get_workspace = runtime.symbol(base + "GetWorkspaceSize");
  auto launch = reinterpret_cast<LaunchFn>(runtime.symbol(base));

  note_launch_stream(stream);
  detail::check_async_failure();

  uint64_t workspace_size = 0;
  aclOpExecutor* executor = nullptr;
  detail::PreparedExecutor prepared;
  // Bind this stream's Cube/Vector quota for the prepare call only.  The launch
  // is wrapped independently below: with TASK_QUEUE_ENABLE=0 the enqueue is
  // synchronous, so a single outer scope would bind twice.
  int get_ret = 0;
  std::string get_details;
  std::string get_cleanup_error;
  {
    detail::StreamResourceScope scope(stream);
    if (!scope.active()) {
      throw std::runtime_error("fla_npu(stable): " + base +
                               " could not bind stream resources: " +
                               scope.reason());
    }
    get_ret = detail::call_get_workspace(
        get_workspace, args,
        std::make_index_sequence<std::tuple_size<Elements>::value>{},
        &workspace_size, &executor);
    if (get_ret == 0) {
      prepared.adopt(executor);
    }
    if (get_ret != 0) {
      // Capture the primary error before the scope restores the thread, so a
      // cleanup message cannot replace it.
      get_details = runtime.recent_error_message();
    }
    if (scope.close() == detail::StreamResourceScope::Status::kFailed) {
      get_cleanup_error = scope.reason();
    }
  }
  if (get_ret != 0) {
    throw std::runtime_error("fla_npu(stable): " + base +
                             "GetWorkspaceSize failed: " +
                             std::to_string(get_ret) +
                             (get_details.empty() ? "" : ". Error message: " + get_details));
  }
  if (!get_cleanup_error.empty()) {
    // A failed restore leaves the thread's resource binding unknown, so do not
    // submit the kernel on this state.
    throw std::runtime_error("fla_npu(stable): " + base +
                             " stream resource restore failed: " +
                             get_cleanup_error);
  }
  if (trace_enabled()) {
    trace_once(api, workspace_size, stream);
  }

  torch::stable::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_size != 0) {
    // The workspace must be allocated on the operator's device, which is why
    // the caller passes a meta rather than letting this guess.
    // It is also this frame's, i.e. the calling thread's, exactly like the
    // local `at::Tensor` in vLLM's EXEC_NPU_CMD: see QueuedLaunch for why it
    // must not outlive the enqueue.
    workspace = allocate_bytes(static_cast<int64_t>(workspace_size),
                               workspace_meta);
    TORCH_ERROR_CODE_CHECK(
        aoti_torch_get_data_ptr(workspace.get(), &workspace_ptr));
  }

  // Two ways to submit, picked by what the host's torch_npu offers.
  //
  // Enqueue: hand the launch to torch_npu's task queue, where it runs on the
  // consumer thread in queue order -- the same path vLLM's EXEC_NPU_CMD takes.
  // Ordering then comes from the queue, so the stream does not have to be read
  // through the barrier-taking accessor, and on a busy worker that barrier is
  // the difference between ~0.25 ms and ~1.2 ms per call.
  //
  // Inline: submit directly on the host thread.  Correct only together with a
  // stream read that first drains the queue -- the accessor the glue picks when
  // the launcher reports no queue entry point -- because a direct submission
  // would otherwise overtake work the host enqueued before it.  This is the
  // fallback for a torch_npu without that entry point.
  using Held = typename detail::ValueTuple<Elements>::type;
  auto held = detail::hold_args<Held>(
      args, std::make_index_sequence<std::tuple_size<Held>::value>{});
  if (detail::enqueue_launch(runtime, api, launch, stream, workspace_ptr,
                             workspace_size, prepared, held)) {
    return;
  }

  int launch_ret = 0;
  std::string launch_details;
  std::string launch_cleanup_error;
  {
    detail::StreamResourceScope scope(stream);
    if (!scope.active()) {
      throw std::runtime_error("fla_npu(stable): " + base +
                               " could not bind stream resources: " +
                               scope.reason());
    }
    launch_ret = launch(workspace_ptr, workspace_size, prepared.release(),
                        reinterpret_cast<void*>(stream));
    if (launch_ret != 0) {
      // Capture the primary error before the scope restores the thread.
      launch_details = runtime.recent_error_message();
    }
    if (scope.close() == detail::StreamResourceScope::Status::kFailed) {
      launch_cleanup_error = scope.reason();
    }
  }
  if (launch_ret != 0) {
    throw std::runtime_error("fla_npu(stable): " + base + " failed: " +
                             std::to_string(launch_ret) +
                             (launch_details.empty() ? "" : ". Error message: " + launch_details));
  }
  if (!launch_cleanup_error.empty()) {
    throw std::runtime_error("fla_npu(stable): " + base +
                             " stream resource restore failed: " +
                             launch_cleanup_error);
  }
}

}  // namespace stable
}  // namespace fla_npu_stable

// Arguments go in aclnn order; see the header comment for why that is checked
// offline rather than at run time.
#define FLA_STABLE_EXEC(api, workspace_meta, stream, ...)         \
  ::fla_npu_stable::stable::exec(                                   \
      (api), (workspace_meta), (stream),                          \
      std::forward_as_tuple(__VA_ARGS__))
