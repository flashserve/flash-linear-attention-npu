#include "stable/runtime.h"

#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace fla_npu_stable {

namespace {

// torch_npu's entry point for "run this callable on the task queue", the same
// one its own inductor and mstx paths use.  Two spellings because the newer
// overload takes the callable by const reference and keeps the full operator
// name, while the older one takes it by value.
//
// This is what makes a submission that does not wait for the queue to drain
// ordering-safe: the callable runs on the queue's consumer thread, in queue
// order, so it is the queue -- not a host-side barrier -- that keeps our
// kernel behind everything the host enqueued before us.
constexpr const char* kQueueEnqueueV2 =
    "_ZN6at_npu6native9OpCommand10RunOpApiV2ERKNSt7__cxx1112basic_"
    "stringIcSt11char_traitsIcESaIcEEERKSt8functionIFivEEb";
constexpr const char* kQueueEnqueueV1 =
    "_ZN6at_npu6native9OpCommand8RunOpApiERKNSt7__cxx1112basic_"
    "stringIcSt11char_traitsIcESaIcEEESt8functionIFivEEb";

void* dlopen_required(const std::string& path, const char* what) {
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    throw std::runtime_error(
        std::string(what) + ": dlopen failed for " + path + ": " + dlerror());
  }
  return handle;
}

// torch_npu is loaded by the time an operator runs (fla_npu imports it first),
// so the global namespace normally has the symbol.  The dlopen fallback covers
// a host that loaded the extension with RTLD_LOCAL instead.
void* find_exported(const char* name) {
  if (void* address = dlsym(RTLD_DEFAULT, name)) {
    return address;
  }
  static const char* const kLibraries[] = {"libtorch_npu.so",
                                           "libtorch_npu.so.2",
                                           "libtorch_npu.so.1"};
  for (const char* library : kLibraries) {
    void* handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      continue;
    }
    if (void* address = dlsym(handle, name)) {
      return address;
    }
  }
  return nullptr;
}

}  // namespace

Runtime& Runtime::instance() {
  static Runtime runtime;
  return runtime;
}

namespace {

// `os.pathsep`-separated path list, highest priority first.
std::vector<std::string> split_path_list(const char* value) {
  std::vector<std::string> paths;
  std::string current;
  for (const char* p = value;; ++p) {
    if (*p == ':' || *p == '\0') {
      if (!current.empty()) {
        paths.push_back(current);
      }
      current.clear();
      if (*p == '\0') {
        break;
      }
    } else {
      current.push_back(*p);
    }
  }
  return paths;
}

}  // namespace

void Runtime::init(const std::string& custom_lib_path) {
  std::lock_guard<std::mutex> guard(mutex_);
  if (initialized_) {
    return;
  }
  std::vector<std::string> custom_paths;
  if (!custom_lib_path.empty()) {
    custom_paths = split_path_list(custom_lib_path.c_str());
  } else {
    // FLA_NPU_OP_API_LIBS (plural) is an os.pathsep-separated list, highest
    // priority first: overlay vendors first, the complete base library last.
    // FLA_NPU_OP_API_LIB (singular) stays supported for single-library setups.
    const char* plural = std::getenv("FLA_NPU_OP_API_LIBS");
    if (plural != nullptr && *plural != '\0') {
      custom_paths = split_path_list(plural);
    }
    if (custom_paths.empty()) {
      const char* env = std::getenv("FLA_NPU_OP_API_LIB");
      if (env != nullptr && *env != '\0') {
        custom_paths.push_back(env);
      }
    }
  }
  if (custom_paths.empty()) {
    throw std::runtime_error(
        "stable launcher: FLA_NPU_OP_API_LIB is not set; call "
        "fla_npu.load_ascendc_opapi_libraries() before using the stable launcher");
  }
  for (const std::string& path : custom_paths) {
    custom_handles_.push_back(open_custom_library(path));
  }
  cann_handle_ = dlopen_required("libopapi.so", "CANN opapi");
  initialized_ = true;
}

void* Runtime::open_custom_library(const std::string& path) {
  return dlopen_required(path, "FLA custom opapi");
}

void* Runtime::symbol(const std::string& name) {
  init();
  std::lock_guard<std::mutex> guard(mutex_);
  auto it = cache_.find(name);
  if (it != cache_.end()) {
    return it->second;
  }
  void* addr = nullptr;
  // Ordered search: the first custom library that exports the symbol wins, so an
  // overlay vendor overrides the base vendor regardless of the backend choice.
  for (void* handle : custom_handles_) {
    if (handle == nullptr) {
      continue;
    }
    addr = dlsym(handle, name.c_str());
    if (addr != nullptr) {
      break;
    }
  }
  if (addr == nullptr && cann_handle_ != nullptr) {
    addr = dlsym(cann_handle_, name.c_str());
  }
  if (addr == nullptr) {
    throw std::runtime_error("stable launcher: symbol not found: " + name);
  }
  cache_[name] = addr;
  return addr;
}

void* Runtime::acl_rt_symbol(const std::string& name) {
  // aclrt* entry points are exported by libascendcl, which torch_npu loads
  // globally by the time an operator runs.  The global lookup therefore
  // normally wins; the explicit dlopen and symbol() fallbacks cover a host that
  // loaded it locally or vendored the symbol elsewhere.
  if (void* address = dlsym(RTLD_DEFAULT, name.c_str())) {
    return address;
  }
  static void* acl = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
  if (acl != nullptr) {
    if (void* address = dlsym(acl, name.c_str())) {
      return address;
    }
  }
  try {
    return symbol(name);
  } catch (const std::exception&) {
    return nullptr;
  }
}

std::string Runtime::recent_error_message() {
  using GetError = const char* (*)();
  GetError get_error = nullptr;
  try {
    get_error = reinterpret_cast<GetError>(symbol("aclGetRecentErrMsg"));
  } catch (const std::exception&) {
    static void* acl = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    if (acl != nullptr) {
      get_error = reinterpret_cast<GetError>(dlsym(acl, "aclGetRecentErrMsg"));
    }
  }
  if (get_error == nullptr) {
    return {};
  }
  const char* message = get_error();
  return message == nullptr ? std::string() : std::string(message);
}

void* Runtime::queue_enqueue() {
  if (!queue_enqueue_looked_up_) {
    queue_enqueue_ = find_exported(kQueueEnqueueV2);
    if (queue_enqueue_ != nullptr) {
      queue_enqueue_takes_value_ = false;
    } else {
      queue_enqueue_ = find_exported(kQueueEnqueueV1);
      queue_enqueue_takes_value_ = queue_enqueue_ != nullptr;
    }
    queue_enqueue_looked_up_ = true;
  }
  return queue_enqueue_;
}

bool Runtime::enqueue_enabled() {
  // Read once per process: the answer decides which stream accessor the Python
  // glue uses, so it must not change between two calls of the same shape.
  static const bool enabled = []() -> bool {
    const char* requested = std::getenv("FLA_NPU_STABLE_LAUNCH");
    if (requested != nullptr && std::string(requested) == "inline") {
      return false;
    }
    return Runtime::instance().queue_enqueue() != nullptr;
  }();
  return enabled;
}

void Runtime::enqueue(const std::string& name, const std::function<int()>& fn) {
  void* entry = queue_enqueue();
  if (entry == nullptr) {
    throw std::runtime_error(
        "stable launcher: torch_npu's task queue entry point is not available");
  }
  if (queue_enqueue_takes_value_) {
    using EnqueueByValueFn = void (*)(const std::string&, std::function<int()>,
                                      bool);
    std::function<int()> copy = fn;  // the callee moves out of this one
    reinterpret_cast<EnqueueByValueFn>(entry)(name, std::move(copy), false);
    return;
  }
  using EnqueueFn = void (*)(const std::string&, const std::function<int()>&,
                             bool);
  reinterpret_cast<EnqueueFn>(entry)(name, fn, false);
}

}  // namespace fla_npu_stable

// Version 1 guarantees overlay -> base -> CANN lookup in this launcher.
extern "C" __attribute__((visibility("default")))
std::int32_t fla_npu_stable_overlay_order_version() {
  return 1;
}
