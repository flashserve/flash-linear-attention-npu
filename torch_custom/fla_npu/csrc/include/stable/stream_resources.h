// Stream resource bindings belong to the host thread, not to the ACL context.
// ACL exposes the effective limits but no handle for the previous binding.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "stable/runtime.h"

namespace fla_npu_stable::stable::detail {

struct StreamApi {
  using Bind = int (*)(void*);
  using GetCurrent = int (*)(int, uint32_t*);
  using GetLimit = int (*)(void*, int, uint32_t*);
  using GetContext = int (*)(void**);

  Bind use;
  Bind unuse;
  GetCurrent current;
  GetLimit limit;
  GetContext get_context;
  Bind set_context;

  static const StreamApi& instance() {
    static const StreamApi api = [] {
      auto& rt = Runtime::instance();
      return StreamApi{
          reinterpret_cast<Bind>(rt.acl_rt_symbol("aclrtUseStreamResInCurrentThread")),
          reinterpret_cast<Bind>(rt.acl_rt_symbol("aclrtUnuseStreamResInCurrentThread")),
          reinterpret_cast<GetCurrent>(rt.acl_rt_symbol("aclrtGetResInCurrentThread")),
          reinterpret_cast<GetLimit>(rt.acl_rt_symbol("aclrtGetStreamResLimit")),
          reinterpret_cast<GetContext>(rt.acl_rt_symbol("aclrtGetCurrentContext")),
          reinterpret_cast<Bind>(rt.acl_rt_symbol("aclrtSetCurrentContext"))};
    }();
    return api;
  }
};

// A synchronous handoff only when the budgets differ. Reuse one helper per
// submitting thread. The caller keeps its stream binding and waits for ACLNN
// to return, so descriptor lifetimes and queue order stay unchanged.
class StreamWorker {
 public:
  StreamWorker() : thread_([this] {
    for (;;) {
      wait_for(true);
      if (!task_) {
        return;
      }
      try {
        (*task_)();
      } catch (...) {
        error_ = std::current_exception();
      }
      signal(false);
    }
  }) {}

  ~StreamWorker() {
    task_ = nullptr;
    signal(true);
    thread_.join();
  }

  void run(const std::function<void()>& task) {
    // One caller per worker. Do not return until the borrowed task completes.
    task_ = &task;
    signal(true);
    wait_for(false);
    if (error_) {
      std::rethrow_exception(std::exchange(error_, nullptr));
    }
  }

 private:
  void signal(bool pending) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_.store(pending, std::memory_order_release);
    }
    ready_.notify_one();
  }

  void wait_for(bool pending) {
    // Avoid two scheduler round trips for short decode calls. A worker
    // without more work parks after a bounded number of polls.
    auto done = [&] { return pending_.load(std::memory_order_acquire) == pending; };
    for (unsigned i = 0; i < 32768; ++i) {
      if (done()) {
        return;
      }
    }
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, done);
  }

  std::atomic<bool> pending_{false};
  std::mutex mutex_;
  std::condition_variable ready_;
  const std::function<void()>* task_{nullptr};
  std::exception_ptr error_;
  std::thread thread_;
};

inline StreamWorker& stream_worker() {
  thread_local StreamWorker worker;
  return worker;
}

struct StreamStatus {
  int code{0};
  const char* phase{nullptr};
  std::string details;

  void record(int ret, const char* stage = nullptr) {
    if (ret != 0 && code == 0) {
      code = ret;
      phase = stage;
      details = Runtime::instance().recent_error_message();
    }
  }

  std::string message(const std::string& api, bool async = false) const {
    return api + (phase ? std::string(" ") + phase : "") +
           (async ? " failed asynchronously: " : " failed: ") +
           std::to_string(code) +
           (details.empty() ? "" : ". Error message: " + details);
  }

  void check(const std::string& api) const {
    if (code != 0) {
      throw std::runtime_error("fla_npu(stable): " + message(api));
    }
  }
};

template <class Call>
StreamStatus with_stream_resources(int64_t stream, Call&& call,
                                   const StreamApi& api = StreamApi::instance()) {
  StreamStatus result;
  // Older runtimes have no stream resource API.
  if (!api.use || !api.unuse || !api.current || !api.limit ||
      !api.get_context || !api.set_context) {
    result.record(call());
    return result;
  }

  auto* target = reinterpret_cast<void*>(stream);
  for (int type : {0, 1}) {  // ACL_RT_DEV_RES_CUBE_CORE, ACL_RT_DEV_RES_VECTOR_CORE
    uint32_t current = 0;
    uint32_t limit = 0;
    result.record(api.current(type, &current), "aclrtGetResInCurrentThread");
    if (!result.code) {
      result.record(api.limit(target, type, &limit), "aclrtGetStreamResLimit");
    }
    if (result.code) {
      return result;
    }
    if (current == limit) {
      continue;
    }

    void* context = nullptr;
    result.record(api.get_context(&context), "aclrtGetCurrentContext");
    if (result.code) {
      return result;
    }
    stream_worker().run([&] {
      result.record(api.set_context(context), "aclrtSetCurrentContext");
      if (result.code) {
        return;
      }
      result.record(api.use(target), "aclrtUseStreamResInCurrentThread");
      if (result.code) {
        return;
      }
      try {
        result.record(call());  // Capture the primary error before Unuse.
      } catch (...) {
        api.unuse(target);
        throw;
      }
      const int release = api.unuse(target);
      if (release != 0 && result.code != 0) {
        result.details += " (aclrtUnuseStreamResInCurrentThread failed: " +
                          std::to_string(release) + ")";
      }
      result.record(release, "aclrtUnuseStreamResInCurrentThread");
    });
    return result;
  }
  // Equal budgets include framework-owned bindings and the ordinary default
  // stream. Never Unuse a binding we did not establish.
  result.record(call());
  return result;
}

}  // namespace fla_npu_stable::stable::detail
