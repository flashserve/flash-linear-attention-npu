// Host-only tests. Model CANN's single thread-local binding (Unuse is not pop).
#include "stable/stream_resources.h"
#include "chunk_gated_delta_rule_fwd_chunk_64_tiling.h"

#include <cassert>

namespace fla_npu_stable {
Runtime& Runtime::instance() {
  static Runtime runtime;
  return runtime;
}
std::string Runtime::recent_error_message() { return "test detail"; }
}  // namespace fla_npu_stable

namespace {
using namespace fla_npu_stable::stable::detail;

struct Limits {
  uint32_t cube;
  uint32_t vector;
};

thread_local Limits* bound = nullptr;
thread_local int fail_unuse = 0;

int get_limit(void* stream, int type, uint32_t* result) {
  auto* limits = static_cast<Limits*>(stream);
  *result = type == 0 ? limits->cube : limits->vector;
  return 0;
}

int get_current(int type, uint32_t* result) {
  Limits device{32, 64};
  return get_limit(bound ? bound : &device, type, result);
}

const StreamApi api{
    [](void* stream) {
      bound = static_cast<Limits*>(stream);
      return 0;
    },
    [](void* stream) {
      assert(stream == bound);
      bound = nullptr;
      return std::exchange(fail_unuse, 0);
    },
    get_current, get_limit,
    [](void** context) { *context = nullptr; return 0; },
    [](void*) { return 0; }};

void test_resources() {
  Limits target{8, 16}, outer{8, 8}, same{8, 16}, full{32, 64};
  const auto stream = reinterpret_cast<int64_t>(&target);
  for (auto* previous : {&outer, &target, &same, &full, static_cast<Limits*>(nullptr)}) {
    bound = previous;
    auto status = with_stream_resources(stream, [&] {
      assert(bound == (previous == &same ? &same : &target));
      return 0;
    }, api);
    assert(status.code == 0 && bound == previous);
  }

  bound = &outer;
  auto status = with_stream_resources(stream, [] {
    fail_unuse = 12;
    return 0;
  }, api);
  assert(status.code == 12 && bound == &outer);
  assert(status.message("op").find("aclrtUnuse") != std::string::npos);

  status = with_stream_resources(stream, [] {
    fail_unuse = 12;
    return 7;
  }, api);
  assert(status.code == 7 && status.details.find("12") != std::string::npos);
  assert(bound == &outer);

  auto fail = api;
  fail.use = [](void*) { return 9; };
  assert(with_stream_resources(stream, [] { assert(false); return 0; }, fail).code == 9);
  fail.unuse = nullptr;  // No partial binding on older runtimes.
  assert(with_stream_resources(stream, [&] { return bound == &outer ? 0 : 1; }, fail).code == 0);

  try {
    with_stream_resources(stream, []() -> int { throw std::runtime_error("prepare"); }, api);
    assert(false);
  } catch (const std::runtime_error& ex) {
    assert(std::string(ex.what()) == "prepare" && bound == &outer);
  }
  bound = nullptr;
}

void test_pipeline() {
  optiling::ChunkGatedDeltaRuleFwdPipelinePlan plan{};
  auto groups = [&](unsigned cube, unsigned vector, unsigned heads = 8) {
    return optiling::BuildChunkGatedDeltaRuleFwdPipelinePlan(
        1, heads, 1024, 1, 16, false, cube, vector, 512, &plan)
        ? plan.launchGroups : 0u;
  };
  assert(groups(8, 16) == 8);
  assert(groups(8, 8) == 4);
  assert(groups(4, 8) == 4);
  assert(groups(7, 15) == 6);
  assert(groups(8, 7) == 2);
  assert(groups(8, 16, 1) == 2);
  assert(groups(1, 8) == 0 && groups(8, 3) == 0);
  assert(optiling::BuildChunkGatedDeltaRuleFwdPipelinePlan(
      1, 1, 1024, 3, 16, true, 8, 8, 512, &plan));
  assert(plan.chainCount == 3 && plan.launchGroups == 4);
}
}  // namespace

int main() {
  test_resources();
  test_pipeline();
}
