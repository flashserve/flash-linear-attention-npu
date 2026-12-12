#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include <cstdint>
#include <stdexcept>

namespace {
using torch::stable::Tensor;
using namespace fla_npu_stable::stable;

constexpr const char* kSchema_mega_recurrent_kda_metadata =
    "npu_mega_recurrent_kda_metadata(Tensor cu_seqlens, int tokens, int stream) -> Tensor";

Tensor run_mega_recurrent_kda_metadata(Tensor cu_seqlens, int64_t tokens, int64_t stream)
{
    if (tokens <= 0 || tokens > INT32_MAX) {
        throw std::invalid_argument("tokens must fit a positive int32");
    }
    constexpr int32_t kMetadataInt32 = 3;
    const auto prefix = meta_of(cu_seqlens);
    auto out = allocate_sizes({2 + (tokens + 15) / 16}, kMetadataInt32, prefix);
    FLA_STABLE_EXEC("aclnnMegaRecurrentKdaMetadata", prefix, stream, nd_tensor(prefix), scalar(tokens),
                    nd_out_tensor(meta_of(out)));
    return out;
}
} // namespace
