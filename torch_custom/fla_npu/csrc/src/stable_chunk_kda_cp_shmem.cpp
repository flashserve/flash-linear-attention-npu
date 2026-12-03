// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <dlfcn.h>

#include <filesystem>
#include <limits>

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include "../../../../fla/ops/ascendc/cp/chunk_kda_cp_fwd/shmem/forward_host/session_api.h"

namespace {
using torch::stable::Tensor;
using OptionalTensor = std::optional<Tensor>;
namespace kcp = fla_npu_stable::stable;
struct KcpHostApi {
    decltype(&kcp_host_begin) begin;
    decltype(&kcp_host_finish) finish;
    decltype(&kcp_host_last_error) lastError;
};

template<class Fn>
Fn kcp_shmem_symbol(void* library, const char* name)
{
    auto fn = reinterpret_cast<Fn>(dlsym(library, name));
    if (fn == nullptr) {
        throw std::runtime_error(std::string("KCP SHMEM library is missing ") + name);
    }
    return fn;
}

void* open_kcp_shmem_library(const char* file)
{
    Dl_info location{};
    if (!dladdr(reinterpret_cast<void*>(&open_kcp_shmem_library), &location)) {
        throw std::runtime_error("cannot find the fla_npu Stable launcher");
    }
    const auto path = std::filesystem::canonical(location.dli_fname).parent_path() / file;
    auto handle = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!handle) {
        throw std::runtime_error(std::string("KCP SHMEM requires its packaged host library and matching SHMEM runtime: ") +
                                 dlerror());
    }
    return handle;
}

const KcpHostApi& kcp_named_host()
{
    static const auto host = [] {
        auto handle = open_kcp_shmem_library("libkcp_shmem_forward_host.so");
        try {
            if (kcp_shmem_symbol<decltype(&kcp_host_abi_version)>(handle, "kcp_host_abi_version")() !=
                KCP_HOST_ABI_VERSION) {
                throw std::runtime_error("KCP Host ABI does not match the Stable launcher");
            }
            return KcpHostApi{
                kcp_shmem_symbol<decltype(&kcp_host_begin)>(handle, "kcp_host_begin"),
                kcp_shmem_symbol<decltype(&kcp_host_finish)>(handle, "kcp_host_finish"),
                kcp_shmem_symbol<decltype(&kcp_host_last_error)>(handle, "kcp_host_last_error"),
            };
        } catch (...) {
            dlclose(handle);
            throw;
        }
    }();
    return host;
}

class KcpSubmission {
public:
    KcpSubmission(int64_t id, uint32_t direction, int32_t device, int64_t stream)
        : host_(kcp_named_host()), id_(id), direction_(direction)
    {
        const auto rc = host_.begin(id, direction, device, static_cast<uintptr_t>(stream), &view);
        if (rc != 0) {
            throw std::runtime_error(std::string("KCP Host: ") + host_.lastError());
        }
    }
    ~KcpSubmission() { host_.finish(id_, direction_, submitted_); }
    KcpSubmission(const KcpSubmission&) = delete;
    KcpSubmission& operator=(const KcpSubmission&) = delete;

    void commit() { submitted_ = true; }
    KcpHostSubmission view{};

private:
    const KcpHostApi& host_;
    int64_t id_;
    uint32_t direction_;
    bool submitted_ = false;
};

using kcp::nd_tensor;

kcp::TensorArg nd_tensor(const KcpHostSubmission& context)
{
    kcp::TensorMeta meta;
    meta.defined = true;
    meta.contiguous = true;
    meta.data = reinterpret_cast<void*>(context.address);
    meta.ndim = 1;
    meta.sizes = {static_cast<int64_t>(context.words)};
    meta.strides = {1};
    meta.storage_numel = meta.sizes[0];
    meta.scalar_type = kcp::at_shim::kLong;
    return kcp::TensorArg(meta, kcp::kAclFormatNd);
}

void check_kcp_named_forward_abi()
{
    auto& runtime = fla_npu_stable::Runtime::instance();
    Dl_info marker{}, query{}, launch{};
    if (!dladdr(runtime.symbol("flaKcpNamedForwardCacheAbi"), &marker) ||
        !dladdr(runtime.symbol("aclnnFlashKdaCpFwdGetWorkspaceSize"), &query) ||
        !dladdr(runtime.symbol("aclnnFlashKdaCpFwd"), &launch) ||
        marker.dli_fbase != query.dli_fbase || marker.dli_fbase != launch.dli_fbase) {
        throw std::runtime_error("KCP SHMEM requires one OPP with the named forward ABI");
    }
}

using NamedKcpForward = std::tuple<Tensor, OptionalTensor,
    OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
    OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
    OptionalTensor, OptionalTensor>;

NamedKcpForward run_kcp_fwd(
    int64_t id, int64_t stream,
    Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor alpha, std::optional<Tensor> bias,
    Tensor localCuSeqlens, Tensor preByPart, Tensor postByPart,
    int64_t partitionLayout, int64_t frontNumSeqs, int64_t exchangeMode,
    int64_t layout, double scale, double lowerBound, bool saveFinal,
    bool saveTraining, bool disableRecompute, int64_t savedChunks)
{
    const auto shape = kcp::meta_of(q);
    static const bool abiChecked = [] { check_kcp_named_forward_abi(); return true; }();
    (void)abiChecked;
    KcpSubmission submission(id, KCP_HOST_FORWARD, shape.device_index, stream);
    const auto& plan = submission.view;
    const auto& context = plan;
    const char* layouts[] = {"BNSD", "BSND", "TND", "NTD"};
    if (shape.device_type != aoti_torch_device_type_privateuse1() || layout < 0 || layout > 3) {
        throw std::invalid_argument("KCP SHMEM AllGather must match its open session and input layout");
    }
    const bool packed = layout >= 2;
    const bool tokenMajor = layout == 1 || layout == 2;
    if (shape.ndim != (packed ? 3 : 4) || (!packed && shape.sizes[0] != 1)) {
        throw std::invalid_argument("KCP SHMEM AllGather Q has the wrong rank for its input layout");
    }
    const int firstAxis = packed ? 0 : 1;
    const auto heads = shape.sizes[firstAxis + tokenMajor];
    const auto tokens = shape.sizes[firstAxis + !tokenMajor];
    if (heads < 1 || heads > plan.heads || tokens < 1 || tokens > std::numeric_limits<int32_t>::max() ||
        shape.sizes.back() != 128) {
        throw std::invalid_argument("KCP SHMEM AllGather Q exceeds the session head or token limits");
    }
    const auto boundaries = kcp::meta_of(localCuSeqlens);
    if (boundaries.ndim != 1 || boundaries.sizes[0] < 2 ||
        boundaries.sizes[0] - 1 > tokens || boundaries.scalar_type != kcp::at_shim::kInt ||
        boundaries.device_type != shape.device_type || boundaries.device_index != shape.device_index ||
        boundaries.strides[0] != 1) {
        throw std::invalid_argument("KCP SHMEM needs its NPU INT64 window and INT32 local boundaries");
    }
    const auto partition_count = [](const Tensor& values) {
        const auto meta = kcp::meta_of(values);
        if (meta.device_type != aoti_torch_device_type_cpu() || meta.scalar_type != kcp::at_shim::kLong ||
            meta.ndim != 1 || meta.sizes[0] != 1 || meta.strides[0] != 1) {
            throw std::invalid_argument("KCP continuous partition counts require CPU INT64[1]");
        }
        return static_cast<const int64_t*>(meta.data)[meta.storage_offset];
    };
    const auto pre = partition_count(preByPart);
    const auto post = partition_count(postByPart);
    if (partitionLayout != 0 || frontNumSeqs != 0 || (exchangeMode != 0 && exchangeMode != plan.exchange_mode) ||
        pre < 0 || pre > plan.rank || post < 0 || post >= plan.world - plan.rank ||
        (exchangeMode == 0 && (pre != 0 || post != 0))) {
        throw std::invalid_argument("KCP SHMEM AllGather requires valid continuous partition dependencies");
    }
    auto output = packed ? kcp::allocate_sizes({tokens, heads, 128}, shape.scalar_type, shape) :
                           kcp::allocate_sizes({1, tokens, heads, 128}, shape.scalar_type, shape);
    std::optional<Tensor> final;
    if (saveFinal) {
        final = kcp::allocate_sizes({boundaries.sizes[0] - 1, heads, 128, 128}, kcp::at_shim::kFloat, shape);
    }
    if ((disableRecompute && (!saveTraining || savedChunks < 1 || savedChunks > tokens)) ||
        (!disableRecompute && savedChunks != 0)) {
        throw std::invalid_argument("invalid KCP forward cache policy or chunk count");
    }
    OptionalTensor h0, aqk, akk, gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff;
    if (saveTraining) {
        const auto floatType = kcp::at_shim::kFloat;
        const auto mathType = shape.scalar_type;
        h0 = kcp::allocate_sizes({1, heads, 128, 128}, floatType, shape);
        aqk = kcp::allocate_sizes({1, heads, tokens, 32}, mathType, shape);
        akk = kcp::allocate_sizes({1, heads, tokens, 32}, mathType, shape);
        qHat = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
        kHat = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
        qRstd = kcp::allocate_sizes({1, heads, tokens}, floatType, shape);
        kRstd = kcp::allocate_sizes({1, heads, tokens}, floatType, shape);
        betaEff = kcp::allocate_sizes({1, heads, tokens}, floatType, shape);
        if (disableRecompute) {
            gk = kcp::allocate_sizes({1, heads, tokens, 128}, floatType, shape);
            w = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            qg = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            kg = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            vNew = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            h = kcp::allocate_sizes({savedChunks, heads, 128, 128}, mathType, shape);
        }
    }
    using kcp::nd_optional_tensor;
    using kcp::scalar;
    const int64_t epoch = plan.epoch;
    FLA_STABLE_EXEC("aclnnFlashKdaCpFwd", shape, stream,
        nd_tensor(q), nd_tensor(k), nd_tensor(v), nd_tensor(gate), nd_tensor(beta), nd_tensor(alpha),
        nd_optional_tensor(bias), nd_tensor(localCuSeqlens), kcp::int_array({pre}),
        kcp::int_array({post}), nd_tensor(context), scalar(partitionLayout), scalar(frontNumSeqs),
        scalar(exchangeMode), scalar(epoch), kcp::CStrArg(layouts[layout]), scalar(scale), scalar(lowerBound),
        scalar(disableRecompute), nd_tensor(output), nd_optional_tensor(final),
        nd_optional_tensor(h0), nd_optional_tensor(aqk), nd_optional_tensor(akk),
        nd_optional_tensor(gk), nd_optional_tensor(w), nd_optional_tensor(qg), nd_optional_tensor(kg),
        nd_optional_tensor(vNew), nd_optional_tensor(h), nd_optional_tensor(qHat), nd_optional_tensor(kHat),
        nd_optional_tensor(qRstd), nd_optional_tensor(kRstd), nd_optional_tensor(betaEff));
    submission.commit();
    return {output, final, h0, aqk, akk, gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff};
}

using NamedKcpReverse = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, OptionalTensor>;

NamedKcpReverse run_kcp_bwd(
    Tensor aqk, OptionalTensor qg, OptionalTensor kg, OptionalTensor w, Tensor dOutput, Tensor akk,
    OptionalTensor gk, Tensor betaEff, Tensor localCuSeqlens, int64_t id, int64_t stream,
    int64_t pre, int64_t post, bool exchange, double scale, double lowerBound,
    OptionalTensor v, OptionalTensor gate, OptionalTensor beta, OptionalTensor qHat, OptionalTensor kHat,
    OptionalTensor qRstd, OptionalTensor kRstd, OptionalTensor alpha, OptionalTensor bias,
    OptionalTensor h, OptionalTensor vNew, OptionalTensor h0)
{
    using namespace fla_npu_stable::stable;
    const bool saved = h.has_value();
    if (!h0 || !v || !gate || !beta || !qHat || !kHat || !qRstd || !kRstd || !alpha ||
        (saved && (!qg || !kg || !w || !gk)) || vNew.has_value() != saved ||
        (!saved && (qg || kg || w || gk))) {
        throw std::invalid_argument("KCP reverse inputs do not match the forward cache policy");
    }
    const auto shape = meta_of(*qHat);
    KcpSubmission submission(id, KCP_HOST_REVERSE, shape.device_index, stream);
    const auto& plan = submission.view;
    const auto& context = plan;
    const auto cuts = meta_of(localCuSeqlens);
    if (shape.device_type != aoti_torch_device_type_privateuse1() || shape.scalar_type != at_shim::kBFloat16 ||
        shape.ndim != 4 || shape.sizes[0] != 1 || shape.sizes[1] < 1 || shape.sizes[1] > plan.heads ||
        shape.sizes[2] < 1 || shape.sizes[2] > std::numeric_limits<int32_t>::max() || shape.sizes[3] != 128 ||
        cuts.device_type != shape.device_type || cuts.device_index != shape.device_index ||
        cuts.scalar_type != at_shim::kInt || cuts.ndim != 1 || cuts.sizes[0] < 2 || cuts.strides[0] != 1 ||
        cuts.sizes[0] - 1 > shape.sizes[2] || pre < 0 || pre > plan.rank || post < 0 ||
        post >= plan.world - plan.rank || (!exchange && (pre != 0 || post != 0))) {
        throw std::invalid_argument("KCP reverse state requires its AllGather session, stream and matching tensors");
    }
    const auto heads = shape.sizes[1];
    const auto tokens = shape.sizes[2];
    auto dQuery = allocate_sizes({1, heads, tokens, 128}, at_shim::kBFloat16, shape);
    auto dKey = allocate_sizes({1, heads, tokens, 128}, at_shim::kBFloat16, shape);
    auto dGate = allocate_sizes({1, heads, tokens, 128}, meta_of(*gate).scalar_type, shape);
    auto dBeta = allocate_sizes({1, heads, tokens}, meta_of(*beta).scalar_type, shape);
    auto dAlpha = allocate_sizes({heads}, at_shim::kFloat, shape);
    OptionalTensor dBias;
    if (bias) {
        dBias = allocate_sizes({heads, 128}, at_shim::kFloat, shape);
    }
    auto dValue = allocate_sizes({1, heads, tokens, 128}, at_shim::kBFloat16, shape);
    const int64_t epoch = plan.epoch;
    const OptionalTensor empty;
    FLA_STABLE_EXEC("aclnnFlashKdaCpBwd", shape, stream,
        nd_tensor(context), nd_tensor(localCuSeqlens), int_array({pre}), int_array({post}),
        nd_optional_tensor(qHat), nd_optional_tensor(kHat), nd_optional_tensor(v), nd_optional_tensor(gate),
        nd_optional_tensor(beta), nd_optional_tensor(alpha), nd_optional_tensor(bias),
        nd_optional_tensor(empty), nd_optional_tensor(empty), nd_optional_tensor(h0),
        nd_tensor(aqk), nd_tensor(akk), nd_optional_tensor(gk), nd_optional_tensor(w),
        nd_optional_tensor(qg), nd_optional_tensor(kg),
        nd_optional_tensor(vNew), nd_optional_tensor(h), nd_optional_tensor(qRstd), nd_optional_tensor(kRstd),
        nd_tensor(betaEff), nd_tensor(dOutput), nd_optional_tensor(empty),
        scalar(int64_t{exchange}), scalar(epoch), kcp::CStrArg("BNSD"), scalar(scale),
        scalar(true), scalar(true), scalar(true), scalar(false), scalar(lowerBound), scalar(saved),
        nd_optional_tensor(dQuery), nd_optional_tensor(dKey), nd_tensor(dValue), nd_optional_tensor(dGate),
        nd_optional_tensor(dBeta), nd_optional_tensor(dAlpha), nd_optional_tensor(dBias), nd_optional_tensor(empty));
    submission.commit();
    return {dValue, dQuery, dKey, dGate, dBeta, dAlpha, dBias};
}
}
