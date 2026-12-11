// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <dlfcn.h>

#include <filesystem>
#include <limits>

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include "kcp_shmem/session_api.h"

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
    KcpSubmission(int64_t id, int32_t device, int64_t stream)
        : host_(kcp_named_host()), id_(id)
    {
        const auto rc = host_.begin(id, device, static_cast<uintptr_t>(stream), &view);
        if (rc != 0) {
            throw std::runtime_error(std::string("KCP Host: ") + host_.lastError());
        }
    }
    ~KcpSubmission() { host_.finish(id_, submitted_); }
    KcpSubmission(const KcpSubmission&) = delete;
    KcpSubmission& operator=(const KcpSubmission&) = delete;

    void commit() { submitted_ = true; }
    KcpHostSubmission view{};

private:
    const KcpHostApi& host_;
    int64_t id_;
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
    if (!dladdr(runtime.symbol("flaKcpForwardPreprocessedInputsAbi"), &marker) ||
        !dladdr(runtime.symbol("aclnnFlashKdaCpFwdGetWorkspaceSize"), &query) ||
        !dladdr(runtime.symbol("aclnnFlashKdaCpFwd"), &launch) ||
        marker.dli_fbase != query.dli_fbase || marker.dli_fbase != launch.dli_fbase) {
        throw std::runtime_error("KCP SHMEM requires one OPP with the named forward ABI");
    }
}

constexpr const char* kSchema_flash_kda_cp_fwd =
    "_kcp_fwd(int session_id, int stream, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, "
        "Tensor? a_log, Tensor? bias, Tensor local_cu_seqlens, Tensor pre_by_part, Tensor post_by_part, "
        "int partition_layout, int front_num_seqs, int exchange_mode, int layout, float scale, float lower_bound, "
        "bool state_v_first, bool safe_gate, bool use_gate_in_kernel, "
        "bool use_qk_l2norm_in_kernel, bool use_beta_sigmoid_in_kernel, "
        "bool output_final_state, bool save_training, bool disable_recompute, int saved_chunks) "
        "-> (Tensor out, Tensor? final_state, Tensor? H0, Tensor? aqk, Tensor? akk, "
        "Tensor? gk, Tensor? w, Tensor? qg, Tensor? kg, Tensor? v_new, Tensor? h, "
        "Tensor? q_hat, Tensor? k_hat, Tensor? q_rstd, Tensor? k_rstd, Tensor? beta_eff)";

using NamedKcpForward = std::tuple<Tensor, OptionalTensor,
    OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
    OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
    OptionalTensor, OptionalTensor>;

NamedKcpForward run_kcp_fwd(
    int64_t session_id, int64_t stream,
    Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, OptionalTensor a_log, OptionalTensor bias,
    Tensor local_cu_seqlens, Tensor pre_by_part, Tensor post_by_part,
    int64_t partition_layout, int64_t front_num_seqs, int64_t exchange_mode,
    int64_t layout, double scale, double lower_bound, bool state_v_first, bool safe_gate,
    bool use_gate_in_kernel, bool use_qk_l2norm_in_kernel, bool use_beta_sigmoid_in_kernel, bool output_final_state,
    bool save_training, bool disable_recompute, int64_t saved_chunks)
{
    const auto shape = kcp::meta_of(q);
    static const bool abiChecked = [] { check_kcp_named_forward_abi(); return true; }();
    (void)abiChecked;
    KcpSubmission submission(session_id, shape.device_index, stream);
    const auto& plan = submission.view;
    const auto& context = plan;
    const char* layouts[] = {"BNSD", "BSND", "TND", "NTD"};
    if (shape.device_type != aoti_torch_device_type_privateuse1() || layout < 0 || layout > 3) {
        throw std::invalid_argument("KCP SHMEM forward must match its open session and input layout");
    }
    const bool packed = layout >= 2;
    const bool tokenMajor = layout == 1 || layout == 2;
    if (shape.ndim != (packed ? 3 : 4) || (!packed && shape.sizes[0] != 1)) {
        throw std::invalid_argument("KCP SHMEM forward Q has the wrong rank for its input layout");
    }
    const int firstAxis = packed ? 0 : 1;
    const auto heads = shape.sizes[firstAxis + tokenMajor];
    const auto tokens = shape.sizes[firstAxis + !tokenMajor];
    if (heads < 1 || heads > plan.heads || tokens < 1 || tokens > std::numeric_limits<int32_t>::max() ||
        shape.sizes.back() != 128) {
        throw std::invalid_argument("KCP SHMEM forward Q exceeds the session head or token limits");
    }
    const auto boundaries = kcp::meta_of(local_cu_seqlens);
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
    const auto pre = partition_count(pre_by_part);
    const auto post = partition_count(post_by_part);
    const bool wholeWorld = partition_layout >= 2 && partition_layout <= 4 && (plan.world == 4 || (partition_layout >= 3 && plan.world == 8)) && boundaries.sizes[0] == 2 &&
                            pre == plan.rank && post == plan.world - plan.rank - 1;
    const bool packedRelay = ((plan.world == 6 && (partition_layout == 5 || partition_layout == 6)) ||
                              (plan.world == 4 && (partition_layout == 6 || partition_layout == 10) && layout == 2 && (heads == 32 || heads == 96))) &&
                             (exchange_mode == 0 || exchange_mode == 2) && !output_final_state && !save_training;
    if ((partition_layout != 0 && !wholeWorld && !packedRelay) || front_num_seqs != 0 || (exchange_mode != 0 && exchange_mode != plan.exchange_mode) ||
        pre < 0 || pre > plan.rank || post < 0 || post >= plan.world - plan.rank ||
        (exchange_mode == 0 && (pre != 0 || post != 0))) {
        throw std::invalid_argument("KCP SHMEM forward requires valid continuous partition dependencies");
    }
    auto output = packed ? kcp::allocate_sizes({tokens, heads, 128}, shape.scalar_type, shape) :
                           kcp::allocate_sizes({1, tokens, heads, 128}, shape.scalar_type, shape);
    std::optional<Tensor> final;
    if (output_final_state) {
        final = kcp::allocate_sizes({boundaries.sizes[0] - 1, heads, 128, 128}, kcp::at_shim::kFloat, shape);
    }
    if (saved_chunks < 0 || saved_chunks > tokens ||
        (disable_recompute && (!save_training || saved_chunks == 0))) {
        throw std::invalid_argument("invalid KCP forward cache policy or chunk count");
    }
    OptionalTensor h0, aqk, akk, gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff;
    if (save_training) {
        const auto floatType = kcp::at_shim::kFloat;
        const auto mathType = shape.scalar_type;
        h0 = kcp::allocate_sizes({1, heads, 128, 128}, floatType, shape);
        aqk = kcp::allocate_sizes({1, heads, tokens, 32}, mathType, shape);
        akk = kcp::allocate_sizes({1, heads, tokens, 32}, mathType, shape);
        if (use_qk_l2norm_in_kernel) {
            qHat = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            kHat = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            qRstd = kcp::allocate_sizes({1, heads, tokens}, floatType, shape);
            kRstd = kcp::allocate_sizes({1, heads, tokens}, floatType, shape);
        }
        if (use_beta_sigmoid_in_kernel) {
            betaEff = kcp::allocate_sizes({1, heads, tokens}, floatType, shape);
        }
        if (disable_recompute) {
            gk = kcp::allocate_sizes({1, heads, tokens, 128}, floatType, shape);
            w = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            qg = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            kg = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
            vNew = kcp::allocate_sizes({1, heads, tokens, 128}, mathType, shape);
        }
    }
    if (saved_chunks != 0) {
        h = kcp::allocate_sizes({saved_chunks, heads, 128, 128}, shape.scalar_type, shape);
    }
    using kcp::nd_optional_tensor;
    using kcp::scalar;
    const int64_t epoch = plan.epoch;
    FLA_STABLE_EXEC("aclnnFlashKdaCpFwd", shape, stream,
        nd_tensor(q), nd_tensor(k), nd_tensor(v), nd_tensor(gate), nd_tensor(beta), nd_optional_tensor(a_log),
        nd_optional_tensor(bias), nd_tensor(local_cu_seqlens), kcp::int_array({pre}),
        kcp::int_array({post}), nd_tensor(context), scalar(partition_layout), scalar(front_num_seqs),
        scalar(exchange_mode), scalar(epoch), kcp::CStrArg(layouts[layout]), scalar(scale), scalar(lower_bound),
        scalar(state_v_first), scalar(safe_gate), scalar(use_gate_in_kernel), scalar(use_qk_l2norm_in_kernel),
        scalar(use_beta_sigmoid_in_kernel), scalar(disable_recompute), nd_tensor(output), nd_optional_tensor(final),
        nd_optional_tensor(h0), nd_optional_tensor(aqk), nd_optional_tensor(akk),
        nd_optional_tensor(gk), nd_optional_tensor(w), nd_optional_tensor(qg), nd_optional_tensor(kg),
        nd_optional_tensor(vNew), nd_optional_tensor(h), nd_optional_tensor(qHat), nd_optional_tensor(kHat),
        nd_optional_tensor(qRstd), nd_optional_tensor(kRstd), nd_optional_tensor(betaEff));
    submission.commit();
    return {output, final, h0, aqk, akk, gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff};
}
} // namespace
