// Stable-ABI adapter for the in-place KDA RecoverSSM commit.

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <tuple>
#include <vector>

namespace {
using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::int_array;
using fla_npu_stable::stable::out_tensor;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::tensor;

constexpr const char* kSchema_kda_recoverssm_commit_compact_fused =
    "npu_kda_recoverssm_commit_compact_fused(Tensor state_bases, "
    "Tensor correction_bases, Tensor correction_block_strides, Tensor conv_bases, "
    "Tensor conv_block_strides, Tensor conv_channel_strides, Tensor conv_token_strides, "
    "Tensor(a!) initial_state_ref, Tensor correction_ref, Tensor(b!) conv_state_ref, Tensor k, Tensor g, "
    "Tensor state_indices, Tensor commit_lens, Tensor final_state_indices, "
    "Tensor boundary_state_indices, Tensor boundary_recovery_lens, int D, int P, int H, "
    "int C, int W, int S, int conv_state_layout, int stream) "
    "-> (Tensor(a!), Tensor(b!))";

std::tuple<Tensor, Tensor> run_kda_recoverssm_commit_compact_fused(
    Tensor state_bases,
    Tensor correction_bases, Tensor correction_block_strides,
    Tensor conv_bases, Tensor conv_block_strides,
    Tensor conv_channel_strides, Tensor conv_token_strides,
    Tensor initial_state_ref, Tensor correction_ref, Tensor conv_state_ref,
    Tensor k, Tensor g, Tensor state_indices, Tensor commit_lens,
    Tensor final_state_indices, Tensor boundary_state_indices,
    Tensor boundary_recovery_lens, int64_t D, int64_t P,
    int64_t H, int64_t C, int64_t W, int64_t S,
    int64_t conv_state_layout, int64_t stream)
{
    const TensorMeta meta = meta_of(initial_state_ref);
    FLA_STABLE_EXEC(
        "aclnnKdaRecoverssmCommitCompactFused", meta, stream,
        tensor(meta_of(state_bases)),
        tensor(meta_of(correction_bases)), tensor(meta_of(correction_block_strides)),
        tensor(meta_of(conv_bases)), tensor(meta_of(conv_block_strides)),
        tensor(meta_of(conv_channel_strides)), tensor(meta_of(conv_token_strides)),
        tensor(meta), tensor(meta_of(correction_ref)), tensor(meta_of(conv_state_ref)),
        tensor(meta_of(k)), tensor(meta_of(g)), tensor(meta_of(state_indices)),
        tensor(meta_of(commit_lens)), tensor(meta_of(final_state_indices)),
        tensor(meta_of(boundary_state_indices)), tensor(meta_of(boundary_recovery_lens)),
        scalar(D), scalar(P), scalar(H), scalar(C), scalar(W),
        scalar(S), scalar(conv_state_layout),
        out_tensor(meta_of(initial_state_ref)), out_tensor(meta_of(conv_state_ref)));
    return std::make_tuple(initial_state_ref, conv_state_ref);
}

constexpr const char* kSchemaRecoverLayers =
    "npu_kda_recoverssm_commit_compact_fused.layers(Tensor state_bases, "
    "Tensor correction_bases, Tensor correction_block_strides, Tensor conv_bases, "
    "Tensor conv_block_strides, Tensor conv_channel_strides, Tensor conv_token_strides, "
    "Tensor(a!) initial_state_ref, Tensor correction_ref, Tensor(b!) conv_state_ref, Tensor k, Tensor g, "
    "Tensor state_indices, Tensor commit_lens, Tensor final_state_indices, "
    "Tensor boundary_state_indices, Tensor boundary_recovery_lens, int D, int P, int H, "
    "int C, int W, int S, int conv_state_layout, Tensor layer_descriptors, int stream) "
    "-> (Tensor(a!), Tensor(b!))";

std::tuple<Tensor, Tensor> run_recoverssm_layers(
    Tensor state_bases,
    Tensor correction_bases, Tensor correction_block_strides,
    Tensor conv_bases, Tensor conv_block_strides,
    Tensor conv_channel_strides, Tensor conv_token_strides,
    Tensor initial_state_ref, Tensor correction_ref, Tensor conv_state_ref,
    Tensor k, Tensor g, Tensor state_indices, Tensor commit_lens,
    Tensor final_state_indices, Tensor boundary_state_indices,
    Tensor boundary_recovery_lens, int64_t D, int64_t P,
    int64_t H, int64_t C, int64_t W, int64_t S,
    int64_t conv_state_layout, Tensor layer_descriptors, int64_t stream)
{
    const TensorMeta meta = meta_of(initial_state_ref);
    // Never dereference device memory or storage outside a sliced host tensor.
    const auto desc = meta_of(layer_descriptors);
    std::vector<int64_t> values;
    if (desc.device_type == 0 && desc.scalar_type == 4 && desc.ndim == 1 && desc.contiguous && desc.sizes[0] > 0) {
        const auto *begin = static_cast<const int64_t *>(desc.data) + desc.storage_offset;
        values.assign(begin, begin + desc.sizes[0]);
    }
    FLA_STABLE_EXEC(
        "aclnnKdaRecoverssmCommitCompactFusedV2", meta, stream,
        tensor(meta_of(state_bases)),
        tensor(meta_of(correction_bases)), tensor(meta_of(correction_block_strides)),
        tensor(meta_of(conv_bases)), tensor(meta_of(conv_block_strides)),
        tensor(meta_of(conv_channel_strides)), tensor(meta_of(conv_token_strides)),
        tensor(meta), tensor(meta_of(correction_ref)), tensor(meta_of(conv_state_ref)),
        tensor(meta_of(k)), tensor(meta_of(g)), tensor(meta_of(state_indices)),
        tensor(meta_of(commit_lens)), tensor(meta_of(final_state_indices)),
        tensor(meta_of(boundary_state_indices)), tensor(meta_of(boundary_recovery_lens)),
        scalar(D), scalar(P), scalar(H), scalar(C), scalar(W),
        scalar(S), scalar(conv_state_layout), int_array(values),
        out_tensor(meta_of(initial_state_ref)), out_tensor(meta_of(conv_state_ref)));
    return std::make_tuple(initial_state_ref, conv_state_ref);
}
} // namespace
