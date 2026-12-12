#pragma once

#include "kernel_operator.h"
#include "kda_recoverssm_commit_compact_fused_tiling.h"

namespace KdaRecoverssm
{
// Only logical elements are transferred. The row gap belongs to the UB view.
template <bool Load, typename T>
__aicore__ inline bool TransferStateRows(AscendC::GlobalTensor<T> gm, AscendC::LocalTensor<T> ub,
                                        uint32_t rows, uint64_t gmStride, uint64_t gmColumnStride)
{
    using namespace AscendC;
    constexpr uint32_t rowBytes = KeyDim * sizeof(T);
    constexpr uint32_t ubGap = sizeof(T) == sizeof(float) ? (StateRowBytes - rowBytes) / CopyBlockBytes : 0;
    if (gmColumnStride != 1 || gmStride < KeyDim || gmStride - KeyDim > UINT32_MAX / sizeof(T)) {
        return false;
    }
    if constexpr (ubGap == 0) {
        if (gmStride == KeyDim) {
            const DataCopyExtParams dense{1, rows * rowBytes, 0, 0, 0};
            if constexpr (Load) {
                DataCopyPad(ub, gm, dense, {false, 0, 0, 0});
            } else {
                DataCopyPad(gm, ub, dense);
            }
            return true;
        }
    }
    const uint32_t gmGap = (gmStride - KeyDim) * sizeof(T);
    const DataCopyExtParams tiled{static_cast<uint16_t>(rows), rowBytes, Load ? gmGap : ubGap,
                                  Load ? ubGap : gmGap, 0};
    if constexpr (Load) {
        DataCopyPad(ub, gm, tiled, {false, 0, 0, 0});
    } else {
        DataCopyPad(gm, ub, tiled);
    }
    return true;
}

template <AscendC::HardEvent Event>
__aicore__ inline void IoFence(AscendC::TPipe &pipe)
{
    const auto id = pipe.AllocEventID<Event>();
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
    pipe.ReleaseEventID<Event>(id);
}

// Normal DMA pads each UB block to 32 B. A private GM tile converts between
// that DMA layout and the dense compute slot, without scalar or UB-to-UB copies.
template <bool Load, typename T>
__aicore__ inline void TransferStrided(AscendC::GlobalTensor<T> gm, AscendC::LocalTensor<T> ub,
                                      uint32_t count, uint64_t stride, GM_ADDR workspace,
                                      AscendC::LocalTensor<T> slots, AscendC::TPipe &pipe)
{
    using namespace AscendC;
    GlobalTensor<T> dense;
    dense.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(workspace));
    constexpr uint32_t slotPitch = CopyBlockBytes / sizeof(T);
    const bool batched = stride > 0 && stride - 1 <= UINT32_MAX / sizeof(T);
    for (uint32_t start = 0; start < count; start += StrideTileElements) {
        const uint32_t n = count - start < StrideTileElements ? count - start : StrideTileElements;
        DataCopyExtParams contiguous{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyExtParams packed{static_cast<uint16_t>(n), sizeof(T), 0, 0, 0};
        DataCopyExtParams spaced{static_cast<uint16_t>(batched ? n : 1), sizeof(T), 0, 0, 0};
        if constexpr (Load) {
            if (batched) {
                spaced.srcStride = (stride - 1) * sizeof(T);
                DataCopyPad(slots, gm[start * stride], spaced, {false, 0, 0, 0});
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    DataCopyPad(slots[i * slotPitch], gm[(start + i) * stride], spaced, {false, 0, 0, 0});
                }
            }
            IoFence<HardEvent::MTE2_MTE3>(pipe);
            DataCopyPad(dense, slots, packed);
            IoFence<HardEvent::MTE3_MTE2>(pipe);
            DataCopyPad(ub[start], dense, contiguous, {false, 0, 0, 0});
            IoFence<HardEvent::MTE2_MTE3>(pipe);
        } else {
            DataCopyPad(dense, ub[start], contiguous);
            IoFence<HardEvent::MTE3_MTE2>(pipe);
            DataCopyPad(slots, dense, packed, {false, 0, 0, 0});
            IoFence<HardEvent::MTE2_MTE3>(pipe);
            if (batched) {
                spaced.dstStride = (stride - 1) * sizeof(T);
                DataCopyPad(gm[start * stride], slots, spaced);
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    DataCopyPad(gm[(start + i) * stride], slots[i * slotPitch], spaced);
                }
            }
            IoFence<HardEvent::MTE3_MTE2>(pipe);
        }
    }
}
} // namespace KdaRecoverssm
