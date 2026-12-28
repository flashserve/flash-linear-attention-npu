// SPDX-License-Identifier: BSD-3-Clause
#include "acl/acl.h"
#include "../op_kernel/flash_kda_cp_tiling_key.h"
#include "../op_kernel/c3.h"
#include "../op_kernel/zigzag.h"
#include "../op_kernel/slice.h"
#include "launch_variant.h"

namespace FlashKdaCp {
template<int RouteId, bool Roots, bool Extended>
static void Dispatch(const ForwardArgs &a, uint8_t *bias, uint8_t *initial, uint8_t *final)
{
    static_assert(Extended);
    if constexpr (RouteId == FLASH_KDA_CP_SLICE) {
        KdaCpSlice<FLA_CP_GATE_VARIANT, Extended><<<a.primary, nullptr, a.stream>>>(
            a.ffts, a.arena, a.q, a.k, a.v, a.g, a.beta, a.aLog, a.out, a.meta,
            a.epoch, a.primary, a.extension, a.channelLevels, bias, initial, final);
    } else if constexpr (RouteId == FLASH_KDA_CP_ZIGZAG_C1) {
        KdaCpZigzagC1<FLA_CP_GATE_VARIANT, Extended><<<a.primary, nullptr, a.stream>>>(
            a.ffts, a.arena, a.q, a.k, a.v, a.g, a.beta, a.aLog, a.out, a.meta,
            a.epoch, a.primary, a.extension, a.channelLevels, bias, initial, final);
    } else {
        KdaCpZigzag<FLA_CP_GATE_VARIANT, Roots, Extended><<<a.primary, nullptr, a.stream>>>(
            a.ffts, a.arena, a.q, a.k, a.v, a.g, a.beta, a.aLog, a.out, a.meta,
            a.epoch, a.primary, a.extension, a.channelLevels, bias, initial, final);
    }
}

bool LaunchExtended(uint64_t key, const ForwardArgs &a, uint8_t *bias, uint8_t *initial, uint8_t *final)
{
    if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_SLICE, 0, 0, 0, 1)) {
        Dispatch<FLASH_KDA_CP_SLICE, false, true>(a, bias, initial, final);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_ZIGZAG_C1, 0, 0, 0, 1)) {
        Dispatch<FLASH_KDA_CP_ZIGZAG_C1, false, true>(a, bias, initial, final);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_ZIGZAG, 0, 1, 0, 1)) {
        Dispatch<FLASH_KDA_CP_ZIGZAG, true, true>(a, bias, initial, final);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_ZIGZAG, 0, 0, 0, 1)) {
        Dispatch<FLASH_KDA_CP_ZIGZAG, false, true>(a, bias, initial, final);
    } else {
        return false;
    }
    return true;
}
} // namespace FlashKdaCp
