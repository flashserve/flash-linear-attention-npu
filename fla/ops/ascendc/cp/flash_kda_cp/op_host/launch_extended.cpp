// SPDX-License-Identifier: BSD-3-Clause
#include "acl/acl.h"
#include "../op_kernel/flash_kda_cp_tiling_key.h"
#include "../op_kernel/c3.h"
#include "../op_kernel/zigzag.h"
#include "../op_kernel/slice.h"
#include "launch_variant.h"
#include "variant_traits.h"

namespace FlashKdaCp {
template<int RouteId, bool Roots, unsigned Extended>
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

#ifdef FLA_CP_SEGMENTS
constexpr unsigned Family = 3;
bool LaunchSegments(uint64_t key, const ForwardArgs &a, uint8_t *bias, uint8_t *initial, uint8_t *final)
#elif defined(FLA_CP_PACKED)
constexpr unsigned Family = 3;
bool LaunchPacked(uint64_t key, const ForwardArgs &a, uint8_t *bias, uint8_t *initial, uint8_t *final)
#elif defined(FLA_CP_IO)
constexpr unsigned Family = 2;
bool LaunchIO(uint64_t key, const ForwardArgs &a, uint8_t *bias, uint8_t *initial, uint8_t *final)
#else
constexpr unsigned Family = 1;
bool LaunchExtended(uint64_t key, const ForwardArgs &a, uint8_t *bias, uint8_t *initial, uint8_t *final)
#endif
{
    return VisitVariant<Family>(key, [&](auto spec) {
        using V = decltype(spec);
#if defined(FLA_CP_PACKED)
        if constexpr (V::route != FLASH_KDA_CP_ZIGZAG_C1)
#elif defined(FLA_CP_SEGMENTS)
        if constexpr (V::route == FLASH_KDA_CP_ZIGZAG_C1)
#endif
        {
            Dispatch<V::route, V::roots, V::extended>(a, bias, initial, final);
        }
    });
}
} // namespace FlashKdaCp
