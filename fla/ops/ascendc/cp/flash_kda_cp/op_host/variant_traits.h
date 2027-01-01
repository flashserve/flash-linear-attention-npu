// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "op_api/flash_kda_cp.h"
#include "../op_kernel/flash_kda_cp_tiling_key.h"

namespace FlashKdaCp {
template<int Route, bool Assisted, bool MultiRoot, bool Ragged, unsigned Extended>
struct Variant {
    static constexpr int route = Route;
    static constexpr bool assisted = Assisted;
    static constexpr bool roots = MultiRoot;
    static constexpr bool ragged = Ragged;
    static constexpr unsigned extended = Extended;
    static constexpr bool directed = Route == FLASH_KDA_CP_SLICE || Route == FLASH_KDA_CP_ZIGZAG ||
                                     Route == FLASH_KDA_CP_ZIGZAG_C1;
    static_assert(!directed || (!assisted && !ragged));
    static_assert(!extended || directed);
    static_assert(!roots || Route == FLASH_KDA_CP_SCAN || Route == FLASH_KDA_CP_ZIGZAG);
    static_assert(!ragged || Route == FLASH_KDA_CP_PAIRED || Route == FLASH_KDA_CP_COLUMNS);
};

inline bool LegalVariant(unsigned route, unsigned aux, unsigned mr, unsigned ragged, unsigned ext)
{
#define KDA_ROW(R, A, M, G, E) if (route == FLASH_KDA_CP_##R && aux == A && mr == M && ragged == G && ext == E) return true;
#define KDA_BASE(R, A, M, G) KDA_ROW(R, A, M, G, 0)
#define KDA_EXT(R, A, M, G) KDA_ROW(R, A, M, G, 1)
#define KDA_IO(R, A, M, G) KDA_ROW(R, A, M, G, 2)
#define KDA_SEG(R, A, M, G) KDA_ROW(R, A, M, G, 3)
#include "variants.def"
#undef KDA_SEG
#undef KDA_IO
#undef KDA_EXT
#undef KDA_BASE
#undef KDA_ROW
    return false;
}

// A host-only visitor. Each instantiation references exactly one translation-unit family.
template<unsigned Extended, typename Visitor>
inline bool VisitVariant(uint64_t key, Visitor visit)
{
#define KDA_ROW(R, A, M, G, E) \
    if constexpr (Extended == E) { \
        if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_##R, A, M, G, E)) { \
            visit(Variant<FLASH_KDA_CP_##R, A, M, G, E>{}); \
            return true; \
        } \
    }
#define KDA_BASE(R, A, M, G) KDA_ROW(R, A, M, G, 0)
#define KDA_EXT(R, A, M, G) KDA_ROW(R, A, M, G, 1)
#define KDA_IO(R, A, M, G) KDA_ROW(R, A, M, G, 2)
#define KDA_SEG(R, A, M, G) KDA_ROW(R, A, M, G, 3)
#include "variants.def"
#undef KDA_SEG
#undef KDA_IO
#undef KDA_EXT
#undef KDA_BASE
#undef KDA_ROW
    return false;
}
} // namespace FlashKdaCp
