#ifndef GDN_BWD_FINALIZE_A2_CONVERT_H
#define GDN_BWD_FINALIZE_A2_CONVERT_H

#include <type_traits>
#include "kernel_operator.h"

namespace GDN {
template <class To, class From>
__aicore__ inline void A2FinalizeConvert(AscendC::LocalTensor<To> dst, AscendC::LocalTensor<From> src,
                                        AscendC::RoundMode mode, uint32_t elements)
{
    if constexpr (std::is_same_v<To, From>) {
        if (dst.GetPhyAddr() != src.GetPhyAddr()) {
            AscendC::DataCopy(dst, src, elements);
        }
    } else {
        AscendC::Cast(dst, src, mode, elements);
    }
}
} // namespace GDN

#endif
