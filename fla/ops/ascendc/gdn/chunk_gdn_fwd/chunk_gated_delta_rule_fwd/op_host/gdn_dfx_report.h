/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_DFX_REPORT_H
#define CHUNK_GATED_DELTA_RULE_FWD_DFX_REPORT_H

#include "op_common/log/log.h"

#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

// Preserve the legacy guard's formatted reason, but report it through the
// structured parameter-error channel. The stage identifies the failing helper;
// the formatted reason carries the parameter, actual value and expectation.
inline void GdnReportInvalidArgument(const char *entity, const char *stage, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    va_list measured;
    va_copy(measured, args);
    const int length = std::vsnprintf(nullptr, 0, format, measured);
    va_end(measured);
    if (length < 0) {
        va_end(args);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(entity, stage, "failed to format the rejection reason");
        return;
    }
    std::vector<char> reason(static_cast<size_t>(length) + 1U, '\0');
    std::vsnprintf(reason.data(), reason.size(), format, args);
    va_end(args);
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(entity, stage, reason.data());
}

#define GDN_OP_NAME "ChunkGatedDeltaRuleFwd"

#define GDN_CHECK_COND(condition, returnValue, ...)                                                        \
    do {                                                                                                   \
        if (!(condition)) {                                                                                \
            GdnReportInvalidArgument(GDN_OP_NAME, __func__, __VA_ARGS__);                                  \
            return returnValue;                                                                            \
        }                                                                                                  \
    } while (0)

#define GDN_CHECK_RET(condition, returnValue)                                                              \
    do {                                                                                                   \
        if (!(condition)) {                                                                                \
            GdnReportInvalidArgument(GDN_OP_NAME, __func__,                                               \
                "condition [%s] failed; expected it to be true", #condition);                              \
            return returnValue;                                                                            \
        }                                                                                                  \
    } while (0)

#define GDN_OP_LOGE(entity, ...) GdnReportInvalidArgument(entity, __func__, __VA_ARGS__)

#endif // CHUNK_GATED_DELTA_RULE_FWD_DFX_REPORT_H
