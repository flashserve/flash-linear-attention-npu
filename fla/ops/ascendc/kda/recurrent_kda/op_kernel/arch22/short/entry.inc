/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

    template <int32_t ShortTokens>
    __aicore__ inline void ShortHeadTasks(uint64_t batchIdx, int64_t seq0, int64_t seq1,
                                          uint64_t head, uint64_t stateSlot)
    {
        ProcessHeadTasks<ShortTokens>(batchIdx, seq0, seq1, head, stateSlot);
    }
