/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file recurrent_gdn2_tiling.h
 * \brief Host tiling entry for `recurrent_gdn2`.
 */
#ifndef __OP_HOST_RECURRENT_GDN2_TILING_H__
#define __OP_HOST_RECURRENT_GDN2_TILING_H__

#include <cstdint>

#include <tiling/tiling_api.h>
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "../op_kernel/recurrent_gdn2_tiling_data.h"

namespace optiling {
using namespace RecurrentGdn2;

struct RecurrentGdn2CompileInfo {
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
    bool isA5{false};
};

class RecurrentGdn2Tiling : public Ops::Transformer::OpTiling::TilingBaseClass {
public:
    explicit RecurrentGdn2Tiling(gert::TilingContext *context)
        : Ops::Transformer::OpTiling::TilingBaseClass(context)
    {
        InitCompileInfo();
    }
    ~RecurrentGdn2Tiling() override = default;

protected:
    bool IsCapable() override { return true; }
    ge::graphStatus GetPlatformInfo() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override { return tilingKey_; }
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    void InitCompileInfo();
    ge::graphStatus CheckContext();
    ge::graphStatus CheckDtypes();
    ge::graphStatus ReadAttrs();
    ge::graphStatus AnalyzeShapes();
    ge::graphStatus AnalyzeStrides();
    ge::graphStatus CheckOptionalInputs();
    ge::graphStatus ComputeUb();
    ge::graphStatus Validate() const;

    RecurrentGdn2CompileInfo compileInfo_;
    RecurrentGdn2TilingData tilingData_{};
    uint64_t tilingKey_ = 0;
};

} // namespace optiling

#endif // __OP_HOST_RECURRENT_GDN2_TILING_H__
