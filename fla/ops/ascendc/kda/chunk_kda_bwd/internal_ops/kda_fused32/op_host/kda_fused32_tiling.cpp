// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#include "../op_kernel/kda_fused32_tiling_key.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "op_common/log/log.h"
#include "../op_kernel/contract.h"

namespace optiling {
using namespace KDA::Arch22::Fused32;
static ge::graphStatus TilingKdaFused32(gert::TilingContext *ctx) {
    auto fail = [&](const char *param, const char *reason) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaFused32", param, reason);
        return ge::GRAPH_FAILED;
    };
    auto attrs = ctx->GetAttrs();
    if (!attrs) return fail("attrs", "missing attributes");
    auto dims = attrs->GetListInt(0);
    auto scale = attrs->GetFloat(1), eps = attrs->GetFloat(2), lower = attrs->GetFloat(3);
    auto outputMask = attrs->GetInt(4);
    if (!dims || dims->GetSize() != 18 || !scale || !eps || !lower || !outputMask)
        return fail("config", "expected 18 integer fields, 3 scalar attributes, and output_mask");
    Tiling t{};
    auto d = dims->GetData();
    uint32_t fields[15];
    for (size_t i = 0; i < 15; ++i) {
        if (d[i] < 0 || uint64_t(d[i]) > std::numeric_limits<uint32_t>::max())
            return fail("config", "field exceeds uint32 range");
        fields[i] = uint32_t(d[i]);
    }
    std::memcpy(&t.config, fields, sizeof(fields));
    auto &c = t.config;
    c.scale = *scale; c.epsilon = *eps; c.lowerBound = *lower;
    if (d[15] < 0 || d[15] > 1 || d[16] < 0 || d[16] > 1 || d[17] < 0 || d[17] > 1)
        return fail("layout flags", "must be boolean");
    c.gateTimeMajor = uint32_t(d[15]);
    c.betaTimeMajor = uint32_t(d[16]);
    c.deviceCuMode = uint32_t(d[17]);
    if (!c.batch || !c.heads || !c.tokens || !c.sequences || !c.chunks ||
        !((c.keys == c.values && (c.keys == 60 || c.keys == 64 || c.keys == 100 || c.keys == 128 || c.keys == 256)) ||
          (c.keys == 64 && c.values == 32)))
        return fail("dimensions", "outside C32 general domain");
    if (c.packed > 1 || c.timeMajor > 1 || c.stateVFirst > 1 || c.normalize > 1 ||
        c.betaMode > 2 || c.gateMode > 2 || c.useExp2 > 1 || c.recompute > 1)
        return fail("flags", "invalid internal flags");
    if (!std::isfinite(c.scale) || !std::isfinite(c.epsilon) || c.epsilon <= 0 ||
        (c.gateMode == 2 && (!std::isfinite(c.lowerBound) || c.lowerBound < -5 || c.lowerBound >= 0)))
        return fail("scalars", "invalid scale, epsilon or safe-gate bound");
    if (*outputMask < 0 || *outputMask > 0xff) return fail("output_mask", "invalid output mask");

    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    if (ub < 185600) return fail("UB", "C32 backward pipeline requires at least 185600 bytes");
    if (!BackwardPipeline::MakePlan(c, t.backwardPlan))
        return fail("workspace", "C32 backward plan overflow");

    t.blocks = std::min(c.heads, std::max(uint32_t(platform.GetCoreNumAic()), 1U));
    t.outputMask = uint32_t(*outputMask);
    const uint64_t system = platform.GetLibApiWorkSpaceSize();
    if (t.backwardPlan.bytes > (std::numeric_limits<uint64_t>::max() - system) / t.blocks)
        return fail("workspace", "total workspace overflow");
    if (ctx->GetRawTilingData()->GetCapacity() < sizeof(t))
        return fail("tiling", "insufficient tiling capacity");
    std::memcpy(ctx->GetRawTilingData()->GetData(), &t, sizeof(t));
    ctx->GetRawTilingData()->SetDataSize(sizeof(t));
    ctx->SetBlockDim(t.blocks);
    ctx->SetTilingKey(GET_TPL_TILING_KEY(c.recompute ? 4U : 2U));
    ctx->GetWorkspaceSizes(1)[0] = system + t.backwardPlan.bytes * t.blocks;
    return ge::GRAPH_SUCCESS;
}
struct KdaFused32CompileInfo {};
static ge::graphStatus ParseKdaFused32(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(KdaFused32).Tiling(TilingKdaFused32).TilingParse<KdaFused32CompileInfo>(ParseKdaFused32);
}
