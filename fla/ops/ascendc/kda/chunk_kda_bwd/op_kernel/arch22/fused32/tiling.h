#pragma once
#include "contract.h"
#include "bwd_pipeline/layout.h"
namespace KDA::Arch22::Fused32 {
struct Tiling { Config config; Workspace workspace; uint32_t backward; uint32_t blocks; uint32_t outputMask; BackwardPipeline::Plan backwardPlan; };
}
