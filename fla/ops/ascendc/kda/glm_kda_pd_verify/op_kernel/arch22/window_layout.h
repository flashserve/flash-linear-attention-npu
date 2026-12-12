#pragma once
#include <stdint.h>
namespace glm_pd {
constexpr uint32_t Window = 6;
constexpr uint32_t Width = 128;
constexpr uint32_t BasisRows = 4 * Window;
constexpr uint32_t CoeffWidth = 16;
constexpr uint32_t BasisBytes = BasisRows * Width * sizeof(uint16_t);
constexpr uint32_t ProductBytes = BasisRows * Width * sizeof(float);
constexpr uint32_t WindowBytes = BasisBytes + ProductBytes + Window * CoeffWidth * sizeof(float);
constexpr uint32_t MaxLocalCoeffSlots = 128;
constexpr uint32_t WavesPerGroup = 8;
constexpr uint32_t WindowPipelineDepth = 3;
} // namespace glm_pd
