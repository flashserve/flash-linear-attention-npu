#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <limits>

namespace KdaRecoverssm
{
enum InputIndex : size_t {
    StateRefInput = 7,
    CorrectionRefInput,
    ConvRefInput,
    KeyInput,
    GateInput,
    StateIndicesInput
};

constexpr bool ValidConvExtent(int64_t value)
{
    return value > 0 && value <= std::numeric_limits<int32_t>::max();
}

inline std::string ConvExtentError(int64_t value)
{
    return "Expected a dimension in [1, 2147483647], got " + std::to_string(value);
}

struct LayerTable {
    const char *name;
    int64_t width;
};
constexpr LayerTable LayerTables[] = {{"stateBases", 5},      {"correctionBases", 0},  {"correctionBlockStrides", 4},
                                      {"convBases", 0},       {"convBlockStrides", 0}, {"convChannelStrides", 0},
                                      {"convTokenStrides", 0}};

template <typename Shape> bool MatchesLayerTable(const Shape &shape, int64_t layers, const LayerTable &table)
{
    const auto rank = shape.GetDimNum();
    return (rank == 1 || (rank == 2 && table.width && shape.GetDim(1) == table.width)) && shape.GetDim(0) == layers;
}

inline std::string LayerTableShape(int64_t layers, const LayerTable &table)
{
    const std::string rows = "[" + std::to_string(layers);
    return rows + "]" + (table.width ? " or " + rows + "," + std::to_string(table.width) + "]" : "");
}

template <typename Shape> std::string ActualShape(const Shape &shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i) {
            result += ",";
        }
        result += std::to_string(shape.GetDim(i));
    }
    return result + "]";
}
} // namespace KdaRecoverssm
