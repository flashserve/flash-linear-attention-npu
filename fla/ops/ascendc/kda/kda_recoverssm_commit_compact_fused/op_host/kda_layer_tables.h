#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <limits>

namespace KdaRecoverssm
{
enum InputIndex : size_t {
    StateRefInput,
    CorrectionRefInput,
    ConvRefInput,
    KeyInput,
    DecayInput,
    StateIndicesInput,
    CommitLensInput,
    FinalIndicesInput,
    StateLensInput,
    BoundaryCommitInput,
    BoundaryIndicesInput,
    BoundaryLensInput,
    InputCount
};

// Internal overlap exists iff a nonzero bounded difference of indices has
// zero strided offset. The common ordered-stride case needs only a rank sort.
struct WriteAxis {
    int64_t stride;
    int64_t limit;
};

constexpr size_t MaxPageRank = 4;
using WriteAxes = std::array<WriteAxis, MaxPageRank>;
using WideOffset = __int128_t;

inline int64_t StrideGcd(int64_t left, int64_t right)
{
    while (right != 0) {
        const int64_t remainder = left % right;
        left = right;
        right = remainder;
    }
    return left;
}

inline WideOffset CeilDiv(WideOffset a, int64_t positive)
{
    return a / positive + (a % positive > 0);
}

// Inverse of a mod m for coprime positive a and m, including m == 1.
inline WideOffset InverseMod(int64_t a, int64_t m)
{
    WideOffset x = 1;
    WideOffset y = 0;
    while (m != 0) {
        const int64_t q = a / m;
        const int64_t r = a % m;
        a = m;
        m = r;
        const WideOffset next = x - q * y;
        x = y;
        y = next;
    }
    return x;
}

inline bool HasOffsetDifference(const WriteAxes &axes, size_t rank, WideOffset target, bool nonzero)
{
    const WriteAxis axis = axes[rank - 1];
    if (rank == 1) {
        return target % axis.stride == 0 && target >= -WideOffset(axis.limit) * axis.stride &&
               target <= WideOffset(axis.limit) * axis.stride && (nonzero || target != 0);
    }
    WideOffset span = 0;
    int64_t pitchGcd = 0;
    for (size_t i = 0; i + 1 < rank; ++i) {
        span += WideOffset(axes[i].limit) * axes[i].stride;
        pitchGcd = StrideGcd(pitchGcd, axes[i].stride);
    }
    const int64_t divisor = StrideGcd(axis.stride, pitchGcd);
    if (target % divisor != 0) {
        return false;
    }
    // Only visit differences whose residual fits the other axes and is a
    // multiple of their gcd. For rank two this solves the pair directly.
    const int64_t period = pitchGcd / divisor;
    const WideOffset low = std::max(-WideOffset(axis.limit), CeilDiv(target - span, axis.stride));
    const WideOffset high = std::min(WideOffset(axis.limit), -CeilDiv(-target - span, axis.stride));
    const WideOffset residue = (target / divisor % period) * InverseMod(axis.stride / divisor, period) % period;
    for (WideOffset d = residue + CeilDiv(low - residue, period) * period; d <= high; d += period) {
        if (HasOffsetDifference(axes, rank - 1, target - d * axis.stride, nonzero || d != 0)) {
            return true;
        }
    }
    return false;
}

template <typename Shape, typename Strides>
bool HasWriteOverlap(const Shape &shape, const Strides &strides)
{
    WriteAxes axes{};
    size_t rank = 0;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) > 1) {
            if (strides[i] == 0) {
                return true;
            }
            axes[rank++] = {strides[i], shape.GetDim(i) - 1};
        }
    }
    std::sort(axes.begin(), axes.begin() + rank, [](WriteAxis a, WriteAxis b) {
        return a.stride < b.stride;
    });
    WideOffset span = 0;
    size_t ambiguous = 0;
    for (size_t i = 0; i < rank; ++i) {
        if (axes[i].stride <= span) {
            ambiguous = i + 1;
        }
        span += WideOffset(axes[i].limit) * axes[i].stride;
    }
    return ambiguous != 0 && HasOffsetDifference(axes, ambiguous, 0, false);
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
