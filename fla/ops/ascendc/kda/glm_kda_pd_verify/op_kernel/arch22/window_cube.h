#pragma once
#include "window_layout.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "../glm_kda_pd_verify_tiling_data.h"

namespace glm_pd {
class WindowCube {
    using Arch = Catlass::Arch::AtlasA2;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using Policy = Catlass::Gemm::MmadPingpong<Arch, true, false, 1, false, 2, 2, 2, 2>;
    using TileL1 = tla::Shape<tla::_32, tla::_128, tla::_128>;
    using TileL0 = tla::Shape<tla::_32, tla::_128, tla::_128>;
    using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, Row, bfloat16_t, Col, float, Row>;
    using Block = Catlass::Gemm::Block::BlockMmadTla<Policy, TileL1, TileL0, bfloat16_t, bfloat16_t, float, void, Copy>;

public:
    CATLASS_DEVICE void Init(GM_ADDR statePtr, GM_ADDR startsPtr, GM_ADDR pagesPtr, GM_ADDR workspace,
                             GlmKdaPdVerifyTiling config)
    {
        state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(statePtr));
        starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(startsPtr));
        pages.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(pagesPtr));
        ws = workspace;
        d = config;
    }
    CATLASS_DEVICE void Process()
    {
        const uint32_t tasks = d.batch * d.heads, groups = (tasks - 1) / d.groupTasks + 1;
        for (uint32_t round = 0; round <= groups; ++round) {
            if (round > 0) {
                uint32_t begin = (round - 1) * d.groupTasks;
                Project(begin, begin + (d.groupTasks < tasks - begin ? d.groupTasks : tasks - begin));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<false>();
        }
    }

private:
    CATLASS_DEVICE void Project(uint32_t beginTask, uint32_t endTask)
    {
        Block mm(resource);
        for (uint32_t task = beginTask + AscendC::GetBlockIdx(); task < endTask; task += AscendC::GetBlockNum()) {
            const uint32_t req = task / d.heads, head = task % d.heads;
            const int32_t len = starts.GetValue(req + 1) - starts.GetValue(req), page = pages.GetValue(req);
            if (len <= 0 || len > Window || page <= 0 || uint32_t(page) >= d.slots)
                continue;
            const uint32_t rows = 4 * len;
            auto base = ws + uint64_t(task % d.windowSlots) * d.windowStride;
            AscendC::GlobalTensor<bfloat16_t> a;
            AscendC::GlobalTensor<float> c;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(base));
            c.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(base + BasisBytes));
            auto layoutA = tla::MakeLayout(tla::MakeShape(rows, Width), tla::MakeStride(int64_t(Width), tla::Int<1>{}));
            auto layoutB =
                tla::MakeLayout(tla::MakeShape(Width, Width), tla::MakeStride(tla::Int<1>{}, int64_t(Width)));
            auto ta = tla::MakeTensor(a, layoutA, Catlass::Arch::PositionGM{});
            auto tb = tla::MakeTensor(state[uint64_t(page) * d.statePageStride + uint64_t(head) * d.stateHeadStride],
                                      layoutB, Catlass::Arch::PositionGM{});
            auto tc = tla::MakeTensor(c, layoutA, Catlass::Arch::PositionGM{});
            mm(ta, tb, tc, Catlass::GemmCoord(rows, Width, Width));
        }
    }

private:
    Catlass::Arch::Resource<Arch> resource;
    AscendC::GlobalTensor<bfloat16_t> state;
    AscendC::GlobalTensor<int32_t> starts, pages;
    GM_ADDR ws;
    GlmKdaPdVerifyTiling d;
};
} // namespace glm_pd
