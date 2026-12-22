// T01 host-side routing, balanced segmentation, and bounded wave workspace.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include "../op_kernel/chunk_fwd_h_cp_plan.h"

namespace chunk_fwd_h_t01 {
constexpr uint64_t kMaxWorkspace = 200000000;
constexpr uint32_t kMaxSegments = 32;
inline uint64_t Add(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) throw std::overflow_error("T01 addition");
    return a+b;
}
inline uint64_t Mul(uint64_t a, uint64_t b) {
    if (a && b > std::numeric_limits<uint64_t>::max()/a) throw std::overflow_error("T01 multiplication");
    return a*b;
}
inline uint64_t CeilDiv(uint64_t n, uint64_t d) {
    if (!d) throw std::invalid_argument("T01 zero divisor");
    return n/d + (n%d != 0);
}
inline uint64_t Align(uint64_t n) { return Mul(CeilDiv(n,512),512); }
inline bool UseCp(uint64_t logicalSequences, uint64_t valueHeads, uint32_t aic) {
    if (!aic || !logicalSequences || !valueHeads) throw std::invalid_argument("T01 empty platform/shape");
    return Mul(logicalSequences,valueHeads) <= aic/2;
}
inline uint32_t Blocks(uint64_t tasks, uint32_t aic) {
    if (!aic) throw std::invalid_argument("T01 missing AIC count");
    return tasks ? static_cast<uint32_t>(CeilDiv(tasks,CeilDiv(tasks,aic))) : 0;
}
struct Workspace {
    uint64_t summary=0, initial=0, right=0, meta=0, guard=0, total=0;
};
inline Workspace MakeWorkspace(uint32_t segments, uint32_t heads, uint32_t blocks) {
    if (!segments || segments>kMaxSegments || !heads || heads>8 || !blocks)
        throw std::invalid_argument("T01 workspace bounds");
    Workspace w;
    const auto summaryBytes=Align(Mul(Mul(segments-1,heads),128*256*4));
    const auto initialBytes=Align(Mul(Mul(segments-1,heads),128*128*4));
    const auto rightBytes=Align(Mul(blocks,2*64*128*2));
    w.initial=summaryBytes;
    w.right=Align(Add(w.initial,initialBytes));
    w.meta=Align(Add(w.right,rightBytes));
    w.guard=Align(Add(w.meta,4096));
    w.total=Align(Add(w.guard,16*1024*1024));
    if (w.total>kMaxWorkspace) throw std::length_error("T01 workspace exceeds 200M");
    return w;
}
struct WavePlan {
    uint32_t segments=1, heads=0, scanBlocks=0, prefixBlocks=0, replayBlocks=0;
    uint64_t bos=0, eos=0, chunkOffset=0, headBegin=0, chunks=0;
    std::array<uint64_t,kMaxSegments+1> boundary{};
    Workspace workspace;
};
inline double BalanceSegments(WavePlan &plan, uint32_t segments, uint32_t aic) {
    if (segments == 1) {
        plan.segments = 1;
        plan.boundary[0] = 0;
        plan.boundary[1] = plan.chunks;
        return static_cast<double>(plan.chunks);
    }
    const uint32_t groups = segments - 1;
    const uint32_t cores = std::min(aic, groups * plan.heads);
    double bestCost = std::numeric_limits<double>::max();
    for (uint32_t budget = 1; budget < 64; ++budget) {
        std::array<double,kMaxSegments> weight{};
        double totalWeight = 0;
        for (uint32_t segment = 0; segment < segments; ++segment) {
            const uint32_t summaryHeads = segment + 1 < segments ? CeilDiv(plan.heads,
                GDN::FwdHCpGroupCores(segment,groups,plan.heads,cores,false)) : 1;
            const uint32_t replayHeads = segment > 0 ? CeilDiv(plan.heads,
                GDN::FwdHCpGroupCores(segment-1,groups,plan.heads,cores,true)) : 1;
            const double summaryCapacity = static_cast<double>(budget) /
                (summaryHeads * (segment == 0 ? 1 : 2));
            const double replayCapacity = static_cast<double>(64-budget) / replayHeads;
            weight[segment] = segment == 0 ? summaryCapacity : segment + 1 == segments ?
                replayCapacity : std::min(summaryCapacity,replayCapacity);
            totalWeight += weight[segment];
        }
        std::array<uint64_t,kMaxSegments> length{};
        uint64_t assigned = 0;
        for (uint32_t segment = 0; segment < segments; ++segment) {
            length[segment] = std::max<uint64_t>(1,static_cast<uint64_t>(
                plan.chunks * weight[segment] / totalWeight));
            assigned += length[segment];
        }
        if (assigned > plan.chunks) continue;
        for (uint64_t remaining = assigned; remaining < plan.chunks; ++remaining)
            ++length[(remaining-assigned)%segments];
        uint64_t summaryCost = 0, replayCost = 0;
        bool valid = true;
        for (uint32_t segment = 0; segment < segments; ++segment) {
            if (length[segment] < 8) valid = false;
            if (segment + 1 < segments) summaryCost = std::max(summaryCost,
                length[segment] * CeilDiv(plan.heads,
                    GDN::FwdHCpGroupCores(segment,groups,plan.heads,cores,false)) *
                    (segment == 0 ? 1 : 2));
            if (segment > 0) replayCost = std::max(replayCost,
                length[segment] * CeilDiv(plan.heads,
                    GDN::FwdHCpGroupCores(segment-1,groups,plan.heads,cores,true)));
        }
        const double prefixRounds = CeilDiv(plan.heads*4,aic);
        const double cost = summaryCost + replayCost + 2.5 * prefixRounds * (segments-2) + 4.0;
        if (valid && cost < bestCost) {
            bestCost = cost;
            plan.segments = segments;
            plan.boundary[0] = 0;
            for (uint32_t segment = 0; segment < segments; ++segment)
                plan.boundary[segment+1] = plan.boundary[segment]+length[segment];
        }
    }
    return bestCost;
}
// Segment overrides are for offline S comparisons, never an accuracy fallback.
inline WavePlan PlanWave(uint64_t bos, uint64_t eos, uint64_t chunkOffset,
                         uint64_t headBegin, uint64_t valueHeads, uint32_t aic,
                         uint32_t forcedSegments=0, bool stateFp32=true) {
    if (eos<=bos || headBegin>=valueHeads || !aic)
        throw std::invalid_argument("T01 invalid sequence/head/platform");
    WavePlan p;
    p.bos=bos; p.eos=eos; p.chunkOffset=chunkOffset; p.headBegin=headBegin;
    p.chunks=CeilDiv(eos-bos,64);
    p.heads=static_cast<uint32_t>(std::min<uint64_t>(8,valueHeads-headBegin));
    const uint32_t maxSegments=static_cast<uint32_t>(std::min<uint64_t>(
        {kMaxSegments,p.chunks/8,aic/CeilDiv(p.heads,2)+1}));
    double bestCost=BalanceSegments(p,1,aic);
    if (!stateFp32) {
        if (forcedSegments>1) throw std::invalid_argument("BF16 state requires CP S=1 to preserve per-chunk rounding");
    } else if (forcedSegments) {
        if (forcedSegments>std::max<uint32_t>(1,maxSegments))
            throw std::invalid_argument("T01 invalid forced segments");
        BalanceSegments(p,forcedSegments,aic);
    } else for (uint32_t segments=2;segments<=maxSegments;++segments) {
        WavePlan candidate=p;
        const double cost=BalanceSegments(candidate,segments,aic);
        if (cost<bestCost) { p=candidate; bestCost=cost; }
    }
    p.scanBlocks=p.segments>1 ? std::min(aic,(p.segments-1)*p.heads) : 0;
    p.prefixBlocks=p.segments>1 ? Blocks(Mul(p.heads,4),aic) : 0;
    p.replayBlocks=p.segments>1 ? p.scanBlocks : Blocks(p.heads,aic);
    p.workspace=MakeWorkspace(p.segments,p.heads,std::max({p.scanBlocks,p.prefixBlocks,p.replayBlocks}));
    return p;
}
} // namespace chunk_fwd_h_t01
