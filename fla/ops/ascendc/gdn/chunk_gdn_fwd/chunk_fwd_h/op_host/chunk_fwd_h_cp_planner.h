// T01 host-side routing, balanced segmentation, and bounded wave workspace.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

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
// Segment overrides are for offline S comparisons, never an accuracy fallback.
inline WavePlan PlanWave(uint64_t bos, uint64_t eos, uint64_t chunkOffset,
                         uint64_t headBegin, uint64_t valueHeads, uint32_t aic,
                         uint32_t forcedSegments=0) {
    if (eos<=bos || headBegin>=valueHeads || !aic)
        throw std::invalid_argument("T01 invalid sequence/head/platform");
    WavePlan p;
    p.bos=bos; p.eos=eos; p.chunkOffset=chunkOffset; p.headBegin=headBegin;
    p.chunks=CeilDiv(eos-bos,64);
    p.heads=static_cast<uint32_t>(std::min<uint64_t>(8,valueHeads-headBegin));
    if (forcedSegments) {
        if (forcedSegments>kMaxSegments || forcedSegments>p.chunks)
            throw std::invalid_argument("T01 invalid forced segments");
        p.segments=forcedSegments;
    } else {
        const auto byLength=std::max<uint64_t>(1,p.chunks/8);
        const auto byCores=std::max<uint64_t>(1,aic/p.heads);
        p.segments=static_cast<uint32_t>(std::min<uint64_t>({kMaxSegments,byLength,byCores}));
    }
    for (uint32_t j=0;j<=p.segments;++j) {
        // floor(j*C/S) without overflowing j*C.
        p.boundary[j]=Add(Mul(p.chunks/p.segments,j),Mul(p.chunks%p.segments,j)/p.segments);
    }
    p.scanBlocks=Blocks(Mul(Mul(p.segments-1,p.heads),8),aic);
    p.prefixBlocks=p.segments>1 ? Blocks(Mul(p.heads,4),aic) : 0;
    p.replayBlocks=Blocks(Mul(p.segments,p.heads),aic);
    p.workspace=MakeWorkspace(p.segments,p.heads,std::max({p.scanBlocks,p.prefixBlocks,p.replayBlocks}));
    return p;
}
} // namespace chunk_fwd_h_t01
