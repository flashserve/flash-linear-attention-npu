#pragma once
namespace KDA::Arch22::Fused32::BackwardPipeline {
// Diagnostic-only: 96 independent 32B stamps per chunk. PF owns 0..4/24..28,
// Dhu column j owns 8+3*j..10+3*j, rebuild role r owns 32+3*r..34+3*r.
struct TeamClock {
    uint64_t address,index;
    AscendC::LocalTensor<uint64_t> scratch;
    __aicore__ inline void Stamp(uint32_t phase) const {
#ifdef C32_TEAM_TIMING
        using namespace AscendC;
        if(address && GetSubBlockIdx()==0) {
            scratch.SetValue(0,uint64_t(GetSystemCycle()));
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            GlobalTensor<uint64_t> out;out.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(address));
            out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(out[index*384+phase*4],scratch,4);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
#endif
    }
    __aicore__ inline void operator()(uint32_t phase) const {Stamp(phase+13);}
};
}
