#pragma once

namespace KdaForward::Chunk32
{
// After drain, reuse two fixed-phase channels for a block-local rendezvous.
// Both AIVs must finish before Cube releases either to reuse the next layout.
__aicore__ inline void FinishTask()
{
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C310_CUBE__)
    AscendC::CrossCoreWaitFlag<cv_sync_mode, PIPE_MTE1>(MTE3toMTE1_UBRelease);
    AscendC::CrossCoreWaitFlag<cv_sync_mode, PIPE_MTE1>(MTE3toMTE1_UBRelease + peer_vector_flag_offset);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_FIX>(FIXtoMTE3_UBReady);
    AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_FIX>(FIXtoMTE3_UBReady + peer_vector_flag_offset);
#elif defined(__DAV_C310_VEC__)
    AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_MTE3>(MTE3toMTE1_UBRelease);
    AscendC::CrossCoreWaitFlag<cv_sync_mode, PIPE_MTE3>(FIXtoMTE3_UBReady);
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
}

class ScheduleKernel : public ::Kernel<bfloat16_t>
{
protected:
    template <pipe_t pipe, uint32_t event> __aicore__ inline void Wait()
    {
        uint32_t flag = event;
        if constexpr (event == MTE3toMTE1_L1Ready || event == VtoFIX_UBRelease || event == MTE3toFIX_UBRelease ||
                      event == FIXtoV_UBReady || event == MTE1toMTE3_L1Release)
        {
            flag += (syncCV.flagCount[event]++ / sync_phase_period) & 1U;
        }
        AscendC::CrossCoreWaitFlag<cv_sync_mode, pipe>(flag);
#if defined(__DAV_C310_CUBE__)
        // Cube consumes the matching signal from each AIV.
        AscendC::CrossCoreWaitFlag<cv_sync_mode, pipe>(flag + peer_vector_flag_offset);
#endif
    }
};
} // namespace KdaForward::Chunk32
