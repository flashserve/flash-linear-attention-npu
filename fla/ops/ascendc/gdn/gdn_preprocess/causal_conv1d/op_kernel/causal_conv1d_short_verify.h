#pragma once
#include "kernel_operator.h"
#include "causal_conv1d_tiling_data.h"

namespace NsCausalConv1d {
using namespace AscendC;

// GLM's four-tap speculative update reads three historical rows, appends the
// projected tokens, and keeps the last two historical rows before those tokens.
class ShortVerifyConv {
public:
    __aicore__ inline static bool Supports(const CausalConv1dTilingData &d, GM_ADDR startsPtr)
    {
        if (d.maxQueryLen != 6 || d.inputMode != 0 || d.width != 4 || d.stateLen != 8 || d.dim != 3*64*128 ||
            d.batch < 1 || d.batch > 50 || d.hasBias || !d.activationMode || d.headNum ||
            !d.hasNumAcceptedTokens || !d.hasCacheIndices || !d.hasNullBlock || d.nullBlockId != 0 ||
            d.queryStartLocDtype != 1 || d.cacheIndicesDtype != 1 || d.numAcceptedTokensDtype != 1 ||
            d.convStateStride1 != d.dim || d.numCacheLines <= 0) return false;
        GlobalTensor<int32_t> starts;
        starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(startsPtr));
        int32_t prev=starts.GetValue(0);
        if (prev!=0) return false;
        for (int32_t b=0;b<d.batch;++b) {
            const int32_t next=starts.GetValue(b+1);
            if (next<prev || next-prev>6 || next>d.cuSeqlen) return false;
            prev=next;
        }
        return true;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w, GM_ADDR hist, GM_ADDR startsPtr, GM_ADDR pagesPtr,
                                GM_ADDR acceptedPtr, GM_ADDR y, const CausalConv1dTilingData &d)
    {
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        taps.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w));
        history.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(hist));
        starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(startsPtr));
        pages.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(pagesPtr));
        accepted.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(acceptedPtr));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
        batch=d.batch; slots=d.numCacheLines; pageStride=d.convStateStride0; pad=d.padSlotId;
        pipe.InitBuffer(memory,(25*sizeof(float)+19*sizeof(bfloat16_t))*Tile);
    }

    __aicore__ inline void Process()
    {
        auto rows=memory.Get<float>(), weights=rows[9*Tile], acc=weights[4*Tile], activated=acc[6*Tile];
        auto packed=activated[6*Tile].template ReinterpretCast<bfloat16_t>();
        auto packedWeights=packed[9*Tile], result=packedWeights[4*Tile];
        for (uint32_t task=GetBlockIdx();task<batch*Panels;task+=GetBlockNum()) {
            const uint32_t request=task/Panels, channel=(task%Panels)*Tile;
            const int32_t first=starts.GetValue(request), len=starts.GetValue(request+1)-first;
            const int32_t page=pages.GetValue(request);
            if (len<=0 || page<=0 || page==pad || uint32_t(page)>=slots) continue;
            int32_t off=accepted.GetValue(request)-1;
            off=off<0 ? 0 : (off>5 ? 5 : off);
            const uint64_t origin=uint64_t(page)*pageStride+channel;
            const uint64_t token=uint64_t(first)*Channels+channel;
            // CopyIn. Each strided DMA gathers the same channel panel from multiple rows.
            DataCopy(packed,history[origin+uint64_t(off)*Channels],Gather(3));
            DataCopy(packed[3*Tile],input[token],Gather(len));
            DataCopy(packedWeights,taps[channel],Gather(4));
            PipeBarrier<PIPE_ALL>();
            // Compute every four-tap window using FP32 accumulation and a single SiLU.
            Cast(rows,packed,RoundMode::CAST_NONE,(3+len)*Tile);
            Cast(weights,packedWeights,RoundMode::CAST_NONE,4*Tile);
            for (int32_t t=0;t<len;++t) {
                auto value=acc[t*Tile];
                Mul(value,rows[t*Tile],weights,Tile);
                for (int tap=1;tap<4;++tap) MulAddDst(value,rows[(t+tap)*Tile],weights[tap*Tile],Tile);
            }
            Silu(activated,acc,len*Tile);
            Cast(result,activated,RoundMode::CAST_RINT,len*Tile);
            PipeBarrier<PIPE_ALL>();
            // CopyOut. Reuse the captured input rows for the speculative history write.
            DataCopy(history[origin],packed[Tile],Scatter(len+2));
            DataCopy(output[token],result,Scatter(len));
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    static constexpr uint32_t Channels=3*64*128;
    static constexpr uint32_t Tile=1024, Panels=Channels/Tile;
    __aicore__ inline static DataCopyParams Gather(uint16_t count)
    {
        return {count,Tile/16,(Channels-Tile)/16,0};
    }
    __aicore__ inline static DataCopyParams Scatter(uint16_t count)
    {
        return {count,Tile/16,0,(Channels-Tile)/16};
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    GlobalTensor<bfloat16_t> input,taps,history,output;
    GlobalTensor<int32_t> starts,pages,accepted;
    uint32_t batch,slots;
    int64_t pageStride,pad;
};
}
