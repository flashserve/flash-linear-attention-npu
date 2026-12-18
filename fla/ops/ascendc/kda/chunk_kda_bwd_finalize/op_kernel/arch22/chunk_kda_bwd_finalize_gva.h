#ifndef KDA_FINALIZE_GVA_H
#define KDA_FINALIZE_GVA_H
#include "chunk_kda_bwd_finalize.h"

namespace KDA::Arch22 {
// Resource lifetime is one completed group; prior stage UB readers have retired.
class GvaGroupWriter {
public:
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR qr, GM_ADDR kr,
        GM_ADDR dq, GM_ADDR dk, GM_ADDR workspace, const GvaTilingData &g, uint32_t core, const ChunkInfo &chunk, int64_t hk)
    {
        tiling_ = &g;
        chunk_ = chunk;
        hk_ = hk;
        pipe.InitBuffer(buffer, 40 * 1024);
        loaded = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
        inputFree = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
        ready = pipe.AllocEventID<AscendC::HardEvent::V_MTE3>();
        free = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
        for (uint32_t which = 0; which < 2; ++which) {
            input_[which].SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace + g.accumOffset +
                static_cast<uint64_t>(core) * GVA_ACCUM_BYTES + which * 32768));
            source_[which].SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(which ? k : q));
            norm_[which].SetGlobalBuffer(reinterpret_cast<__gm__ float *>(which ? kr : qr));
            output_[which].SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(which ? dk : dq));
        }
    }
    __aicore__ inline void Process()
    {
        const auto &g = *tiling_;
        const auto &chunk = chunk_;
        const int64_t hk = hk_;
        auto value = buffer.Get<float>();
        auto query = value[2048];
        auto product = value[4096];
        auto packed = value[6144].ReinterpretCast<bfloat16_t>();
        auto saved = value[7168].ReinterpretCast<bfloat16_t>();
        auto partial = value[8192];
        auto scale = value[8448];
        auto rstd = value[8704];
        const auto &t = g.base;
        const int64_t batch = t.isVariable ? 0 : chunk.sequence;
        for (uint32_t which = 0; which < 2; ++which) {
            auto &input = input_[which];
            auto &norm = norm_[which];
            auto &source = source_[which];
            auto &output = output_[which];
            for (uint32_t first = 0; first < chunk.validRows; first += 16) {
                const uint32_t rows = chunk.validRows - first < 16 ? chunk.validRows - first : 16;
                const int64_t token = (batch * g.qkHeads + hk) * t.tokens + chunk.tokenStart + first;
                // MTE3->V protects packed output only. Retire the previous Cast/
                // norm readers before MTE2 overwrites the shared input tile.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputFree);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputFree);
                AscendC::DataCopy(value, input[first * HEAD_DIM], rows * HEAD_DIM);
                if (t.hasQkL2Norm) {
                    if (t.qkTokenMajor) {
                        const int64_t offset = ((batch * t.tokens + chunk.tokenStart + first) * g.qkHeads + hk) * HEAD_DIM;
                        AscendC::DataCopyPad(saved, source[offset],
                            {static_cast<uint16_t>(rows), 256, static_cast<uint32_t>((g.qkHeads-1)*256), 0, 0},
                            {false,0,0,static_cast<bfloat16_t>(0)});
                    } else AscendC::DataCopy(saved, source[token * HEAD_DIM], rows * HEAD_DIM);
                    AscendC::DataCopyPad(rstd, norm[token], {1, rows * 4, 0,0,0}, {true,0,0,0.0f});
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
                if (t.hasQkL2Norm) {
                    AscendC::Cast(query, saved, AscendC::RoundMode::CAST_NONE, rows * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(product, value, query, rows * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum(partial, product, 64, rows, 1,1,16);
                    AscendC::WholeReduceSum(partial[64], product[64], 64, rows, 1,1,16);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(partial, partial, partial[64], 16);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(scale, partial, 2, {1,8});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(product, query, scale, 64, rows, {1,1,0,16,16,1});
                    AscendC::Mul(product[64], query[64], scale, 64, rows, {1,1,0,16,16,1});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sub(value, value, product, rows * HEAD_DIM);
                    AscendC::Brcb(scale, rstd, 2, {1,8});
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(value, value, scale, 64, rows, {1,1,0,16,16,1});
                    AscendC::Mul(value[64], value[64], scale, 64, rows, {1,1,0,16,16,1});
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(packed, value, AscendC::RoundMode::CAST_RINT, rows * HEAD_DIM);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ready);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ready);
                if (t.outputTokenMajor) {
                    const int64_t offset = ((batch*t.tokens + chunk.tokenStart + first)*g.qkHeads+hk)*HEAD_DIM;
                    AscendC::DataCopyPad(output[offset], packed,
                        {static_cast<uint16_t>(rows),256,0,static_cast<uint32_t>((g.qkHeads-1)*256),0});
                } else AscendC::DataCopy(output[token*HEAD_DIM], packed, rows*HEAD_DIM);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(free);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(free);
            }
        }
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(loaded);
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(inputFree);
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(ready);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(free);
    }
private:
    const GvaTilingData *tiling_ = nullptr;
    ChunkInfo chunk_;
    int64_t hk_ = 0;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    AscendC::GlobalTensor<float> input_[2], norm_[2];
    AscendC::GlobalTensor<bfloat16_t> source_[2], output_[2];
    AscendC::TEventID loaded, inputFree, ready, free;
};

class GvaParameterReducer {
public:
    __aicore__ inline void Init() { pipe_.InitBuffer(buffer_, UB_BYTES); }
    __aicore__ inline void Process(FinalizeTailArgs tail, const FinalizeTilingData &tiling)
    {
        AscendC::SyncAll<true>();
        FinalizeStage12(tail,tiling,pipe_,buffer_.Get<float>(),AscendC::GetBlockIdx(),tiling.usedCoreNum*2);
    }
private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_;
};

template <typename BetaT>
__aicore__ inline void RunGva(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh, GM_ADDR dvScan, GM_ADDR beta,
    GM_ADDR dAqk, GM_ADDR dqRaw, GM_ADDR qr, GM_ADDR kr, GM_ADDR cu, GM_ADDR indices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR workspace,
    const GvaTilingData &g, FinalizeTailArgs tail)
{
    uint32_t core = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV { core /= AscendC::GetSubBlockNum(); }
    const auto *cuData = reinterpret_cast<const __gm__ int64_t *>(cu);
    const auto *indexData = reinterpret_cast<const __gm__ int64_t *>(indices);
    for (int64_t task = core; task < g.qkHeads*g.base.chunks; task += g.base.usedCoreNum) {
        const int64_t hk = task / g.base.chunks;
        const int64_t chunkIndex = task % g.base.chunks;
        for (int64_t r = 0; r < g.headRatio; ++r) {
            GvaTaskTilingData taskTiling;
            static_cast<FinalizeTilingData &>(taskTiling) = g.base;
            taskTiling.execution = {hk*g.headRatio+r, chunkIndex, g.qkHeads,
                g.headRatio, g.accumOffset, r == 0};
            RunFinalize<true, BetaT>(k,v,gk,akk,vNew,h,dh,dvScan,beta,dv,q,dqRaw,
                g.base.scale,dAqk,dq,qr,cu,indices,workspace,nullptr,nullptr,taskTiling,tail);
        }
        if ASCEND_IS_AIV {
            if (AscendC::GetSubBlockIdx() == 0) {
                GvaGroupWriter writer;
                writer.Init(q,k,qr,kr,dq,dk,workspace,g,core,
                    ResolveChunk(g.base,cuData,indexData,chunkIndex),hk);
                writer.Process();
            }
        }
    }
    // No core waits for an unscheduled work item. Launch-local reduction barrier.
    if ASCEND_IS_AIV {
        GvaParameterReducer reducer;
        reducer.Init();
        reducer.Process(tail,g.base);
    }
}
}
#endif
