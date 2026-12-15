#pragma once

// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"

namespace GDN::Arch22 {
struct GeneralFwdHSequence {
    uint32_t tokens, keyDim, valueDim, valueBegin, valueCount, chunkSize;
    uint64_t keyOffset, valueOffset, stateOffset, snapshotOffset, snapshotStride;
    bool useExp2, stateVFirst;
};
struct GeneralFwdHBuffers {
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR kg;
    GM_ADDR gk;
    GM_ADDR initialState;
    GM_ADDR h;
    GM_ADDR vNew;
    GM_ADDR finalState;
};

// Each owner holds every K row of one 32-column state slice. A chunk's Vnew
// completes before any state row is updated; h records the FP32 entrance state.
template<class StateT>
class GeneralFwdH {
    using F = AscendC::LocalTensor<float>;
    AscendC::TQue<AscendC::QuePosition::VECIN,1> input_;
    AscendC::TQue<AscendC::QuePosition::VECOUT,1> output_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf_, kgBuf_, valueBuf_, rowBuf_;
    F state_, keys_, values_, row_, product_, decay_, accumulator_;
    GeneralFwdHBuffers b_;
    GeneralFwdHSequence c_;
    __aicore__ inline void Barrier() { AscendC::PipeBarrier<PIPE_V>(); }
    __aicore__ inline void ToScalar() {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }
    __aicore__ inline void FromScalar() {
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }
    template<class T>
    __aicore__ inline void Read(F dst, GM_ADDR ptr, uint64_t offset, uint32_t count) {
        AscendC::GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
        auto transfer=input_.template AllocTensor<T>();
        AscendC::DataCopyExtParams copy{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
        AscendC::DataCopyPadExtParams<T> pad{true,0,0,0};
        AscendC::DataCopyPad(transfer,gm[offset],copy,pad);
        input_.EnQue(transfer); transfer=input_.template DeQue<T>();
        if constexpr (sizeof(T)==sizeof(float)) AscendC::Adds(dst,transfer,0.0F,count);
        else AscendC::Cast(dst,transfer,AscendC::RoundMode::CAST_NONE,count);
        Barrier(); input_.FreeTensor(transfer);
    }
    template<class T>
    __aicore__ inline void Write(GM_ADDR ptr, uint64_t offset, F src, uint32_t count) {
        AscendC::GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
        auto transfer=output_.template AllocTensor<T>();
        if constexpr (sizeof(T)==sizeof(float)) AscendC::Adds(transfer,src,0.0F,count);
        else AscendC::Cast(transfer,src,AscendC::RoundMode::CAST_RINT,count);
        output_.EnQue(transfer); transfer=output_.template DeQue<T>();
        AscendC::DataCopyExtParams copy{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
        AscendC::DataCopyPad(gm[offset],transfer,copy);
        output_.FreeTensor(transfer);
    }
    __aicore__ inline void LoadState() {
        AscendC::Duplicate(state_,0.0F,c_.keyDim*32); Barrier();
        if (b_.initialState==nullptr) return;
        if (!c_.stateVFirst) {
            for (uint32_t k=0;k<c_.keyDim;++k)
                Read<StateT>(state_[k*32],b_.initialState,
                    c_.stateOffset+k*c_.valueDim+c_.valueBegin,c_.valueCount);
        } else {
            for (uint32_t v=0;v<c_.valueCount;++v) {
                Read<StateT>(row_,b_.initialState,
                    c_.stateOffset+(c_.valueBegin+v)*c_.keyDim,c_.keyDim);
                ToScalar();
                for (uint32_t k=0;k<c_.keyDim;++k) state_.SetValue(k*32+v,row_.GetValue(k));
            }
            FromScalar();
        }
    }
    template<class T>
    __aicore__ inline void StoreState(GM_ADDR dst,uint64_t offset) {
        if (!c_.stateVFirst) {
            for (uint32_t k=0;k<c_.keyDim;++k)
                Write<T>(dst,offset+k*c_.valueDim+c_.valueBegin,state_[k*32],c_.valueCount);
        } else {
            ToScalar();
            for (uint32_t v=0;v<c_.valueCount;++v) {
                for (uint32_t k=0;k<c_.keyDim;++k) row_.SetValue(k,state_.GetValue(k*32+v));
                FromScalar();
                Write<T>(dst,offset+(c_.valueBegin+v)*c_.keyDim,row_,c_.keyDim);
                // The output queue copies row_ with Vector before scalar reuse.
                ToScalar();
            }
        }
    }
    __aicore__ inline void Chunk(uint32_t begin,uint32_t rows,uint32_t chunk) {
        StoreState<float>(b_.h,c_.snapshotOffset+chunk*c_.snapshotStride);
        for (uint32_t i=0;i<rows;++i) {
            Read<float>(row_,b_.w,c_.keyOffset+(begin+i)*c_.keyDim,c_.keyDim);
            AscendC::Duplicate(accumulator_,0.0F,c_.valueCount); Barrier();
            for (uint32_t k=0;k<c_.keyDim;++k) {
                ToScalar(); float weight=row_.GetValue(k);
                AscendC::Muls(product_,state_[k*32],weight,c_.valueCount); Barrier();
                AscendC::Add(accumulator_,accumulator_,product_,c_.valueCount); Barrier();
            }
            Read<float>(row_,b_.u,c_.valueOffset+(begin+i)*c_.valueDim+c_.valueBegin,c_.valueCount);
            AscendC::Sub(accumulator_,row_,accumulator_,c_.valueCount); Barrier();
            AscendC::Adds(values_[i*32],accumulator_,0.0F,c_.valueCount); Barrier();
            Write<float>(b_.vNew,c_.valueOffset+(begin+i)*c_.valueDim+c_.valueBegin,accumulator_,c_.valueCount);
            Read<float>(keys_[i*256],b_.kg,c_.keyOffset+(begin+i)*c_.keyDim,c_.keyDim);
        }
        Read<float>(decay_,b_.gk,c_.keyOffset+(begin+rows-1)*c_.keyDim,c_.keyDim);
        if (c_.useExp2) { AscendC::Muls(decay_,decay_,0.6931471805599453F,c_.keyDim); Barrier(); }
        AscendC::ReduceMax(product_,decay_,accumulator_,c_.keyDim);
        ToScalar();
        const bool splitGate = product_.GetValue(0) > 80.0F;
        AscendC::PipeBarrier<PIPE_ALL>();
        if (splitGate) {
            AscendC::Mins(decay_,decay_,320.0F,c_.keyDim); Barrier();
            AscendC::Maxs(decay_,decay_,-320.0F,c_.keyDim); Barrier();
            AscendC::Muls(decay_,decay_,0.25F,c_.keyDim); Barrier();
        }
        AscendC::Exp(decay_,decay_,c_.keyDim); Barrier();
        for (uint32_t k=0;k<c_.keyDim;++k) {
            ToScalar(); float decay=decay_.GetValue(k);
            AscendC::Duplicate(accumulator_,0.0F,c_.valueCount); Barrier();
            for (uint32_t i=0;i<rows;++i) {
                ToScalar(); float key=keys_.GetValue(i*256+k);
                AscendC::Muls(product_,values_[i*32],key,c_.valueCount); Barrier();
                AscendC::Add(accumulator_,accumulator_,product_,c_.valueCount); Barrier();
            }
            AscendC::Muls(product_,state_[k*32],decay,c_.valueCount); Barrier();
            if (splitGate) {
                for (uint32_t rep=1;rep<4;++rep) {
                    AscendC::Muls(product_,product_,decay,c_.valueCount); Barrier();
                }
            }
            AscendC::Add(state_[k*32],product_,accumulator_,c_.valueCount); Barrier();
        }
    }
public:
    __aicore__ inline void Init(AscendC::TPipe &pipe) {
        pipe.InitBuffer(input_,1,1024); pipe.InitBuffer(output_,1,1024);
        pipe.InitBuffer(stateBuf_,256*32*sizeof(float));
        pipe.InitBuffer(kgBuf_,64*256*sizeof(float));
        pipe.InitBuffer(valueBuf_,64*32*sizeof(float));
        pipe.InitBuffer(rowBuf_,4*256*sizeof(float));
        state_=stateBuf_.Get<float>(); keys_=kgBuf_.Get<float>(); values_=valueBuf_.Get<float>();
        row_=rowBuf_.Get<float>(); product_=row_[256]; decay_=row_[512]; accumulator_=row_[768];
    }
    __aicore__ inline void Process(const GeneralFwdHBuffers &buffers,const GeneralFwdHSequence &sequence) {
        b_=buffers; c_=sequence; LoadState();
        const uint32_t bt=c_.chunkSize?c_.chunkSize:64U;
        for (uint32_t begin=0,chunk=0;begin<c_.tokens;begin+=bt,++chunk)
            Chunk(begin,(c_.tokens-begin<bt ? c_.tokens-begin : bt),chunk);
        if (b_.finalState!=nullptr) StoreState<StateT>(b_.finalState,c_.stateOffset);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};
} // namespace GDN::Arch22

// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#include "../chunk_fwd_h_struct.h"
namespace GDN::Arch22 {
__aicore__ inline void ReadStateBounds(AscendC::TQue<AscendC::QuePosition::VECIN,1> &queue,
    GM_ADDR ptr,uint64_t offset,int64_t &a,int64_t &b) {
    AscendC::GlobalTensor<int64_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ptr));
    auto local=queue.AllocTensor<int64_t>();
    AscendC::DataCopyExtParams copy{1,16,0,0,0};
    AscendC::DataCopyPadExtParams<int64_t> pad{true,0,0,0};
    AscendC::DataCopyPad(local,gm[offset],copy,pad);queue.EnQue(local);local=queue.DeQue<int64_t>();
    AscendC::PipeBarrier<PIPE_ALL>();a=local.GetValue(0);b=local.GetValue(1);queue.FreeTensor(local);
}
template<class StateT,bool USE_EXP2,bool STATE_V_FIRST>
__aicore__ inline void RunGeneralState(const GeneralFwdHBuffers &buffers,GM_ADDR cu,
    const __gm__ ChunkFwdHTilingData *t) {
    AscendC::TPipe pipe;GeneralFwdH<StateT> op;op.Init(pipe);
    AscendC::TQue<AscendC::QuePosition::VECIN,1> metadata;pipe.InitBuffer(metadata,1,32);
    const uint32_t heads=t->vNumHead,key=t->kHeadDim,value=t->vHeadDim,tokens=t->seqlen;
    const uint32_t bt=t->chunkSize?static_cast<uint32_t>(t->chunkSize):64U;
    const uint32_t tiles=(value+31)/32;
    const uint64_t count=static_cast<uint64_t>(t->batch)*heads*tiles;
    for(uint64_t work=AscendC::GetBlockIdx();work<count;work+=AscendC::GetBlockNum()) {
        const uint32_t tile=work%tiles,head=(work/tiles)%heads,seq=work/(tiles*heads);
        uint64_t prefix=0;int64_t start=0,stop=tokens;
        const uint32_t batch=t->isVariedLen?0:seq;
        if(t->isVariedLen) {
            for(uint32_t previous=0;previous<=seq;++previous) {
                ReadStateBounds(metadata,cu,previous,start,stop);
                if(previous<seq)prefix+=(stop-start+bt-1)/bt;
            }
        } else prefix=static_cast<uint64_t>(batch)*((tokens+bt-1)/bt);
        const uint64_t token=(static_cast<uint64_t>(batch)*heads+head)*tokens+start;
        GeneralFwdHSequence c{};
        c.tokens=stop-start;c.keyDim=key;c.valueDim=value;c.valueBegin=tile*32;c.chunkSize=bt;
        c.valueCount=value-c.valueBegin<32?value-c.valueBegin:32;
        c.keyOffset=token*key;c.valueOffset=token*value;
        c.stateOffset=(static_cast<uint64_t>(seq)*heads+head)*key*value;
        c.snapshotOffset=(prefix*heads+head)*key*value;
        c.snapshotStride=static_cast<uint64_t>(heads)*key*value;
        c.useExp2=USE_EXP2;c.stateVFirst=STATE_V_FIRST;
        op.Process(buffers,c);
    }
}
} // namespace GDN::Arch22

// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
// Generalized P32 Cube work body (W1): compile-time Q=Kp(=K for aligned W1), N tile width.
// Same pipeline as the validated fwdh256/cube.h: two L1/L0AB packets, full K reduction
// retained in one L0C bank, right operand resident in L1, per-bank ready/free tokens.
// Differences: B block and MMAD/Fixpipe N are parameterized; GM row strides are runtime.
#include "kernel_operator.h"

namespace GDN::Arch22::FwdHGen {

constexpr uint32_t PACKET_K = 64;      // K per packet, fixed
constexpr uint32_t PACKET_ROWS = 64;   // M rows per packet slot capacity

template <int Q, int N>
class Cube {
    // L1 slot floats: A 4096 + B 64*N; two slots.
    static constexpr uint32_t L1_SLOT_FLOATS = 4096 + 64 * N;
    static constexpr uint32_t L0B_FLOATS = 64 * N;   // one B bank
    static constexpr uint32_t L0C_FLOATS = 64 * N;   // one C bank
    AscendC::TPipe &pipe_;
    AscendC::TBuf<AscendC::TPosition::A1> l1_;
    AscendC::TBuf<AscendC::TPosition::A2> a_;
    AscendC::TBuf<AscendC::TPosition::B2> b_;
    AscendC::TBuf<AscendC::TPosition::CO1> c_;
    event_t l1Free_[2], l1Ready_[2], abFree_[2], abReady_[2], cFree_[2], cReady_[2];
    uint32_t packet_ = 0, output_ = 0;
    AscendC::TBuf<AscendC::TPosition::B1> right_;
    event_t rightFree_, rightReady_;
    bool residentRight_ = false;

    __aicore__ inline void Load(GM_ADDR ap, GM_ADDR bp, uint32_t as, uint32_t bs,
                                uint32_t m, uint32_t validM, uint32_t validK,
                                uint32_t begin, bool ta, uint32_t validN,
                                uint32_t slot) {
        using namespace AscendC;
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
        auto al = l1_.Get<float>()[slot * L1_SLOT_FLOATS];
        auto bl = al[4096];
        // Zero the whole L1 slot (A+B) whenever any part stays unwritten: the MMAD
        // k is always 64, so unread rows/cols must contribute zeros, not garbage.
        if (validM != m || validK != PACKET_K || validN != N) {
            InitConstValueParams<float> zero(1, (4096 + 64 * N) / 8, 0, 0.f);
            InitConstValue(al, zero);
            PipeBarrier<PIPE_MTE2>();
        }
        GlobalTensor<float> ag, bg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ap));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bp));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = ta ? validK : validM;
        cp.dValue = ta ? validM : validK;
        cp.srcDValue = as;
        cp.dstNzC0Stride = ta ? PACKET_K : m;
        DataCopy(al, ag[ta ? uint64_t(begin) * as : begin], cp);
        if (!(residentRight_ && Q == 128 && N == 64)) {
            cp.nValue = validK;
            cp.dValue = validN;
            cp.srcDValue = bs;
            // C0 groups span the complete 64-row reduction. Using N here only
            // worked when N==64; N32 overlapped groups at a 32-row pitch.
            cp.dstNzC0Stride = PACKET_K;
            DataCopy(bl, bg[uint64_t(begin) * bs], cp);
        }
        SetFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
    }

public:
    __aicore__ explicit Cube(AscendC::TPipe &pipe) : pipe_(pipe) {}
    __aicore__ inline void Init() {
        using namespace AscendC;
        pipe_.InitBuffer(l1_, 2 * L1_SLOT_FLOATS * sizeof(float));
        pipe_.InitBuffer(a_, 32768);
        pipe_.InitBuffer(b_, 2 * L0B_FLOATS * sizeof(float));
        pipe_.InitBuffer(c_, 2 * L0C_FLOATS * sizeof(float));
        SetHF32Mode(false);
        pipe_.InitBuffer(right_, 64 * N * sizeof(float));
        rightFree_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
        rightReady_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
        SetFlag<HardEvent::MTE1_MTE2>(rightFree_);
        for (uint32_t i = 0; i < 2; ++i) {
            l1Free_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
            l1Ready_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
            abFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
            abReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
            cFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
            cReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
            SetFlag<HardEvent::FIX_M>(cFree_[i]);
        }
    }
    // One S2 window: preserve right until all output K blocks consumed it.
    __aicore__ inline void BeginRight(GM_ADDR src, uint32_t rows) {
        using namespace AscendC;
        WaitFlag<HardEvent::MTE1_MTE2>(rightFree_);
        auto dst = right_.Get<float>();
        if (rows < PACKET_ROWS) {
            InitConstValueParams<float> zero(1, 64 * N / 8, 0, 0.f);
            InitConstValue(dst, zero);
            PipeBarrier<PIPE_MTE2>();
        }
        GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.nValue = rows;
        cp.dValue = N;
        cp.srcDValue = N;
        cp.dstNzC0Stride = PACKET_K;
        cp.dstNzNStride = 1;
        DataCopy(dst, gm, cp);
        SetFlag<HardEvent::MTE2_MTE1>(rightReady_);
        WaitFlag<HardEvent::MTE2_MTE1>(rightReady_);
        residentRight_ = true;
    }
    __aicore__ inline void EndRight() {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(rightFree_);
        residentRight_ = false;
    }
    // A: [validM,k] or physical [k,validM]; B: [k,N]. dst must provide
    // ceil(validM/16)*16 rows; valid M is copied out by the vector side.
    // as/bs/ds are GM row strides in floats; k is the reduction extent (K for WH,
    // token count for D). ta=true loads A transposed (kg^T @ right).
    __aicore__ inline void Multiply(GM_ADDR ap, GM_ADDR bp, GM_ADDR dst,
                                    uint32_t as, uint32_t bs, uint32_t ds,
                                    uint32_t validM, uint32_t k, bool ta = false,
                                    uint32_t validN = N) {
        using namespace AscendC;
        const uint32_t m = (!ta && validM <= 16) ? 32U : ((validM + 15) / 16 * 16);
        const uint32_t cs = output_++ % 2;
        auto cl = c_.Get<float>()[cs * L0C_FLOATS];
        WaitFlag<HardEvent::FIX_M>(cFree_[cs]);
        Load(ap, bp, as, bs, m, validM, k < PACKET_K ? k : PACKET_K, 0,
             ta, validN, packet_ % 2);
        for (uint32_t begin = 0; begin < k; begin += PACKET_K, ++packet_) {
            uint32_t slot = packet_ % 2;
            if (begin + PACKET_K < k) {
                Load(ap, bp, as, bs, m, validM, k - begin - PACKET_K < PACKET_K ? k - begin - PACKET_K : PACKET_K,
                     begin + PACKET_K, ta, validN, (packet_ + 1) % 2);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[slot]);
            auto al = l1_.Get<float>()[slot * L1_SLOT_FLOATS];
            auto bl = al[4096];
            auto a2 = a_.Get<float>()[slot * 4096];
            auto b2 = b_.Get<float>()[slot * L0B_FLOATS];
            LoadData3DParamsV2<float> tr{};
            tr.l1H = 1;
            tr.l1W = PACKET_K;
            tr.strideW = tr.strideH = tr.filterW = tr.filterH = 1;
            tr.dilationFilterW = tr.dilationFilterH = 1;
            tr.enTranspose = true;
            tr.mExtension = PACKET_K;
            if (ta) {
                tr.channelSize = m;
                tr.kExtension = m;
                LoadData(a2, al, tr);
            } else {
                LoadData2DParams ld{};
                ld.repeatTimes = 8;
                ld.srcStride = m / 16;
                for (uint32_t r = 0; r < m / 16; ++r) {
                    LoadData(a2[r * 1024], al[r * 128], ld);
                    PipeBarrier<PIPE_MTE1>();
                }
            }
            tr.channelSize = N;
            // B2's Load3D extension axes are channel width then physical K.
            // The L1 C0 stride above is the physical K extent, even for N32.
            tr.kExtension = N;
            tr.mExtension = PACKET_K;
            tr.l1W = PACKET_K;
            if (residentRight_) {
                LoadData(b2, right_.Get<float>(), tr);
            } else {
                LoadData(b2, bl, tr);
            }
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
            SetFlag<HardEvent::MTE1_M>(abReady_[slot]);
            WaitFlag<HardEvent::MTE1_M>(abReady_[slot]);
            MmadParams mm{};
            mm.m = m;
            mm.n = N;
            mm.k = PACKET_K;
            mm.cmatrixInitVal = begin == 0;
            mm.kDirectionAlign = ta;
            Mmad(cl, a2, b2, mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[slot]);
        }
        SetFlag<HardEvent::M_FIX>(cReady_[cs]);
        WaitFlag<HardEvent::M_FIX>(cReady_[cs]);
        GlobalTensor<float> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        auto fp = FixpipeParamsV220(N, m, m, ds, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(out, cl, fp);
        SetFlag<HardEvent::FIX_M>(cFree_[cs]);
    }
    __aicore__ inline void End() {
        using namespace AscendC;
        WaitFlag<HardEvent::MTE1_MTE2>(rightFree_);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(rightFree_);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(rightReady_);
        for (uint32_t i = 0; i < 2; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);
            WaitFlag<HardEvent::FIX_M>(cFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(l1Free_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(l1Ready_[i]);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_M>(abReady_[i]);
            pipe_.ReleaseEventID<HardEvent::FIX_M>(cFree_[i]);
            pipe_.ReleaseEventID<HardEvent::M_FIX>(cReady_[i]);
        }
    }
};
} // namespace GDN::Arch22::FwdHGen

// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
// FP32 state updates for aligned K64/K128, with N=32 or N=64.
#include "chunk_fwd_h_vec.h"
#ifndef FWDH_D_BLOCK_PIPELINE
#define FWDH_D_BLOCK_PIPELINE 1
#endif
namespace GDN::Arch22::FwdHGen {
constexpr uint16_t H_READY = 0, P_READY = 1, P_FREE = 2, RIGHT_READY = 3, RIGHT_FREE = 4,
                   D_READY = 5, D_FREE = 6, DONE = 7, ACK = 8;
// Distinct one-credit flags: a whole-chunk D_FREE drains all used blocks before reuse.
__aicore__ inline void PublishD(uint32_t block) {
    using namespace AscendC;
    if (block == 0) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(D_READY);
    } else if (block == 1) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(9);
    } else if (block == 2) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(10);
    } else {
        CrossCoreSetFlag<0x2, PIPE_FIX>(11);
    }
}
__aicore__ inline void WaitD(uint32_t block) {
    using namespace AscendC;
    if (block == 0) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(D_READY);
    } else if (block == 1) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(9);
    } else if (block == 2) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(10);
    } else {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(11);
    }
}
struct Args {
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR kg;
    GM_ADDR g;
    GM_ADDR initial;
    GM_ADDR h;
    GM_ADDR v;
    GM_ADDR final;
    GM_ADDR scratch;
    GM_ADDR cu; // non-null only for canonical packed mode
    uint32_t batch, heads, tokens, group, exp2, blocks;
    uint32_t kdim, vdim; // real K/V dims (dense BNSD strides)
    uint32_t chunkSize;
};
__aicore__ inline GM_ADDR Offset(GM_ADDR p, uint64_t floats) { return p + floats * 4; }
__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

template <int Q, int N>
struct Work {
    uint32_t batch, head, vcol, active, chunks;
    uint32_t length;
    uint64_t tokenBase, chunkBase;
    bool packed;
    __aicore__ Work(const Args &a, uint32_t task) {
        const uint32_t vtiles = (a.vdim + N - 1) / N;
        vcol = task % vtiles * N;
        head = (task / vtiles) % a.heads;
        batch = task / (vtiles * a.heads);
        active = 1; // gk-only: one value head per task; lane0 active, lane1 dummy
        packed = a.cu != nullptr;
        tokenBase = 0;
        chunkBase = 0;
        length = a.tokens;
        const uint32_t bt = a.chunkSize ? a.chunkSize : 64U;
        if (packed) {
            AscendC::GlobalTensor<int64_t> cu;
            cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(a.cu));
            tokenBase = static_cast<uint64_t>(cu.GetValue(batch));
            const uint64_t stop = static_cast<uint64_t>(cu.GetValue(batch + 1));
            length = static_cast<uint32_t>(stop - tokenBase);
            for (uint32_t seq = 0; seq < batch; ++seq) {
                const uint64_t begin = static_cast<uint64_t>(cu.GetValue(seq));
                const uint64_t end = static_cast<uint64_t>(cu.GetValue(seq + 1));
                chunkBase += (end - begin + bt - 1) / bt;
            }
        }
        chunks = (length + bt - 1) / bt;
    }
    __aicore__ inline uint64_t Input(const Args &a, uint32_t token) const {
        if (packed) return (uint64_t(head) * a.tokens + tokenBase + token) * a.kdim;
        return (uint64_t(batch) * a.heads + head) * a.tokens * a.kdim + uint64_t(token) * a.kdim;
    }
    // Value-side inputs (U, Vnew) are [B,H,T,V]: token stride is vdim, not kdim.
    __aicore__ inline uint64_t InputV(const Args &a, uint32_t token) const {
        if (packed) return (uint64_t(head) * a.tokens + tokenBase + token) * a.vdim;
        return (uint64_t(batch) * a.heads + head) * a.tokens * a.vdim + uint64_t(token) * a.vdim;
    }
    __aicore__ inline uint64_t State(const Args &a) const {
        return (uint64_t(batch) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
    }
    __aicore__ inline uint64_t Snapshot(const Args &a, uint32_t chunk) const {
        if (packed) return ((chunkBase + chunk) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
        return ((uint64_t(batch) * chunks + chunk) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
    }
};

template <int Q, int N>
class Vector {
    AscendC::TPipe &pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf_, gateBuf_, broadcastBuf_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> in_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_;
    using F = AscendC::LocalTensor<float>;
    F state_, gate_, broadcast_;
    static constexpr uint32_t STATE_FLOATS = Q * N;
    static constexpr uint32_t IN_FLOATS = 16 * N * 2; // U block + P block
    static constexpr uint32_t OUT_FLOATS = 16 * N;
    static constexpr uint32_t P_OFF = 16 * N;

    // GM strides are in bytes and UB strides in 32-byte blocks.
    __aicore__ inline void Read(F dst, GM_ADDR src, uint32_t rows, uint32_t stride) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), N * 4, (stride - N) * 4, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, gm, cp, pad);
    }
    __aicore__ inline void Write(GM_ADDR dst, F src, uint32_t rows, uint32_t stride) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), N * 4,
                                      0, (stride - N) * 4, 0};
        AscendC::DataCopyPad(gm, src, cp);
    }
    __aicore__ inline void StoreState(const Args &a, const Work<Q, N> &w,
                                      GM_ADDR pub) {
        for (uint32_t row = 0; row < Q; row += 16) {
            auto out = out_.AllocTensor<float>();
            AscendC::Adds(out, state_[row * N], 0.f, 16 * N);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            if (pub != nullptr) {
                Write(Offset(pub, uint64_t(row) * a.vdim), out, 16, a.vdim);
            }
            out_.FreeTensor(out);
        }
    }
    __aicore__ inline void LoadS1(const Args &a, const Work<Q, N> &w,
                                  uint32_t start, uint32_t row, uint32_t rows,
                                  GM_ADDR p, bool hasP) {
        auto in = in_.AllocTensor<float>();
        Read(in, Offset(a.u, w.InputV(a, start + row) + w.vcol), rows, a.vdim);
        if (hasP) {
            Read(in[P_OFF], Offset(p, uint64_t(row) * N), rows, N);
        }
        in_.EnQue(in);
    }
    __aicore__ inline void S1(const Args &a, const Work<Q, N> &w,
                              uint32_t start, uint32_t rows, GM_ADDR p, GM_ADDR right,
                              bool hasP, bool update) {
        using namespace AscendC;
        LoadS1(a, w, start, 0, Min(16, rows), p, hasP);
        for (uint32_t row = 0; row < rows; row += 16) {
            if (row + 16 < rows) {
                LoadS1(a, w, start, row + 16, Min(16, rows - row - 16), p, hasP);
            }
            auto in = in_.DeQue<float>();
            auto out = out_.AllocTensor<float>();
            uint32_t n = Min(16, rows - row);
            if (hasP) {
                Sub(out, in, in[P_OFF], n * N);
            } else {
                Adds(out, in, 0.f, n * N);
            }
            in_.FreeTensor(in);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            Write(Offset(a.v, w.InputV(a, start + row) + w.vcol), out, n, a.vdim);
            if (update) {
                Write(Offset(right, uint64_t(row) * N), out, n, N);
            }
            out_.FreeTensor(out);
        }
    }
    __aicore__ inline void LoadD(GM_ADDR d, uint32_t row) {
        auto in = in_.AllocTensor<float>();
        Read(in, Offset(d, uint64_t(row) * N), 16, N);
        in_.EnQue(in);
    }
    __aicore__ inline void S3(const Args &a, const Work<Q, N> &w,
                              uint32_t chunk, GM_ADDR d, GM_ADDR pub,
                              uint32_t first = 0, uint32_t end = Q,
                              bool splitGate = false) {
        using namespace AscendC;
        LoadD(d, first);
        for (uint32_t row = first; row < end; row += 16) {
            if (row + 16 < end) {
                LoadD(d, row + 16);
            }
            auto in = in_.DeQue<float>();
            BinaryRepeatParams rp{1, 1, 0, N / 8, N / 8, 1};
            // Full N-wide rows: the pad columns are zero, so scaling/adding them
            // keeps them zero (the right/D pad columns are zero by construction).
            Mul(state_[row * N], state_[row * N], broadcast_[row * 8], N, 16, rp);
            PipeBarrier<PIPE_V>();
            if (splitGate) {
                for (uint32_t rep = 1; rep < 4; ++rep) {
                    Mul(state_[row * N], state_[row * N], broadcast_[row * 8], N, 16, rp);
                    PipeBarrier<PIPE_V>();
                }
            }
            Add(state_[row * N], state_[row * N], in, 16 * N);
            in_.FreeTensor(in);
            PipeBarrier<PIPE_V>();
            auto out = out_.AllocTensor<float>();
            Adds(out, state_[row * N], 0.f, 16 * N);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            if (chunk + 1 < w.chunks) {
                Write(Offset(pub, uint64_t(row) * a.vdim), out, 16, a.vdim);
            } else if (a.final) {
                Write(Offset(a.final, w.State(a) + uint64_t(row) * a.vdim), out, 16, a.vdim);
            }
            out_.FreeTensor(out);
        }
    }

public:
    __aicore__ explicit Vector(AscendC::TPipe &pipe) : pipe_(pipe) {}
    __aicore__ inline void Init() {
        pipe_.InitBuffer(stateBuf_, STATE_FLOATS * sizeof(float));
        pipe_.InitBuffer(gateBuf_, Q * sizeof(float));
        pipe_.InitBuffer(broadcastBuf_, Q * 8 * sizeof(float));
        pipe_.InitBuffer(in_, 2, IN_FLOATS * sizeof(float));
        pipe_.InitBuffer(out_, 2, OUT_FLOATS * sizeof(float));
        state_ = stateBuf_.Get<float>();
        gate_ = gateBuf_.Get<float>();
        broadcast_ = broadcastBuf_.Get<float>();
    }
    __aicore__ inline void Run(const Args &a, const Work<Q, N> &w,
                               uint32_t core, uint32_t lane) {
        using namespace AscendC;
        if(w.chunks==0) {
            if(lane<w.active && a.final) {
                EmptyState::Copy<N>(pipe_,in_,
                    a.initial?Offset(a.initial,w.State(a)):nullptr,
                    Offset(a.final,w.State(a)),a.kdim,a.vdim,N);
            }
            return;
        }
        const bool active = lane < w.active;
        constexpr uint32_t SLOT_FLOATS =
            64 * N + 64 * N + Q * N + 64;
        GM_ADDR p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
        GM_ADDR right = Offset(p, 64 * N);
        GM_ADDR d = Offset(right, 64 * N);
        if (active) {
            if (a.initial) {
                for (uint32_t row = 0; row < Q; row += 16) {
                    auto in = in_.AllocTensor<float>();
                    Read(in, Offset(a.initial, w.State(a) + uint64_t(row) * a.vdim), 16, a.vdim);
                    in_.EnQue(in);
                    in = in_.DeQue<float>();
                    Adds(state_[row * N], in, 0.f, 16 * N);
                    in_.FreeTensor(in);
                }
            } else {
                Duplicate(state_, 0.f, STATE_FLOATS);
            }
            PipeBarrier<PIPE_V>();
            StoreState(a, w, Offset(a.h, w.Snapshot(a, 0)));
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(H_READY);
        const uint32_t bt = a.chunkSize ? a.chunkSize : 64U;
        for (uint32_t c = 0; c < w.chunks; ++c) {
            uint32_t start = c * bt, rows = Min(bt, w.length - start);
            bool hasP = a.initial || c > 0, update = c + 1 < w.chunks || a.final;
            bool splitGate = false;
            if (active && update) {
                auto in = in_.AllocTensor<float>();
                GlobalTensor<float> gg;
                gg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(a.g));
                DataCopy(in, gg[w.Input(a, start + rows - 1)], Q);
                in_.EnQue(in);
                in = in_.DeQue<float>();
                Muls(gate_, in, a.exp2 ? 0.6931471805599453F : 1.f, Q);
                in_.FreeTensor(in);
                PipeBarrier<PIPE_V>();
                ReduceMax(broadcast_, gate_, broadcast_[Q], Q);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                splitGate = broadcast_.GetValue(0) > 80.0F;
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                if (splitGate) {
                    Mins(gate_, gate_, 320.0F, Q); PipeBarrier<PIPE_V>();
                    Maxs(gate_, gate_, -320.0F, Q); PipeBarrier<PIPE_V>();
                    Muls(gate_, gate_, 0.25F, Q); PipeBarrier<PIPE_V>();
                }
                Exp(gate_, gate_, Q);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast_, gate_, Q / 8, {1, 8});
                PipeBarrier<PIPE_V>();
            }
            if (hasP) {
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(P_READY);
            }
            if (active) {
                S1(a, w, start, rows, p, right, hasP, update);
            }
            if (hasP) {
                CrossCoreSetFlag<0x2, PIPE_MTE2>(P_FREE);
            }
            if (update) {
                CrossCoreSetFlag<0x2, PIPE_MTE3>(RIGHT_READY);
                if (FWDH_D_BLOCK_PIPELINE) {
                    for (uint32_t block = 0; block < Q / 64; ++block) {
                        WaitD(block);
                        if (active) {
                            S3(a, w, c, d, Offset(a.h, w.Snapshot(a, c + 1)),
                               block * 64, (block + 1) * 64, splitGate);
                        }
                    }
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_FREE);
                } else {
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_FREE);
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(D_READY);
                    if (active) {
                        S3(a, w, c, d, Offset(a.h, w.Snapshot(a, c + 1)), 0, Q, splitGate);
                    }
                }
                CrossCoreSetFlag<0x2, PIPE_MTE2>(D_FREE);
                if (c + 1 < w.chunks) {
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(H_READY);
                }
            }
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(DONE);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(ACK);
    }
};

template <int Q, int N>
__aicore__ inline void CubeWork(Cube<Q, N> &op, const Args &a,
                                const Work<Q, N> &w, uint32_t core) {
    using namespace AscendC;
    constexpr uint32_t SLOT_FLOATS =
        64 * N + 64 * N + Q * N + 64;
    bool hadP = false, hadD = false;
    const uint32_t bt = a.chunkSize ? a.chunkSize : 64U;
    for (uint32_t c = 0; c < w.chunks; ++c) {
        uint32_t start = c * bt, rows = Min(bt, w.length - start);
        bool hasP = a.initial || c > 0, update = c + 1 < w.chunks || a.final;
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(H_READY);
        if (hasP) {
            if (hadP) {
                CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
            }
            for (uint32_t lane = 0; lane < w.active; ++lane) {
                auto p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
                op.Multiply(Offset(a.w, w.Input(a, start)), Offset(a.h, w.Snapshot(a, c)),
                            p, a.kdim, a.vdim, N, rows, Q);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(P_READY);
            hadP = true;
        }
        if (update) {
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_READY);
            if (hadD) {
                CrossCoreWaitFlag<0x2, PIPE_FIX>(D_FREE);
            }
            for (uint32_t lane = 0; lane < w.active; ++lane) {
                auto p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
                GM_ADDR right = Offset(p, 64 * N);
                GM_ADDR d = Offset(right, 64 * N);
                op.BeginRight(right, rows);
                for (uint32_t row = 0; row < Q; row += 64) {
                    op.Multiply(Offset(a.kg, w.Input(a, start) + row), right,
                                Offset(d, uint64_t(row) * N), a.kdim, N, N, 64, rows, true);
                    if (FWDH_D_BLOCK_PIPELINE) {
                        PublishD(row / 64);
                    }
                }
                op.EndRight();
            }
            CrossCoreSetFlag<0x2, PIPE_MTE1>(RIGHT_FREE);
            if (!FWDH_D_BLOCK_PIPELINE) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(D_READY);
            }
            hadD = true;
        }
    }
    if (hadP) {
        CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
    }
    if (hadD) {
        CrossCoreWaitFlag<0x2, PIPE_FIX>(D_FREE);
    }
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(DONE);
    CrossCoreSetFlag<0x2, PIPE_MTE2>(ACK);
}
} // namespace GDN::Arch22::FwdHGen

// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
// K60/K100 use real GM strides and padded [Q,64] on-chip state. Pad rows (k>=K)
// and pad columns (v>=validN) zero; the S3 updates only rows < K.

namespace GDN::Arch22::FwdHGen {

template <int Q>
struct PackWork {
    uint32_t batch, head, vcol, validN, active, chunks;
    uint32_t length;
    uint64_t tokenBase, chunkBase;
    bool packed;
    __aicore__ PackWork(const Args &a, uint32_t task) {
        const uint32_t vtiles = (a.vdim + 63) / 64;
        vcol = task % vtiles * 64;
        validN = Min(64, a.vdim - vcol);
        head = (task / vtiles) % a.heads;
        batch = task / (vtiles * a.heads);
        active = 1;
        packed = a.cu != nullptr;
        tokenBase = 0;
        chunkBase = 0;
        length = a.tokens;
        const uint32_t bt = a.chunkSize ? a.chunkSize : 64U;
        if (packed) {
            AscendC::GlobalTensor<int64_t> cu;
            cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(a.cu));
            tokenBase = static_cast<uint64_t>(cu.GetValue(batch));
            const uint64_t stop = static_cast<uint64_t>(cu.GetValue(batch + 1));
            length = static_cast<uint32_t>(stop - tokenBase);
            for (uint32_t seq = 0; seq < batch; ++seq) {
                const uint64_t begin = static_cast<uint64_t>(cu.GetValue(seq));
                const uint64_t end = static_cast<uint64_t>(cu.GetValue(seq + 1));
                chunkBase += (end - begin + bt - 1) / bt;
            }
        }
        chunks = (length + bt - 1) / bt;
    }
    __aicore__ inline uint64_t Input(const Args &a, uint32_t token) const {
        if (packed) return (uint64_t(head) * a.tokens + tokenBase + token) * a.kdim;
        return (uint64_t(batch) * a.heads + head) * a.tokens * a.kdim + uint64_t(token) * a.kdim;
    }
    __aicore__ inline uint64_t InputV(const Args &a, uint32_t token) const {
        if (packed) return (uint64_t(head) * a.tokens + tokenBase + token) * a.vdim;
        return (uint64_t(batch) * a.heads + head) * a.tokens * a.vdim + uint64_t(token) * a.vdim;
    }
    __aicore__ inline uint64_t State(const Args &a) const {
        return (uint64_t(batch) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
    }
    __aicore__ inline uint64_t Snapshot(const Args &a, uint32_t chunk) const {
        if (packed) return ((chunkBase + chunk) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
        return ((uint64_t(batch) * chunks + chunk) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
    }
};

template <int Q>
class PackVector {
    AscendC::TPipe &pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf_, gateBuf_, broadcastBuf_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> in_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_;
    using F = AscendC::LocalTensor<float>;
    F state_, gate_, broadcast_;
    static constexpr uint32_t STATE_FLOATS = Q * 64;
    static constexpr uint32_t IN_FLOATS = 16 * 64 * 2;
    static constexpr uint32_t OUT_FLOATS = 16 * Q;

    // Single contiguous block copies (UB side 32B aligned).
    __aicore__ inline void ReadBlk(F dst, GM_ADDR src, uint32_t floats) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        AscendC::DataCopyExtParams cp{1, floats * 4, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, gm, cp, pad);
    }
    __aicore__ inline void WriteBlk(GM_ADDR dst, F src, uint32_t floats) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        AscendC::DataCopyExtParams cp{1, floats * 4, 0, 0, 0};
        AscendC::DataCopyPad(gm, src, cp);
    }
    // 64-wide multi-block copies for the internal records.
    __aicore__ inline void WriteW64(GM_ADDR dst, F src, uint32_t rows) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), 256, 0, 0, 0};
        AscendC::DataCopyPad(gm, src, cp);
    }
    __aicore__ inline void ReadW64(F dst, GM_ADDR src, uint32_t rows) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), 256, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, gm, cp, pad);
    }
    // Per-row reads of `width` real columns into the 64-strided UB staging.
    __aicore__ inline void ReadRows64(F dst, GM_ADDR src, uint32_t rows, uint32_t width, uint32_t stride) {
        for (uint32_t r = 0; r < rows; ++r) {
            ReadBlk(dst[r * 64], Offset(src, uint64_t(r) * stride), width);
        }
    }
    // Per-row writes of `width` real columns from the 64-strided UB staging.
    __aicore__ inline void WriteRows64(GM_ADDR dst, F src, uint32_t rows, uint32_t width, uint32_t stride) {
        for (uint32_t r = 0; r < rows; ++r) {
            WriteBlk(Offset(dst, uint64_t(r) * stride), src[r * 64], width);
        }
    }
    __aicore__ inline void StoreState(const Args &a, const PackWork<Q> &w, GM_ADDR pub) {
        const uint32_t k = a.kdim;
        for (uint32_t row = 0; row < Q; row += 16) {
            auto out = out_.AllocTensor<float>();
            AscendC::Adds(out, state_[row * 64], 0.f, 16 * 64);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            // The public h has exactly k rows. Do not overwrite the next head.
            if (row < k) {
                WriteRows64(Offset(pub, uint64_t(row) * a.vdim), out, Min(16, k - row),
                            w.validN, a.vdim);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            out_.FreeTensor(out);
        }
    }
    __aicore__ inline void S1(const Args &a, const PackWork<Q> &w, uint32_t start, uint32_t rows,
                              GM_ADDR p, GM_ADDR right, bool hasP, bool update) {
        using namespace AscendC;
        for (uint32_t row = 0; row < rows; row += 16) {
            uint32_t n = Min(16, rows - row);
            auto in = in_.AllocTensor<float>();
            ReadRows64(in, Offset(a.u, w.InputV(a, start + row) + w.vcol), n, w.validN, a.vdim);
            if (hasP) {
                ReadRows64(in[16 * 64], Offset(p, uint64_t(row) * 64), n, w.validN, 64);
            }
            in_.EnQue(in);
            in = in_.DeQue<float>();
            auto out = out_.AllocTensor<float>();
            for (uint32_t r = 0; r < n; ++r) {
                if (hasP) {
                    Sub(out[r * 64], in[r * 64], in[16 * 64 + r * 64], w.validN);
                } else {
                    Adds(out[r * 64], in[r * 64], 0.f, w.validN);
                }
            }
            in_.FreeTensor(in);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            WriteRows64(Offset(a.v, w.InputV(a, start + row) + w.vcol), out, n, w.validN, a.vdim);
            if (update) {
                WriteRows64(Offset(right, uint64_t(row) * 64), out, n, w.validN, 64);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            out_.FreeTensor(out);
        }
    }
    // Masked state update: only rows < k are updated; D rows in [k,align16(k))
    // are read but not applied (invalid rows are never operated on).
    __aicore__ inline void S3(const Args &a, const PackWork<Q> &w, uint32_t chunk, uint32_t k,
                              GM_ADDR d, GM_ADDR pub, uint32_t first, uint32_t end, bool splitGate) {
        using namespace AscendC;
        for (uint32_t row = first; row < end; row += 16) {
            auto in = in_.AllocTensor<float>();
            ReadW64(in, Offset(d, uint64_t(row) * 64), 16);
            in_.EnQue(in);
            in = in_.DeQue<float>();
            uint32_t apply = row < k ? Min(16, k - row) : 0;
            if (apply > 0) {
                BinaryRepeatParams rp{1, 1, 0, 8, 8, 1};
                // Always decay the full 16-row block: the non-16-multiple repeat
                // mis-scaled the tail rows (K60 H[c1] rows 56-59 residual). The pad
                // rows (>=k) are zero and gate is 1 there, so the full Mul keeps them
                // zero; the Add below still applies only the `apply` valid rows.
                Mul(state_[row * 64], state_[row * 64], broadcast_[row * 8], 64, 16, rp);
                PipeBarrier<PIPE_V>();
                if (splitGate) {
                    for (uint32_t rep = 1; rep < 4; ++rep) {
                        Mul(state_[row * 64], state_[row * 64], broadcast_[row * 8], 64, 16, rp);
                        PipeBarrier<PIPE_V>();
                    }
                }
                Add(state_[row * 64], state_[row * 64], in, apply * 64);
                PipeBarrier<PIPE_V>();
            }
            in_.FreeTensor(in);
            if (apply > 0) {
                auto out = out_.AllocTensor<float>();
                Adds(out, state_[row * 64], 0.f, 16 * 64);
                out_.EnQue(out);
                out = out_.DeQue<float>();
                if (chunk + 1 < w.chunks) {
                    WriteRows64(Offset(pub, uint64_t(row) * a.vdim), out, apply, w.validN, a.vdim);
                } else if (a.final) {
                    WriteRows64(Offset(a.final, w.State(a) + uint64_t(row) * a.vdim), out, apply,
                                w.validN, a.vdim);
                }
                AscendC::PipeBarrier<PIPE_MTE3>();
                out_.FreeTensor(out);
            }
        }
    }

public:
    __aicore__ explicit PackVector(AscendC::TPipe &pipe) : pipe_(pipe) {}
    __aicore__ inline void Init() {
        pipe_.InitBuffer(stateBuf_, STATE_FLOATS * sizeof(float));
        pipe_.InitBuffer(gateBuf_, Q * sizeof(float));
        pipe_.InitBuffer(broadcastBuf_, Q * 8 * sizeof(float));
        pipe_.InitBuffer(in_, 2, IN_FLOATS * sizeof(float));
        pipe_.InitBuffer(out_, 2, OUT_FLOATS * sizeof(float));
        state_ = stateBuf_.Get<float>();
        gate_ = gateBuf_.Get<float>();
        broadcast_ = broadcastBuf_.Get<float>();
    }
    __aicore__ inline void Run(const Args &a, const PackWork<Q> &w, uint32_t core, uint32_t lane) {
        using namespace AscendC;
        if(w.chunks==0) {
            if(lane<w.active && a.final) {
                EmptyState::Copy<64>(pipe_,in_,
                    a.initial?Offset(a.initial,w.State(a)):nullptr,
                    Offset(a.final,w.State(a)),a.kdim,a.vdim,w.validN);
            }
            return;
        }
        const bool active = lane < w.active;
        constexpr uint32_t SLOT_FLOATS = 64 * 64 + 64 * 64 + Q * 64 + 64;
        GM_ADDR p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
        GM_ADDR right = Offset(p, 64 * 64);
        GM_ADDR d = Offset(right, 64 * 64);
        const uint32_t k = a.kdim;
        if (active) {
            if (a.initial) {
                Duplicate(state_, 0.f, STATE_FLOATS);
                for (uint32_t row = 0; row < k; row += 16) {
                    uint32_t n = Min(16, k - row);
                    auto in = in_.AllocTensor<float>();
                    ReadRows64(in, Offset(a.initial, w.State(a) + uint64_t(row) * a.vdim),
                               n, w.validN, a.vdim);
                    in_.EnQue(in);
                    in = in_.DeQue<float>();
                    // Per-row fill; the pad columns keep the initial zeros.
                    for (uint32_t r = 0; r < n; ++r) {
                        Adds(state_[(row + r) * 64], in[r * 64], 0.f, w.validN);
                    }
                    in_.FreeTensor(in);
                }
            } else {
                Duplicate(state_, 0.f, STATE_FLOATS);
            }
            PipeBarrier<PIPE_V>();
            StoreState(a, w, Offset(a.h, w.Snapshot(a, 0)));
            // Zero the right record once (the state pads are zero); the S1 then
            // refreshes only the valid columns before every D.
            for (uint32_t row = 0; row < 64; row += 16) {
                auto out = out_.AllocTensor<float>();
                AscendC::Adds(out, state_[row * 64], 0.f, 16 * 64);
                out_.EnQue(out);
                out = out_.DeQue<float>();
                WriteW64(Offset(right, uint64_t(row) * 64), out, 16);
                AscendC::PipeBarrier<PIPE_MTE3>();
                out_.FreeTensor(out);
            }
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(H_READY);
        const uint32_t bt = a.chunkSize ? a.chunkSize : 64U;
        for (uint32_t c = 0; c < w.chunks; ++c) {
            uint32_t start = c * bt, rows = Min(bt, w.length - start);
            bool hasP = a.initial || c > 0, update = c + 1 < w.chunks || a.final;
            bool splitGate = false;
            if (active && update) {
                Duplicate(gate_, 1.f, Q);
                auto in = in_.AllocTensor<float>();
                // Exact real-K read: the last packed token may be the end
                // of the allocation. DataCopyPad handles the final bytes.
                ReadBlk(in, Offset(a.g, w.Input(a, start + rows - 1)), k);
                in_.EnQue(in);
                in = in_.DeQue<float>();
                Muls(gate_, in, a.exp2 ? 0.6931471805599453F : 1.f, k);
                in_.FreeTensor(in);
                PipeBarrier<PIPE_V>();
                ReduceMax(broadcast_, gate_, broadcast_[Q], k);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                splitGate = broadcast_.GetValue(0) > 80.0F;
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                if (splitGate) {
                    Mins(gate_, gate_, 320.0F, k); PipeBarrier<PIPE_V>();
                    Maxs(gate_, gate_, -320.0F, k); PipeBarrier<PIPE_V>();
                    Muls(gate_, gate_, 0.25F, k); PipeBarrier<PIPE_V>();
                }
                Exp(gate_, gate_, k);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast_, gate_, Q / 8, {1, 8});
                PipeBarrier<PIPE_V>();
            }
            if (hasP) {
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(P_READY);
            }
            if (active) {
                S1(a, w, start, rows, p, right, hasP, update);
            }
            if (hasP) {
                CrossCoreSetFlag<0x2, PIPE_MTE2>(P_FREE);
            }
            if (update) {
                CrossCoreSetFlag<0x2, PIPE_MTE3>(RIGHT_READY);
                for (uint32_t block = 0; block < Q / 64; ++block) {
                    WaitD(block);
                    if (active) {
                        const uint32_t physEnd = Min(block * 64 + 64, (k + 15) / 16 * 16);
                        if (physEnd > block * 64) {
                            S3(a, w, c, k, d, Offset(a.h, w.Snapshot(a, c + 1)),
                               block * 64, physEnd, splitGate);
                        }
                    }
                }
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_FREE);
                CrossCoreSetFlag<0x2, PIPE_MTE2>(D_FREE);
                if (c + 1 < w.chunks) {
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(H_READY);
                }
            }
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(DONE);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(ACK);
    }
};

// K60/K100 direct-load qualification. This keeps only P/right/D/control in
// scratch. W and kg use the public real-K row stride, and H uses the public
// real-V stride. The Cube pads invalid M/K/N positions in L1 before MMAD.
template <int Q>
__aicore__ inline void DirectCubeWork(Cube<Q, 64> &op, const Args &a,
                                      const PackWork<Q> &w, uint32_t core) {
    using namespace AscendC;
    constexpr uint32_t SLOT_FLOATS = 64 * 64 + 64 * 64 + Q * 64 + 64;
    bool hadP = false, hadD = false;
    GM_ADDR p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
    GM_ADDR right = Offset(p, 64 * 64);
    GM_ADDR d = Offset(right, 64 * 64);
    const uint32_t bt = a.chunkSize ? a.chunkSize : 64U;
    for (uint32_t c = 0; c < w.chunks; ++c) {
        const uint32_t start = c * bt, rows = Min(bt, w.length - start);
        const bool hasP = a.initial || c > 0;
        const bool update = c + 1 < w.chunks || a.final;
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(H_READY);
        if (hasP) {
            if (hadP) CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
            op.Multiply(Offset(a.w, w.Input(a, start)),
                        Offset(a.h, w.Snapshot(a, c)), p,
                        a.kdim, a.vdim, 64, rows, a.kdim, false, w.validN);
            CrossCoreSetFlag<0x2, PIPE_FIX>(P_READY);
            hadP = true;
        }
        if (update) {
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_READY);
            if (hadD) CrossCoreWaitFlag<0x2, PIPE_FIX>(D_FREE);
            op.BeginRight(right, rows);
            for (uint32_t row = 0; row < a.kdim; row += 64) {
                op.Multiply(Offset(a.kg, w.Input(a, start) + row), right,
                            Offset(d, uint64_t(row) * 64),
                            a.kdim, 64, 64, Min(64, a.kdim - row), rows,
                            true);
                PublishD(row / 64);
            }
            op.EndRight();
            CrossCoreSetFlag<0x2, PIPE_MTE1>(RIGHT_FREE);
            hadD = true;
        }
    }
    if (hadP) CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
    if (hadD) CrossCoreWaitFlag<0x2, PIPE_FIX>(D_FREE);
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(DONE);
    CrossCoreSetFlag<0x2, PIPE_MTE2>(ACK);
}
} // namespace GDN::Arch22::FwdHGen

// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
// Generalized P32 launch: mode->template mapping and per-block task loop.

namespace GDN::Arch22::FwdHGen {
template <int M>
struct Mode;
// Per-mode record bytes must equal the host-side FwdHP32GenRecordBytes table.
template <>
struct Mode<1> {
    static constexpr int Q = 64, N = 64;
    static constexpr uint32_t SLOT_BYTES = (64 * 64 + 64 * 64 + 64 * 64 + 64) * 4;
    static_assert(SLOT_BYTES == 49408, "record size mismatch with host policy");
};
template <>
struct Mode<2> {
    static constexpr int Q = 128, N = 64;
    static constexpr uint32_t SLOT_BYTES = (64 * 64 + 64 * 64 + 128 * 64 + 64) * 4;
    static_assert(SLOT_BYTES == 65792, "record size mismatch with host policy");
};
template <>
struct Mode<3> {
    static constexpr int Q = 64, N = 32;
    static constexpr uint32_t SLOT_BYTES = (64 * 32 + 64 * 32 + 64 * 32 + 64) * 4;
    static_assert(SLOT_BYTES == 24832, "record size mismatch with host policy");
};
template <>
struct Mode<9> {
    static constexpr int Q = 64, N = 64;
    static constexpr uint32_t SLOT_BYTES = (64 * 64 + 64 * 64 + 64 * 64 + 64) * 4;
    static_assert(SLOT_BYTES == 49408, "record size mismatch with host policy");
};
template <>
struct Mode<10> : Mode<1> {}; // K60/V60 dense direct qualification
template <>
struct Mode<11> : Mode<2> {}; // K100/V100 dense direct qualification
template <>
struct Mode<12> : Mode<1> {}; // K60/V60 packed direct qualification
template <>
struct Mode<13> : Mode<2> {}; // K100/V100 packed direct qualification
template <>
struct Mode<14> : Mode<3> {}; // K64/V32 packed N32 qualification
template <>
struct Mode<15> : Mode<2> {}; // K128/V128 packed direct qualification

template <int M>
__aicore__ inline void Launch(const Args &args) {
    constexpr int Q = Mode<M>::Q, N = Mode<M>::N;
    constexpr bool DIRECT_SMALL = (M >= 10 && M <= 13);
    AscendC::TPipe pipe;
    uint32_t core = AscendC::GetBlockIdx();
    const uint32_t vtiles = (args.vdim + 63) / 64;
    const uint32_t tasks = args.batch * args.heads * vtiles;
    if ASCEND_IS_AIC {
        Cube<Q, N> op(pipe);
        op.Init();
        for (uint32_t task = core; task < tasks; task += args.blocks) {
            if constexpr (DIRECT_SMALL) {
                PackWork<Q> work(args, task);
                if(work.chunks)DirectCubeWork<Q>(op, args, work, core);
            } else {
                Work<Q, N> work(args, task);
                if(work.chunks)CubeWork<Q, N>(op, args, work, core);
            }
        }
        op.End();
    }
    if ASCEND_IS_AIV {
        core /= 2;
        const uint32_t lane = AscendC::GetSubBlockIdx();
        if constexpr (DIRECT_SMALL) {
            PackVector<Q> op(pipe);
            op.Init();
            for (uint32_t task = core; task < tasks; task += args.blocks) {
                PackWork<Q> work(args, task);
                op.Run(args, work, core, lane);
            }
        } else {
            Vector<Q, N> op(pipe);
            op.Init();
            for (uint32_t task = core; task < tasks; task += args.blocks) {
                Work<Q, N> work(args, task);
                op.Run(args, work, core, lane);
            }
        }
    }
}
} // namespace GDN::Arch22::FwdHGen
