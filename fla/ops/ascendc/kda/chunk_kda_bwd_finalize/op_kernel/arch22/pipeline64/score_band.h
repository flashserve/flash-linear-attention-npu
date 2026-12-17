// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "score_products.h"
#include "score_merge.h"
namespace KDA::Arch22::Pipeline64 {
struct Band {
    uint32_t query,key,column,m,n,d;
};
// Owner-parallel B=32 double-buffered banded score layout (3 uniform 32x32 bands:
// bi=0 {0,0}, bi=1 {32,0}, bi=2 {32,32}). All 12 [96,64] planes and 2 rkk planes
// are contiguous and disjoint after RunValuePanels frees Value::Drv; Key::Band[0..32K)
// (CUBE_RH) remains untouched for on-the-fly reads.
__aicore__ inline ScoreInputs Banded32Products(const Layout &l,uint64_t record,
                                               uint32_t bi,uint32_t slot) {
    const uint32_t qRow=(bi==0)?0U:32U,kRow=(bi==2)?32U:0U;
    const uint64_t rk=record+l.Offset(Key::Rk),dw=record+l.Offset(Key::Dw);
    const uint64_t rv=record+l.Offset(Value::Rv),drv=record+l.Offset(Value::Drv);
    const uint64_t sr=record+l.Offset(Score::Rkk),sd=record+l.Offset(Score::Da);
    const uint64_t vdo=record+l.Offset(Value::Do);
    const uint64_t off=uint64_t(bi)*8192ULL,rkkOff=uint64_t(bi)*4096ULL;
    const uint64_t dsOff=4ULL*(uint64_t(qRow)*C+kRow);
    ScoreInputs x{};
    x.ds={vdo+dsOff,C,1};
    x.dlBeta={vdo+16384ULL+dsOff,C,1};
    x.queryRows=32;x.keyRows=32;x.columns=64;
    if(slot==0) {
        x.qPlus={rk+off,64,1};
        x.kPlus={rk+24576ULL+off,64,1};
        x.kMinus={drv+off,64,1};
        x.query={rv+off,64,1};
        x.da={rv+24576ULL+off,64,1};
        x.key={sr+off,64,1};
        x.middle=x.key;
        x.rkk={rk+49152ULL+rkkOff,32,1};
    } else {
        x.qPlus={dw+off,64,1};
        x.kPlus={dw+24576ULL+off,64,1};
        x.kMinus={drv+24576ULL+off,64,1};
        x.query={sd+off,64,1};
        x.da={vdo+32768ULL+off,64,1};
        x.key={sr+24576ULL+off,64,1};
        x.middle=x.key;
        x.rkk={dw+49152ULL+rkkOff,32,1};
    }
    return x;
}
struct Band16Spec {
    uint16_t query,key,m,n,qOff,kOff,rkkOff;
};
__aicore__ inline Band16Spec GetBand16Spec(uint32_t bi) {
    switch(bi) {
    case 0: return {0,0,16,16,0,0,0};
    case 1: return {16,0,16,16,16,16,256};
    case 2: return {16,16,16,16,32,32,512};
    case 3: return {32,0,16,32,48,48,768};
    case 4: return {32,32,16,16,64,80,1280};
    case 5: return {48,0,16,48,80,96,1536};
    default: return {48,48,16,16,96,144,2304};
    }
}
// Owner-parallel B=16 double-buffered banded score layout within one KV256 record.
// Requires RunValuePanels (frees Value::Drv) and ExtractRhDiag (frees Key::Band) first.
__aicore__ inline ScoreInputs Banded16Products(const Layout &l,uint64_t record,
                                               uint32_t bi,uint32_t slot) {
    const auto sp=GetBand16Spec(bi);
    const uint64_t rk=record+l.Offset(Key::Rk),dw=record+l.Offset(Key::Dw);
    const uint64_t kb=record+l.Offset(Key::Band),rv=record+l.Offset(Value::Rv);
    const uint64_t drv=record+l.Offset(Value::Drv),sr=record+l.Offset(Score::Rkk);
    const uint64_t sd=record+l.Offset(Score::Da),vdo=record+l.Offset(Value::Do);
    const uint64_t qBytes=uint64_t(sp.qOff)*256ULL,kBytes=uint64_t(sp.kOff)*256ULL;
    const uint64_t dsOff=4ULL*(uint64_t(sp.query)*C+sp.key);
    ScoreInputs x{};
    x.ds={vdo+dsOff,C,1};
    x.dlBeta={vdo+16384ULL+dsOff,C,1};
    x.queryRows=sp.m;x.keyRows=sp.n;x.columns=64;
    if(slot==0) {
        x.qPlus={rk+qBytes,64,1};
        x.kPlus={rk+28672ULL+qBytes,64,1};
        x.kMinus={kb+kBytes,64,1};
        x.query={rv+qBytes,64,1};
        x.da={rv+28672ULL+qBytes,64,1};
        x.key={sr+kBytes,64,1};
        x.middle=x.key;
        x.rkk={kb+53248ULL+uint64_t(sp.rkkOff)*4ULL,sp.n,1};
    } else {
        x.qPlus={dw+qBytes,64,1};
        x.kPlus={dw+28672ULL+qBytes,64,1};
        x.kMinus={drv+kBytes,64,1};
        x.query={sd+qBytes,64,1};
        x.da={vdo+32768ULL+qBytes,64,1};
        if(bi<=4) x.key={drv+40960ULL+kBytes,64,1};
        else if(bi==5) x.key={kb+40960ULL,64,1};
        else x.key={sr+40960ULL,64,1};
        x.middle=x.key;
        if(bi<=4) x.rkk={dw+57344ULL+uint64_t(sp.rkkOff)*4ULL,sp.n,1};
        else if(bi==5) x.rkk={sr+45056ULL,sp.n,1};
        else x.rkk={dw+63488ULL,sp.n,1};
    }
    return x;
}
// Owner-parallel B=32 banded score layout for K in {64, 128}, V>=64 using
// generation-1 scratchBase (>=272 KiB per head; uses 192 KiB total).
__aicore__ inline ScoreInputs SmallBanded32Products(uint64_t scratchBase,uint32_t bi) {
    const uint32_t qRow=(bi==0)?0U:32U,kRow=(bi==2)?32U:0U;
    const uint64_t off=uint64_t(bi)*8192ULL,rkkOff=uint64_t(bi)*4096ULL;
    const uint64_t dsOff=4ULL*(uint64_t(qRow)*C+kRow);
    ScoreInputs x{};
    x.ds={scratchBase+212992ULL+dsOff,C,1};
    x.dlBeta={scratchBase+229376ULL+dsOff,C,1};
    x.queryRows=32;x.keyRows=32;x.columns=64;
    x.qPlus={scratchBase+off,64,1};
    x.kPlus={scratchBase+24576ULL+off,64,1};
    x.kMinus={scratchBase+49152ULL+off,64,1};
    x.query={scratchBase+73728ULL+off,64,1};
    x.da={scratchBase+98304ULL+off,64,1};
    x.key={scratchBase+122880ULL+off,64,1};
    x.middle=x.key;
    x.rkk={scratchBase+147456ULL+rkkOff,32,1};
    return x;
}
// Owner-parallel B=16 banded score layout for K in {64, 128}, V>=64 using the
// unused generation-1 record (>=272 KiB per head) as scratch.
__aicore__ inline ScoreInputs SmallBanded16Products(uint64_t scratchBase,uint32_t bi) {
    const auto sp=GetBand16Spec(bi);
    const uint64_t qBytes=uint64_t(sp.qOff)*256ULL,kBytes=uint64_t(sp.kOff)*256ULL;
    const uint64_t dsOff=4ULL*(uint64_t(sp.query)*C+sp.key);
    ScoreInputs x{};
    x.ds={scratchBase+212992ULL+dsOff,C,1};
    x.dlBeta={scratchBase+229376ULL+dsOff,C,1};
    x.queryRows=sp.m;x.keyRows=sp.n;x.columns=64;
    x.qPlus={scratchBase+qBytes,64,1};
    x.kPlus={scratchBase+28672ULL+qBytes,64,1};
    x.kMinus={scratchBase+57344ULL+kBytes,64,1};
    x.query={scratchBase+98304ULL+qBytes,64,1};
    x.da={scratchBase+126976ULL+qBytes,64,1};
    x.key={scratchBase+155648ULL+kBytes,64,1};
    x.middle=x.key;
    x.rkk={scratchBase+196608ULL+uint64_t(sp.rkkOff)*4ULL,sp.n,1};
    return x;
}
__aicore__ inline ScoreInputs BandProducts(const Layout &l,uint64_t record,const Band &b) {
    const uint32_t pitch=Pad16(b.n);
    return {{record+l.Offset(Value::Rv),pitch,1},{record+l.Offset(Value::Rv)+Pad16(b.m)*pitch*4,pitch,1},
            {record+l.Offset(Key::Rk),64,1},{record+l.Offset(Key::Dw),64,1},
            {record+l.Offset(Key::Dkg),64,1},
            {record+l.Offset(Score::Query),64,1},{record+l.Offset(Score::Key),64,1},
            {record+l.Offset(Score::Da),64,1},{record+l.Offset(Score::Middle),64,1},
            {record+l.Offset(Score::Rkk),64,1},b.m,b.n,b.d};
}
// F5 has retired these source planes. The two compact slots occupy distinct
// 16 KiB slices within the owner's existing record; Dq/Dk/Dg and Dl stay live.
__aicore__ inline ScoreInputs CompactBandProducts(const Layout &l,uint64_t record,
                                                  const Band &b,uint32_t slot) {
    auto x=BandProducts(l,record,b);
    if(slot==0) {
        x.qPlus={record+l.Offset(Key::Rk),64,1};
        x.kPlus={record+l.Offset(Key::Dw),64,1};
        x.kMinus={record+l.Offset(Key::Dkg),64,1};
    } else {
        x.qPlus={record+l.Offset(Key::Drk),64,1};
        x.kPlus={record+l.Offset(Key::Band),64,1};
        x.kMinus={record+l.Offset(Value::Drv),64,1};
        x.query={record+l.Offset(Key::Rk)+16384,64,1};
        x.key={record+l.Offset(Key::Dw)+16384,64,1};
        x.da={record+l.Offset(Key::Dkg)+16384,64,1};
        x.middle={record+l.Offset(Key::Drk)+16384,64,1};
        x.rkk={record+l.Offset(Key::Band)+16384,64,1};
    }
    return x;
}
// G02 full-C64 panel route. Every alias has retired before F5 except
// Drk/Dkg/Drv, which remain untouched until their final direct consumer.
__aicore__ inline ScoreInputs PanelBandProducts(const Layout &l,uint64_t record,
                                                const Band &b,uint32_t slot) {
    auto x=BandProducts(l,record,b);
    const uint64_t rk=record+l.Offset(Key::Rk),dw=record+l.Offset(Key::Dw);
    const uint64_t band=record+l.Offset(Key::Band),rv=record+l.Offset(Value::Rv);
    if(slot==0) {
        x.qPlus={rk,64,1};x.kPlus={rk+16384,64,1};
        x.kMinus={rk+32768,64,1};
        x.query={record+l.Offset(Score::Query),64,1};
        x.key={record+l.Offset(Score::Key),64,1};
        x.da={record+l.Offset(Score::Da),64,1};
        x.middle={record+l.Offset(Score::Middle),64,1};
        x.rkk={record+l.Offset(Score::Rkk),64,1};
    } else {
        x.qPlus={dw+16384,64,1};x.kPlus={dw+32768,64,1};
        x.kMinus={dw+49152,64,1};
        x.query={band+32768,64,1};x.key={band+49152,64,1};
        x.da={rv,64,1};x.middle={rv+16384,64,1};
        x.rkk={rv+32768,64,1};
    }
    return x;
}
__aicore__ inline ScoreMergeInputs PanelBandMerge(const Layout &l,uint64_t record,
                                                  const Band &b,float base,uint32_t slot) {
    const auto x=PanelBandProducts(l,record,b,slot);
    const uint64_t ep=slot?record+l.Offset(Key::Band):record+l.Offset(Key::Rk)+49152;
    const uint64_t em=slot?record+l.Offset(Key::Band)+16384:record+l.Offset(Key::Dw);
    return {x.qPlus,x.kPlus,x.kMinus,{ep,64,1},{em,64,1},
        {record+l.Offset(Key::Dq),l.kp,1},{record+l.Offset(Key::Dk),l.kp,1},
        {record+l.Offset(Key::Dg),l.kp,1},x.query,x.key,x.da,x.middle,
        b.query,b.key,b.column,b.m,b.n,b.d,base};
}
__aicore__ inline ScoreMergeInputs BandMerge(const Layout &l,uint64_t record,const Band &b,float base,
                                              uint32_t slot=0,bool compact=false) {
    auto x=compact?CompactBandProducts(l,record,b,slot):BandProducts(l,record,b);
    const Matrix expPlus=compact ? Matrix{record+l.Offset(slot?Value::Drv:Value::Rv)+
        (slot?16384:0),64,1} : Matrix{record+l.Offset(Key::Drk),64,1};
    const Matrix expMinus=compact ? Matrix{record+l.Offset(slot?Value::Drv:Value::Rv)+
        (slot?32768:16384),64,1} : Matrix{record+l.Offset(Key::Band),64,1};
    return {x.qPlus,x.kPlus,x.kMinus,expPlus,expMinus,
            {record+l.Offset(Key::Dq),l.kp,1},
            {record+l.Offset(Key::Dk),l.kp,1},{record+l.Offset(Key::Dg),l.kp,1},
            x.query,x.key,x.da,x.middle,
            b.query,b.key,b.column,b.m,b.n,b.d,base};
}
// F5 has consumed Rk/Dw/Drk/Dkg and Rv/Drv before these addresses are reused.
// Scalar planes share retired Rv/Drv. Full C64 bands require Vp>=64;
// smaller V and raw-gate paths use C16 bands. Factors fit each key plane.
class ScoreBand {
    using F=AscendC::LocalTensor<float>;
    F s_;
    F sourceCache_;
    uint32_t lane_;
    uint32_t sourceColumn_=0,sourceRows_=0;
    bool sourceCached_=false;
    bool kv256_=false;
    __aicore__ inline void Read(F dst,Matrix src,uint32_t row,uint32_t col,uint32_t rows,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src.address));
        DataCopyExtParams cp{uint16_t(rows),n*4,(src.rowStride-n)*4,(pitch-Pad8(n))/8,0};
        DataCopyPadExtParams<float> pad{true,0,uint8_t(Pad8(n)-n),0.f};
        DataCopyPad(dst,gm[uint64_t(row)*src.rowStride+col],cp,pad);
    }
    __aicore__ inline void Write(F src,Matrix dst,uint32_t row,uint32_t col,uint32_t rows,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst.address));
        DataCopyExtParams cp{uint16_t(rows),n*4,(pitch-Pad8(n))/8,(dst.rowStride-n)*4,0};
        DataCopyPad(gm[uint64_t(row)*dst.rowStride+col],src,cp);
    }
    __aicore__ inline void Ready() {
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
    }
public:
    __aicore__ inline void Init(F scratch,bool kv256=false) {s_=scratch;lane_=AscendC::GetSubBlockIdx();kv256_=kv256;}
    __aicore__ inline void SetVirtualHalf(uint32_t half) {lane_=half;}
    __aicore__ inline void DisableSources() {sourceCached_=false;}
    // F6 visits several score bands for the same 64-row feature column.
    // Cache the unscaled FP32 q/k/G source once per lane; factors still get
    // their distinct per-band anchor and all existing safety checks.
    __aicore__ inline void CacheSources(F cache,Matrix q,Matrix k,Matrix g,
        uint32_t rows,uint32_t column,uint32_t width) {
        using namespace AscendC;
        sourceCached_=false;
        if(rows!=64 || width!=64)return;
        sourceCache_=cache;sourceColumn_=column;sourceRows_=rows;
        const uint32_t start=lane_*32;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(sourceCache_,q,0,column+start,rows,32,32);
        Read(sourceCache_[2048],k,0,column+start,rows,32,32);
        Read(sourceCache_[4096],g,0,column+start,rows,32,32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        sourceCached_=true;
    }
    __aicore__ inline bool DiagonalSafe(const Band &b,Matrix g,float base) {
        using namespace AscendC;
        auto values=s_,ref=s_[4096],maximum=s_[4160],reduce=s_[4224];
        if(b.d<64)Duplicate(s_,0.f,4224);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(values,g,b.query,b.column,b.m,b.d,64);
        if(b.m==16) {
            Read(ref,g,b.query,b.column,1,b.d,64);
            Read(maximum,g,b.query+b.m-1,b.column,1,b.d,64);
        } else {
            Read(ref,g,b.query+b.m/2,b.column,1,b.d,64);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if(b.m==16) {
            Add(ref,ref,maximum,64);PipeBarrier<PIPE_V>();
            Muls(ref,ref,0.5f,64);PipeBarrier<PIPE_V>();
        }
        Sub(values,values,ref,uint64_t(64),uint8_t(b.m),{1,1,1,8,8,0});PipeBarrier<PIPE_V>();
        Muls(values,values,base,b.m*64);PipeBarrier<PIPE_V>();
        auto absolute=s_[6144];
        Abs(absolute,values,b.m*64);PipeBarrier<PIPE_V>();
        ReduceMax(maximum,absolute,reduce,b.m*64,false);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float largest=maximum.GetValue(0);
        const uint32_t half=Pad16(b.d)/2,start=lane_*half;
        const uint32_t n=b.d>start?(b.d-start<half?b.d-start:half):0;
        auto ep=s_[6144],em=s_[8192];
        if(n<32) {Duplicate(ep,0.f,2048);PipeBarrier<PIPE_V>();}
        if(n)Adds(ep,values[start],0.f,uint64_t(n),uint8_t(b.m),{1,1,4,8});
        PipeBarrier<PIPE_V>();Muls(em,ep,-1.f,b.m*32);PipeBarrier<PIPE_V>();
        return largest==largest && largest<=38.f;
    }
    // A physical AIV owns one head and publishes both safety words for that
    // head. The other AIV independently publishes its own owner predicate.
    __aicore__ inline bool ProbeFull(const Band &b,Matrix gate,float base,uint64_t exchange,bool publish=true) {
        using namespace AscendC;
        const bool safe=DiagonalSafe(b,gate,base);
        if(!publish)return safe;
        auto words=s_[10432];
        Duplicate(words,safe?1.f:0.f,16);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(words,{exchange,16,1},0,0,1,16,16);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        Ready();return safe;
    }
    __aicore__ inline void PublishSafe(bool safe,uint64_t exchange) {
        using namespace AscendC;
        auto words=s_[10432];
        Duplicate(words,safe?1.f:0.f,16);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(words,{exchange,16,1},0,0,1,16,16);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        Ready();
    }
    __aicore__ inline void PrepareScalars(const Layout &l,uint64_t record,uint32_t rows,Matrix ds,uint64_t beta) {
        using namespace AscendC;
        const uint32_t half=(rows+1)/2,start=lane_*half,count=rows>start?(rows-start<half?rows-start:half):0;
        if(!count)return;
        auto sr=s_,lr=s_[2048],br=s_[4096],bc=s_[4160];
        Duplicate(s_,0.f,4672);SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(sr,ds,start,0,count,rows,64);
        Read(lr,{record+l.Offset(Score::Dl),64,1},start,0,count,rows,64);
        Read(br,{beta,64,1},0,start,1,count,64);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Brcb(bc,br,uint8_t((count+7)/8),{1,8});PipeBarrier<PIPE_V>();
        Mul(lr,lr,bc,uint64_t(64),uint8_t(count),{1,1,0,8,8,1});PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<count;++r) {
            const uint32_t valid=start+r+1;
            if(valid<64) {uint64_t mask[2]={~((1ULL<<valid)-1),0};Duplicate(sr[r*64],0.f,mask,1,1,8);}
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(sr,{record+l.Offset(Value::Do),64,1},start,0,count,64,64);
        Write(lr,{record+l.Offset(Value::Do)+C*C*4,64,1},start,0,count,64,64);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void PrepareSmallScalars(const Layout &l,uint64_t record,uint64_t scratchBase,
                                               Matrix ds,uint64_t beta) {
        using namespace AscendC;
        const uint32_t start=lane_*32U;
        auto sr=s_,lr=s_[2048],br=s_[4096],bc=s_[4160];
        Duplicate(s_,0.f,4672);SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(sr,ds,start,0,32,64,64);
        Read(lr,{record+l.Offset(Score::Dl),64,1},start,0,32,64,64);
        Read(br,{beta,64,1},0,start,1,32,64);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Brcb(bc,br,4,{1,8});PipeBarrier<PIPE_V>();
        Mul(lr,lr,bc,uint64_t(64),uint8_t(32),{1,1,0,8,8,1});PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<32;++r) {
            const uint32_t valid=start+r+1;
            if(valid<64) {uint64_t mask[2]={~((1ULL<<valid)-1),0};Duplicate(sr[r*64],0.f,mask,1,1,8);}
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(sr,{scratchBase+212992ULL,64,1},start,0,32,64,64);
        Write(lr,{scratchBase+229376ULL,64,1},start,0,32,64,64);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void PrepareSmallBanded32(uint64_t scratchBase,uint32_t column,
        Matrix q,Matrix k,Matrix g,float base) {
        using namespace AscendC;
        const uint32_t start=lane_*32;
        auto qv=s_,kv=s_[2048],gv=s_[4096];
        auto ep=s_[6144],em=s_[9216],qp=s_[12288];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(qv,q,0,column+start,64,32,32);
        Read(kv,k,0,column+start,64,32,32);
        Read(gv,g,0,column+start,64,32,32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Sub(ep,      gv,       gv[16*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(ep[1024],gv[32*32],gv[32*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(ep[2048],gv[32*32],gv[48*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(em,      gv[16*32],gv,       uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        Sub(em[1024],gv[32*32],gv,       uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        Sub(em[2048],gv[48*32],gv[32*32],uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        PipeBarrier<PIPE_V>();
        Muls(ep,ep,base,6144);PipeBarrier<PIPE_V>();
        Exp(ep,ep,6144);PipeBarrier<PIPE_V>();
        Mul(qp,      qv,       ep,      1024);
        Mul(qp[1024],qv[1024], ep[1024],1024);
        Mul(qp[2048],qv[1024], ep[2048],1024);
        Mul(ep,      kv,       ep,      1024);
        Mul(ep[1024],kv[1024], ep[1024],1024);
        Mul(ep[2048],kv[1024], ep[2048],1024);
        Mul(em,      kv,       em,      1024);
        Mul(em[1024],kv,       em[1024],1024);
        Mul(em[2048],kv[1024], em[2048],1024);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const auto x0=SmallBanded32Products(scratchBase,0);
        Write(qp,x0.qPlus,0,start,96,32,32);
        Write(ep,x0.kPlus,0,start,96,32,32);
        Write(em,x0.kMinus,0,start,96,32,32);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void BetaSmallBanded32(const Layout &l,uint64_t record,uint64_t scratchBase,
                                             uint64_t betaPartial) {
        using namespace AscendC;
        auto a=s_,d=s_[1024],sum=s_[2048],acc=s_[2112],prior=s_[2176];
        Duplicate(acc,0.f,64);PipeBarrier<PIPE_V>();
        for(uint32_t bi=0;bi<3;++bi) {
            const uint32_t qRow=(bi==0)?0U:32U,kRow=(bi==2)?32U:0U;
            const auto x=SmallBanded32Products(scratchBase,bi);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(a,x.rkk,0,0,32,32,32);
            Read(d,{record+l.Offset(Score::Dl),64,1},qRow,kRow,32,32,32);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(a,a,d,1024);PipeBarrier<PIPE_V>();
            WholeReduceSum(sum,a,32,32,1,1,4);PipeBarrier<PIPE_V>();
            Add(acc[qRow],acc[qRow],sum,32);PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(prior,{betaPartial,64,1},0,0,1,64,64);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(prior,prior,acc,64);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(prior,{betaPartial,64,1},0,0,1,64,64);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    __aicore__ inline void PrepareSmallBanded16(uint64_t scratchBase,uint32_t column,
        Matrix q,Matrix k,Matrix g,float base) {
        using namespace AscendC;
        const uint32_t start=lane_*32;
        auto qv=s_,kv=s_[2048],gv=s_[4096];
        auto ep=s_[6144],em=s_[7680],qp=s_[9216],kp=s_[10752],km=s_[12288];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(qv,q,0,column+start,64,32,32);
        Read(kv,k,0,column+start,64,32,32);
        Read(gv,g,0,column+start,64,32,32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t bi=0;bi<7;++bi) {
            const auto sp=GetBand16Spec(bi);
            const uint32_t qElems=sp.m*32U,kElems=sp.n*32U;
            if(sp.query==sp.key) {
                auto ref=s_[13824];
                Add(ref,gv[sp.query*32U],gv[(sp.query+15U)*32U],32);PipeBarrier<PIPE_V>();
                Muls(ref,ref,0.5f,32);PipeBarrier<PIPE_V>();
                Sub(ep,gv[sp.query*32U],ref,uint64_t(32),uint8_t(sp.m),{1,1,1,4,4,0});
                Sub(em,ref,gv[sp.key*32U],uint64_t(32),uint8_t(sp.n),{1,1,1,4,0,4});
            } else {
                Sub(ep,gv[sp.query*32U],gv[sp.query*32U],uint64_t(32),uint8_t(sp.m),{1,1,1,4,4,0});
                Sub(em,gv[sp.query*32U],gv[sp.key*32U],uint64_t(32),uint8_t(sp.n),{1,1,1,4,0,4});
            }
            PipeBarrier<PIPE_V>();
            Muls(ep,ep,base,qElems);Muls(em,em,base,kElems);
            PipeBarrier<PIPE_V>();
            Exp(ep,ep,qElems);Exp(em,em,kElems);
            PipeBarrier<PIPE_V>();
            Mul(qp,qv[sp.query*32U],ep,qElems);
            Mul(kp,kv[sp.query*32U],ep,qElems);
            Mul(km,kv[sp.key*32U],em,kElems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            const auto x=SmallBanded16Products(scratchBase,bi);
            Write(qp,x.qPlus,0,start,sp.m,32,32);
            Write(kp,x.kPlus,0,start,sp.m,32,32);
            Write(km,x.kMinus,0,start,sp.n,32,32);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    __aicore__ inline void BetaSmallBanded16(const Layout &l,uint64_t record,uint64_t scratchBase,
                                             uint64_t betaPartial) {
        using namespace AscendC;
        auto a=s_,d=s_[1024],sum=s_[2048],acc=s_[2112],prior=s_[2176];
        Duplicate(acc,0.f,64);PipeBarrier<PIPE_V>();
        for(uint32_t bi=0;bi<7;++bi) {
            const auto sp=GetBand16Spec(bi);
            const auto x=SmallBanded16Products(scratchBase,bi);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(a,x.rkk,0,0,sp.m,sp.n,64);
            Read(d,{record+l.Offset(Score::Dl),64,1},sp.query,sp.key,sp.m,sp.n,64);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(a,a,d,uint64_t(sp.n),uint8_t(sp.m),{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
            WholeReduceSum(sum,a,sp.n,sp.m,1,1,8);PipeBarrier<PIPE_V>();
            Add(acc[sp.query],acc[sp.query],sum,sp.m);PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(prior,{betaPartial,64,1},0,0,1,64,64);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(prior,prior,acc,64);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(prior,{betaPartial,64,1},0,0,1,64,64);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    // Batched B=32 factor preparation: 3 contiguous 64x32 reads, ONE batched Muls+Exp
    // for all 3 bands (6144 floats), and 3 contiguous 96x32 writes with ONE MTE3 drain.
    __aicore__ inline void PrepareBanded32(const Layout &l,uint64_t record,uint32_t column,
        Matrix q,Matrix k,Matrix g,float base,uint32_t slot) {
        using namespace AscendC;
        const uint32_t start=lane_*32;
        auto qv=s_,kv=s_[2048],gv=s_[4096];
        auto ep=s_[6144],em=s_[9216],qp=s_[12288];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(qv,q,0,column+start,64,32,32);
        Read(kv,k,0,column+start,64,32,32);
        Read(gv,g,0,column+start,64,32,32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Sub(ep,      gv,       gv[16*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(ep[1024],gv[32*32],gv[32*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(ep[2048],gv[32*32],gv[48*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(em,      gv[16*32],gv,       uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        Sub(em[1024],gv[32*32],gv,       uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        Sub(em[2048],gv[48*32],gv[32*32],uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        PipeBarrier<PIPE_V>();
        Muls(ep,ep,base,6144);PipeBarrier<PIPE_V>();
        Exp(ep,ep,6144);PipeBarrier<PIPE_V>();
        Mul(qp,      qv,       ep,      1024);
        Mul(qp[1024],qv[1024], ep[1024],1024);
        Mul(qp[2048],qv[1024], ep[2048],1024);
        Mul(ep,      kv,       ep,      1024);
        Mul(ep[1024],kv[1024], ep[1024],1024);
        Mul(ep[2048],kv[1024], ep[2048],1024);
        Mul(em,      kv,       em,      1024);
        Mul(em[1024],kv,       em[1024],1024);
        Mul(em[2048],kv[1024], em[2048],1024);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const auto x0=Banded32Products(l,record,0,slot);
        Write(qp,x0.qPlus,0,start,96,32,32);
        Write(ep,x0.kPlus,0,start,96,32,32);
        Write(em,x0.kMinus,0,start,96,32,32);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void BetaStashBanded32(const Layout &l,uint64_t record,
                                             F stash,uint32_t columnIndex,uint32_t slot) {
        using namespace AscendC;
        auto a=s_,d=s_[2048],sum=s_[4096];
        if(lane_==0) {
            const auto x0=Banded32Products(l,record,0,slot);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(a,x0.rkk,0,0,32,32,32);
            Read(d,{record+l.Offset(Score::Dl),64,1},0,0,32,32,32);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(a,a,d,1024);PipeBarrier<PIPE_V>();
            WholeReduceSum(sum,a,32,32,1,1,4);PipeBarrier<PIPE_V>();
            Adds(stash[columnIndex*128U],sum,0.f,32);PipeBarrier<PIPE_V>();
        } else {
            const auto x1=Banded32Products(l,record,1,slot);
            const auto x2=Banded32Products(l,record,2,slot);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(a,      x1.rkk,0,0,32,32,32);
            Read(a[1024],x2.rkk,0,0,32,32,32);
            Read(d,      {record+l.Offset(Score::Dl),64,1},32,0,32,32,32);
            Read(d[1024],{record+l.Offset(Score::Dl),64,1},32,32,32,32,32);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(a,a,d,2048);PipeBarrier<PIPE_V>();
            Add(a,a,a[1024],1024);PipeBarrier<PIPE_V>();
            WholeReduceSum(sum,a,32,32,1,1,4);PipeBarrier<PIPE_V>();
            Adds(stash[columnIndex*128U+64U+32U],sum,0.f,32);PipeBarrier<PIPE_V>();
        }
    }
    // Owner-parallel B=16 banded factor preparation for one 64-col panel (one 32-col half):
    // reads q, k, g ONCE each (24 KiB), emits qPlus/kPlus/kMinus for all 7 bands (48 KiB),
    // zero expPlus/expMinus GM writes.
    __aicore__ inline void PrepareBanded16(const Layout &l,uint64_t record,uint32_t column,
        Matrix q,Matrix k,Matrix g,float base,uint32_t slot) {
        using namespace AscendC;
        const uint32_t start=lane_*32;
        auto qv=s_,kv=s_[2048],gv=s_[4096];
        auto ep=s_[6144],em=s_[7680],qp=s_[9216],kp=s_[10752],km=s_[12288];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(qv,q,0,column+start,64,32,32);
        Read(kv,k,0,column+start,64,32,32);
        Read(gv,g,0,column+start,64,32,32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t bi=0;bi<7;++bi) {
            const auto sp=GetBand16Spec(bi);
            const uint32_t refRow=(sp.query==sp.key)?(sp.query+8U):sp.query;
            const uint32_t qElems=sp.m*32U,kElems=sp.n*32U;
            Sub(ep,gv[sp.query*32U],gv[refRow*32U],uint64_t(32),uint8_t(sp.m),{1,1,1,4,4,0});
            Sub(em,gv[refRow*32U],gv[sp.key*32U],uint64_t(32),uint8_t(sp.n),{1,1,1,4,0,4});
            PipeBarrier<PIPE_V>();
            Muls(ep,ep,base,qElems);Muls(em,em,base,kElems);
            PipeBarrier<PIPE_V>();
            Exp(ep,ep,qElems);Exp(em,em,kElems);
            PipeBarrier<PIPE_V>();
            Mul(qp,qv[sp.query*32U],ep,qElems);
            Mul(kp,kv[sp.query*32U],ep,qElems);
            Mul(km,kv[sp.key*32U],em,kElems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            const auto x=Banded16Products(l,record,bi,slot);
            Write(qp,x.qPlus,0,start,sp.m,32,32);
            Write(kp,x.kPlus,0,start,sp.m,32,32);
            Write(km,x.kMinus,0,start,sp.n,32,32);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    __aicore__ inline void BetaStashBanded16(const Layout &l,uint64_t record,
                                             F stash,uint32_t columnIndex,uint32_t slot) {
        using namespace AscendC;
        auto a=s_,d=s_[1024],sum=s_[2048];
        const uint32_t bStart=lane_==0?0U:3U,bEnd=lane_==0?3U:7U;
        for(uint32_t bi=bStart;bi<bEnd;++bi) {
            const auto sp=GetBand16Spec(bi);
            const auto x=Banded16Products(l,record,bi,slot);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(a,x.rkk,0,0,sp.m,sp.n,64);
            Read(d,{record+l.Offset(Score::Dl),64,1},sp.query,sp.key,sp.m,sp.n,64);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(a,a,d,uint64_t(sp.n),uint8_t(sp.m),{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
            WholeReduceSum(sum,a,sp.n,sp.m,1,1,8);PipeBarrier<PIPE_V>();
            auto dst=stash[columnIndex*128U+lane_*64U+sp.query];
            Add(dst,dst,sum,sp.m);PipeBarrier<PIPE_V>();
        }
    }
    // reads q, k, g once each (24 KiB vs 40 KiB) and writes only qPlus, kPlus, kMinus
    // (24 KiB vs 40 KiB), omitting expPlus/expMinus since merged score recomputes them
    // from UB-resident g.
    __aicore__ inline void PreparePanel(const Layout &l,uint64_t record,const Band &b,
        Matrix q,Matrix k,Matrix g,float base,uint32_t slot) {
        using namespace AscendC;
        const uint32_t start=lane_*32;
        auto qv=s_,kv=s_[2048],gv=s_[4096],ep=s_[6144],em=s_[8192],km=s_[10240];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(qv,q,0,b.column+start,64,32,32);
        Read(kv,k,0,b.column+start,64,32,32);
        Read(gv,g,0,b.column+start,64,32,32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Sub(ep,gv,gv[32*32],uint64_t(32),uint8_t(64),{1,1,1,4,4,0});PipeBarrier<PIPE_V>();
        Muls(ep,ep,base,2048);PipeBarrier<PIPE_V>();
        Muls(em,ep,-1.f,2048);PipeBarrier<PIPE_V>();
        Exp(ep,ep,2048);Exp(em,em,2048);PipeBarrier<PIPE_V>();
        Mul(qv,qv,ep,2048);Mul(km,kv,em,2048);Mul(kv,kv,ep,2048);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const auto x=PanelBandProducts(l,record,b,slot);
        Write(qv,x.qPlus,0,start,64,32,32);
        Write(kv,x.kPlus,0,start,64,32,32);
        Write(km,x.kMinus,0,start,64,32,32);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline bool Prepare(const Layout &l,uint64_t record,const Band &b,
        Matrix q,Matrix k,Matrix g,Matrix ds,uint64_t beta,uint64_t exchange,float base,uint64_t sourceRecord=0,
        bool knownSafe=false,bool cachedScalars=false,bool replicatePredicate=false,bool omitMergeExp=false,
        bool compact=false,uint32_t slot=0,bool publishReady=true,bool panel=false) {
        using namespace AscendC;
        auto qv=s_,kv=s_[2048],km=s_[4096],ep=s_[6144],em=s_[8192];
        auto ref=s_[10240],tmp=s_[10304],reduce=s_[10368],small=s_[10432];
        const uint32_t half=Pad16(b.d)/2,start=lane_*half;
        const uint32_t n=b.d>start?(b.d-start<half?b.d-start:half):0;
        const bool cached=sourceCached_ && b.column==sourceColumn_ && b.d==64 && n==32 &&
            b.query+b.m<=sourceRows_ && b.key+b.n<=sourceRows_;
        bool localSafe=replicatePredicate?DiagonalSafe(b,g,base):true;
        // Full 32-column lanes overwrite every live operand before use.
        if(n<32)Duplicate(s_,0.f,replicatePredicate?6144:10496);
        PipeBarrier<PIPE_V>();
        if(n) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if(cached) {
                Adds(qv,sourceCache_[b.query*32],0.f,b.m*32);
                Adds(kv,sourceCache_[2048+b.query*32],0.f,b.m*32);
                Adds(km,sourceCache_[2048+b.key*32],0.f,b.n*32);
                if(!replicatePredicate) {
                    Adds(ep,sourceCache_[4096+b.query*32],0.f,b.m*32);
                    Adds(em,sourceCache_[4096+b.key*32],0.f,b.n*32);
                    const uint32_t referenceRow=b.query==b.key?b.query+b.m/2:b.query;
                    Adds(ref,sourceCache_[4096+referenceRow*32],0.f,32);
                }
                PipeBarrier<PIPE_V>();
            } else {
                Read(qv,q,b.query,b.column+start,b.m,n,32);
                Read(kv,k,b.query,b.column+start,b.m,n,32);
                Read(km,k,b.key,b.column+start,b.n,n,32);
                if(!replicatePredicate) {
                    Read(ep,g,b.query,b.column+start,b.m,n,32);
                    Read(em,g,b.key,b.column+start,b.n,n,32);
                    const uint32_t referenceRow=b.query==b.key?b.query+b.m/2:b.query;
                    Read(ref,g,referenceRow,b.column+start,1,n,32);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            if(!replicatePredicate) {
            Sub(ep,ep,ref,uint64_t(32),uint8_t(b.m),{1,1,1,4,4,0});
            Sub(em,ref,em,uint64_t(32),uint8_t(b.n),{1,1,1,4,0,4});
            PipeBarrier<PIPE_V>();
            Muls(ep,ep,base,b.m*32);Muls(em,em,base,b.n*32);
            PipeBarrier<PIPE_V>();
            }
            if(!knownSafe && !replicatePredicate) {
            ReduceMax(tmp,ep,reduce,b.m*32,false);PipeBarrier<PIPE_V>();
            ReduceMax(tmp[8],em,reduce,b.n*32,false);
            SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float a=tmp.GetValue(0),c=tmp.GetValue(8);
            localSafe=(a==a && c==c && a<=32.f && c<=32.f);
            }
        }
        bool safe=knownSafe || (replicatePredicate && localSafe);
        if(!knownSafe) {
        small.SetValue(0,localSafe?1.f:0.f);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        Write(small,{exchange,16,1},0,lane_*8,1,1,8);
        if(!replicatePredicate) {
        Ready();
        Read(small,{exchange,16,1},0,0,1,16,16);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        safe=small.GetValue(0)!=0.f && small.GetValue(8)!=0.f;
        }
        }
        if(n && safe) {
                Exp(ep,ep,b.m*32);Exp(em,em,b.n*32);PipeBarrier<PIPE_V>();
                Mul(qv,qv,ep,b.m*32);Mul(kv,kv,ep,b.m*32);Mul(km,km,em,b.n*32);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            auto x=panel?PanelBandProducts(l,record,b,slot):
                compact?CompactBandProducts(l,record,b,slot):BandProducts(l,record,b);
            auto merge=panel?PanelBandMerge(l,record,b,base,slot):
                BandMerge(l,record,b,base,slot,compact);
            Write(qv,x.qPlus,0,start,b.m,n,32);Write(kv,x.kPlus,0,start,b.m,n,32);
            Write(km,x.kMinus,0,start,b.n,n,32);
            if(!omitMergeExp) {
                Write(ep,merge.expPlus,0,start,b.m,n,32);
                Write(em,merge.expMinus,0,start,b.n,n,32);
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if(cachedScalars) {if(publishReady)Ready();return safe;}
        // Reuse the arena only after all factor stores have consumed it.
        const Matrix dl{(sourceRecord?sourceRecord:record)+l.Offset(Score::Dl),64,1};
        auto x=panel?PanelBandProducts(l,record,b,slot):
            compact?CompactBandProducts(l,record,b,slot):BandProducts(l,record,b);
        auto sr=s_,lr=s_[2048],br=s_[4096];
        const uint32_t rowHalf=(b.m+1)/2,rowStart=lane_*rowHalf;
        const uint32_t rowCount=b.m>rowStart?(b.m-rowStart<rowHalf?b.m-rowStart:rowHalf):0;
        if(rowCount) {
            Duplicate(sr,0.f,4160);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if(safe) {
                Read(sr,ds,b.query+rowStart,b.key,rowCount,b.n,64);
                Read(lr,dl,b.query+rowStart,b.key,rowCount,b.n,64);
                Read(br,{beta,64,1},0,b.query+rowStart,1,rowCount,64);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                auto betaBroadcast=br[64];
                Brcb(betaBroadcast,br,uint8_t((rowCount+7)/8),{1,8});PipeBarrier<PIPE_V>();
                Mul(lr,lr,betaBroadcast,uint64_t(64),uint8_t(rowCount),{1,1,0,8,8,1});
                PipeBarrier<PIPE_V>();
                for(uint32_t r=0;r<rowCount;++r) {
                    const uint32_t i=rowStart+r;
                    const uint32_t valid=b.query+i>=b.key?(b.query+i-b.key+1<b.n?b.query+i-b.key+1:b.n):0;
                    if(valid<64) {
                        uint64_t mask[2]={~((1ULL<<valid)-1),0};
                        Duplicate(sr[r*64],0.f,mask,1,1,8);
                    }
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            Write(sr,x.ds,rowStart,0,rowCount,x.ds.rowStride,64);
            Write(lr,x.dlBeta,rowStart,0,rowCount,x.dlBeta.rowStride,64);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        if(publishReady)Ready();return safe;
    }
    __aicore__ inline void Beta(const Layout &l,uint64_t record,const Band &b,uint64_t partial,
                                uint64_t sourceRecord=0,bool compact=false,uint32_t slot=0) {
        using namespace AscendC;
        auto a=s_,d=s_[2048],old=s_[4096],sum=s_[4160];
        const uint32_t half=(b.m+1)/2,start=lane_*half;
        const uint32_t count=b.m>start?(b.m-start<half?b.m-start:half):0;
        if(count) {
            // Read/reduce only the valid key columns; row padding is dead.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            const auto x=compact?CompactBandProducts(l,record,b,slot):BandProducts(l,record,b);
            Read(a,x.rkk,start,0,count,b.n,64);
            Read(d,{(sourceRecord?sourceRecord:record)+l.Offset(Score::Dl),64,1},b.query+start,b.key,count,b.n,64);
            Read(old,{partial+lane_*64*4,64,1},0,b.query+start,1,count,64);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(a,a,d,uint64_t(b.n),uint8_t(count),{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
            WholeReduceSum(sum,a,b.n,count,1,1,8);PipeBarrier<PIPE_V>();
            Add(old,old,sum,count);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            Write(old,{partial+lane_*64*4,64,1},0,b.query+start,1,count,64);
            // The next head reuses this arena on PIPE_V before its first load.
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    // The virtual feature half owns only its corresponding 32 token rows in
    // the score beta reduction. Caller zeros the complete 4x2x64 stash once.
    __aicore__ inline void BetaStash(const Layout &l,uint64_t record,const Band &b,
                                    F stash,uint32_t columnIndex,uint32_t slot) {
        using namespace AscendC;
        auto a=s_,d=s_[2048],sum=s_[4160];
        const uint32_t half=(b.m+1)/2,start=lane_*half;
        const uint32_t count=b.m>start?(b.m-start<half?b.m-start:half):0;
        if(!count)return;
        const auto x=PanelBandProducts(l,record,b,slot);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(a,x.rkk,start,0,count,b.n,64);
        Read(d,{record+l.Offset(Score::Dl),64,1},start,0,count,b.n,64);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Mul(a,a,d,uint64_t(b.n),uint8_t(count),{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
        WholeReduceSum(sum,a,b.n,count,1,1,8);PipeBarrier<PIPE_V>();
        Adds(stash[columnIndex*128+lane_*64+start],sum,0.f,count);
        PipeBarrier<PIPE_V>();
    }
};
} // namespace KDA::Arch22::Pipeline64
