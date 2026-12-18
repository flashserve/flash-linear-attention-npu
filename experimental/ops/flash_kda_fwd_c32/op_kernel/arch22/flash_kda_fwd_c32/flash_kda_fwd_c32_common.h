// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Shared Host metadata and per-configuration device contracts.
// Host sees only standard C++ declarations; no AscendC device dependency.
#ifndef FLASH_KDA_C32_HOST_CONTRACT_H
#define FLASH_KDA_C32_HOST_CONTRACT_H
#include <cstddef>
#include <cstdint>

// ==========================================================================
// Host/kernel tail layout contract
// ==========================================================================
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
namespace FlashKdaC32Tail {
constexpr uint64_t Ceil32(uint64_t n) {return n/32+(n%32!=0);}
constexpr uint64_t Align512(uint64_t n) {return (n+511)/512*512;}
// Pure layout shared by host sizing, device accesses and CPU bounds checks.
template<uint64_t Heads,uint64_t Sequences,uint64_t BaseBytes> struct Layout {
    static constexpr uint64_t H=Heads,S=Sequences;
    static_assert((Heads==4 || Heads==8) && (Sequences==1 || Sequences==3));
    static constexpr uint64_t Meta=Align512(BaseBytes),MetaBytes=1024;
    static constexpr uint64_t Q=0,K=8192*Heads,V=2*8192*Heads;
    static constexpr uint64_t G=3*8192*Heads,Beta=G+16384*Heads;
    static constexpr uint64_t Output=Beta+128*Heads,SequenceBytes=Output+8192*Heads;
    static constexpr uint64_t Sequence(uint64_t s) {return Meta+MetaBytes+s*SequenceBytes;}
    static constexpr uint64_t Bytes=Sequence(Sequences);
    static_assert(Meta%512==0 && SequenceBytes==49280*Heads && SequenceBytes%512==0);
};
} // namespace FlashKdaC32Tail


// ==========================================================================
// Host/kernel core plan contract
// ==========================================================================
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

// Shared by Host, device specializations and the independent CPU protocol test.
// Logical tasks/slots are independent of physical workers.
namespace FlashKdaC32Core {
enum class Family : uint64_t { H4Dense=1,H8Dense=2,H4Cu=3,H8Cu=4 };
constexpr uint64_t Version=1;
// Base UB layout: UbBytes=180KiB; packed gamma adds8KiB;
// dense gate-preindex adds128B. Compare live allocation to available capacity,
// not a nominal192KiB (the actual A3 query reports196352B, not196608B).
constexpr uint64_t RequiredUb=180*1024+8*1024+128;
struct Capabilities {
    uint64_t arch,aic,aiv,ub,l1,l0a,l0b,l0c;
};
struct Plan {
    uint64_t version,family,activeAic,scoreAic,consumerAic,prepareAiv,
        consumerAiv,valueBands,slots,logicalTasks,layoutId;
};
struct StateIO {uint64_t version,valueFirst,seedOffset,finalOffset;};
// Endpoint + packet ABI revision; the persistent numerical state is still BF16.
constexpr uint64_t StateIOVersion=2;
struct Packet {
    uint64_t heads,chunks,dual,hasInitial,exportState,sequences;
    int64_t cu[4];
    Plan plan;
    FlashKdaC32Core::StateIO state;
    uint64_t lowerBits,roundsOffset,metadataVersion,tokenBegin;
};
static_assert(sizeof(Plan)==88 && sizeof(Packet)==232 &&
    offsetof(Packet,cu)==48 && offsetof(Packet,plan)==80 && offsetof(Packet,state)==168 && offsetof(Packet,lowerBits)==200);

constexpr Plan Geometry(Family family,uint64_t active)
{
    const bool dense=family==Family::H4Dense || family==Family::H8Dense;
    const uint64_t heads=family==Family::H4Dense || family==Family::H4Cu ? 4:8;
    const uint64_t consumers=2*heads,producers=active-consumers;
    return {Version,uint64_t(family),active,producers,consumers,
        family==Family::H4Cu ? 2*producers:2*active,
        family==Family::H4Cu ? 2*consumers:0,dense?2U:1U,dense?8U:4U,
        dense?heads:3*heads,uint64_t(family)};
}
constexpr bool SupportedFamily(Family family) {
    return uint64_t(family)>=1 && uint64_t(family)<=4;
}
constexpr bool Fits(const Capabilities& c,uint64_t active)
{
    // Live peak includes packed gamma and128B gate-preindex scratch.
    // Zero/unknown capacities fail closed; ACL's UB=0 is not a capacity proof.
    return c.arch==2201 && (active==20 || active==24) && active<=c.aic &&
        2*active<=c.aiv && c.ub>=RequiredUb && c.l1>=200*1024 &&
        c.l0a>=64*1024 && c.l0b>=56*1024 && c.l0c>=128*1024;
}
inline bool Select(const Capabilities& c,Family family,uint64_t requested,Plan& plan)
{
    // No measured 24-worker policy yet. Resource availability alone never
    // promotes an unmeasured H/T combination. 24 is an explicit dev control.
    const uint64_t active=requested==0 ? 20:requested;
    if(!SupportedFamily(family) || !Fits(c,active))return false;
    plan=Geometry(family,active);return true;
}
template<Family F,uint32_t Active> struct StaticPlan {
    static_assert(SupportedFamily(F) && (Active==20 || Active==24));
    static constexpr auto Value=Geometry(F,Active);
    static constexpr uint32_t Producers=Value.scoreAic,Consumers=Value.consumerAic,
        Supply=Value.prepareAiv,Slots=Value.slots,Bands=Value.valueBands,
        Tasks=Value.logicalTasks;
    static_assert(Producers+Consumers==Active &&
        Value.prepareAiv+Value.consumerAiv==2*Active);
};
} // namespace FlashKdaC32Core


// ==========================================================================
// Host/kernel plan contract
// ==========================================================================
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

namespace FlashKdaC32Plan {
enum class Variant : uint32_t {
    None=0, H4DenseShort, H4DenseLong, H4CuShort, H4CuLong,
    H8Dense, H8CuShort, H8CuLong,
    H4DenseTailShort, H4DenseTailLong, H4CuTailShort, H4CuTailLong,
    H8DenseTail, H8CuTailShort, H8CuTailLong, H4General, H8General
};

// Only raw shape/sequence metadata; the kernel produces all mathematical data.
struct Config {
    uint64_t heads, chunks, dual, hasInitial, exportState, sequences;
    int64_t cu[4];
};
static_assert(offsetof(Config,cu)==48 && sizeof(Config)==80);

// The first generalized range includes partial chunks. Actual token/byte
// indices stay below signed32; virtual cu chunks add at most two ceil blocks.
// Every epoch remains at most1024. T=0 is handled before native dispatch.
// Short/long policy starts at the preserved eight-model boundary; new-length
// measurements, not an additional shape whitelist, determine later changes.
constexpr uint64_t MinTokens=1,MaxTokens=131072,ShortMaxTokens=16384;

inline Variant Select(uint64_t tokens,uint64_t heads,const int64_t* cu,size_t size)
{
    if (tokens<MinTokens || tokens>MaxTokens || (heads!=4 && heads!=8)) return Variant::None;
    // Capability validation is independent of the specialized three-stream
    // optimization. Every sequence is nonempty; total ceil chunks <= T.
    if(size!=0) {
        if(cu==nullptr || size<2 || size>tokens+1 || cu[0]!=0 || cu[size-1]!=int64_t(tokens))return Variant::None;
        for(size_t i=1;i<size;++i)if(cu[i]<=cu[i-1])return Variant::None;
    } else if(cu!=nullptr)return Variant::None;
    bool dense=size==0 && cu==nullptr;
    if (size==2 && cu!=nullptr && cu[0]==0 && cu[1]==static_cast<int64_t>(tokens)) dense=true;
    // CuSchedule/CuSplitSchedule map four/eight long streams and the two short
    // streams. Their exact Supported(a,b,n) contract is 0<a<b<=floor(n/2).
    // Aligned spans keep the exact old family; partial spans use virtual ceil
    // chunks plus real-token addressing in a distinct tail family.
    const bool three=size==4 && cu!=nullptr && cu[0]==0 &&
        cu[1]>0 && cu[1]<cu[2] && cu[2]<static_cast<int64_t>(tokens) &&
        cu[3]==static_cast<int64_t>(tokens);
    const bool varlen=three && FlashKdaC32Tail::Ceil32(cu[1])+FlashKdaC32Tail::Ceil32(cu[2]-cu[1])<=FlashKdaC32Tail::Ceil32(tokens-cu[2]);
    if (!dense && !varlen) return heads==4 ? Variant::H4General:Variant::H8General;
    const bool tail=tokens%32!=0 || (varlen && (cu[1]%32!=0 || cu[2]%32!=0));
    if (heads==4) {
        if (tail) {
            if (dense) return tokens<=ShortMaxTokens ? Variant::H4DenseTailShort : Variant::H4DenseTailLong;
            return tokens<=ShortMaxTokens ? Variant::H4CuTailShort : Variant::H4CuTailLong;
        }
        if (dense) return tokens<=ShortMaxTokens ? Variant::H4DenseShort : Variant::H4DenseLong;
        return tokens<=ShortMaxTokens ? Variant::H4CuShort : Variant::H4CuLong;
    }
    if (dense) return tail ? Variant::H8DenseTail : Variant::H8Dense;
    if (tail) return tokens<=ShortMaxTokens ? Variant::H8CuTailShort : Variant::H8CuTailLong;
    return tokens<=ShortMaxTokens ? Variant::H8CuShort : Variant::H8CuLong;
}

inline uint64_t WorkspaceBytes(Variant variant)
{
    switch (variant) {
        case Variant::H4DenseShort: case Variant::H4DenseLong: return 7502336;
        case Variant::H4CuShort: case Variant::H4CuLong: return 10453760;
        case Variant::H8Dense: return 14969856;
        case Variant::H8CuShort: case Variant::H8CuLong: return 20880896;
        case Variant::H4General:
        case Variant::H4DenseTailShort: case Variant::H4DenseTailLong: return FlashKdaC32Tail::Layout<4,1,7502336>::Bytes;
        case Variant::H4CuTailShort: case Variant::H4CuTailLong: return FlashKdaC32Tail::Layout<4,3,10453760>::Bytes;
        case Variant::H8General:
        case Variant::H8DenseTail: return FlashKdaC32Tail::Layout<8,1,14969856>::Bytes;
        case Variant::H8CuTailShort: case Variant::H8CuTailLong: return FlashKdaC32Tail::Layout<8,3,20880896>::Bytes;
        default: return 0;
    }
}

inline bool MakeConfig(Variant variant,uint64_t tokens,uint64_t heads,
    const int64_t* cu,size_t size,Config& config)
{
    if (variant==Variant::None || Select(tokens,heads,cu,size)!=variant) return false;
    config={heads,FlashKdaC32Tail::Ceil32(tokens),0,0,0,size ? size-1:1,{0,static_cast<int64_t>(tokens),0,0}};
    if(size) {
        config.chunks=0;
        for(size_t i=0;i+1<size;++i)config.chunks+=FlashKdaC32Tail::Ceil32(uint64_t(cu[i+1]-cu[i]));
        if(size==4 && variant!=Variant::H4General && variant!=Variant::H8General)
            for(size_t i=0;i<4;++i)config.cu[i]=cu[i];
    }
    return true;
}
} // namespace FlashKdaC32Plan

#endif // FLASH_KDA_C32_HOST_CONTRACT_H

#if defined(FLASH_KDA_C32_ROUTE)

// ==========================================================================
// Layout
// ==========================================================================
// Shared A2/A3 C32 buffer offsets, in bytes.
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t KiB = 1024;
constexpr uint32_t Chunk = 32;
constexpr uint32_t KeyDim = 128;
constexpr uint32_t ValueDim = 128;
constexpr uint32_t GroupChunks = 4;

// Each value head owns two independently recycled GM records. Fields may be
// released separately after their last asynchronous consumer has finished.
constexpr uint32_t P = 0;
// Each P field is a full 32x128 BF16 matrix; AIV0/1 write adjacent 4 KiB
// token halves. The same ordering is used by the two fixed L1 generations.
constexpr uint32_t QscoreP = P;
constexpr uint32_t KscorePlusP = P + 8 * KiB;
constexpr uint32_t KscoreMinusP = P + 16 * KiB;
constexpr uint32_t QplusP = P + 24 * KiB;
constexpr uint32_t KplusP = P + 32 * KiB;
constexpr uint32_t KresP = P + 40 * KiB;
constexpr uint32_t PFieldBytes = 8 * KiB;
constexpr uint32_t PHalfBytes = PFieldBytes / 2;
constexpr uint32_t MA = 48 * KiB;
constexpr uint32_t Ccorr = 52 * KiB;
constexpr uint32_t Score = 60 * KiB;
constexpr uint32_t D = 68 * KiB;
constexpr uint32_t Delta = 84 * KiB;
constexpr uint32_t State = 148 * KiB;
constexpr uint32_t RecordBytes = 180 * KiB;
constexpr uint32_t RecordCount = 2;

constexpr uint32_t QscoreL1 = 0;
constexpr uint32_t KscorePlusL1 = 16 * KiB;
constexpr uint32_t KscoreMinusL1 = 32 * KiB;
constexpr uint32_t QplusL1 = 48 * KiB;
constexpr uint32_t KplusL1 = 64 * KiB;
constexpr uint32_t KresL1 = 80 * KiB;
constexpr uint32_t ML1 = 96 * KiB;
constexpr uint32_t AL1 = 100 * KiB;
constexpr uint32_t CcorrL1 = 104 * KiB;
constexpr uint32_t YL1 = 120 * KiB;
constexpr uint32_t StateL1 = 136 * KiB;
constexpr uint32_t L1Bytes = 200 * KiB;

constexpr uint32_t StateUb = 0;
constexpr uint32_t VUb = 32 * KiB;
constexpr uint32_t MetadataUb = 40 * KiB;
constexpr uint32_t WorkUb = 44 * KiB;
constexpr uint32_t WorkSlotBytes = 68 * KiB;
constexpr uint32_t WorkSlots = 2;
constexpr uint32_t UbBytes = WorkUb + WorkSlots * WorkSlotBytes;

constexpr uint32_t E0L0C = 0;
constexpr uint32_t E1L0C = 16 * KiB;
constexpr uint32_t Short0L0C = 32 * KiB;
constexpr uint32_t Short1L0C = 48 * KiB;
constexpr uint32_t DeltaL0C = 64 * KiB;
constexpr uint32_t L0CBytes = 128 * KiB;

constexpr uint32_t Bank(uint32_t chunk) { return chunk & 1U; }
constexpr uint32_t S2Owner(uint32_t chunk) { return Bank(chunk); }
constexpr uint64_t RecordOffset(uint64_t valueHead, uint64_t chunk) {
    return (valueHead * RecordCount + Bank(static_cast<uint32_t>(chunk))) * RecordBytes;
}

static_assert(P + 48 * KiB == MA && MA + 4 * KiB == Ccorr);
static_assert(KresP + PFieldBytes == MA && PHalfBytes == 4 * KiB);
static_assert(Ccorr + 8 * KiB == Score && Score + 8 * KiB == D);
static_assert(D + 16 * KiB == Delta && Delta + 64 * KiB == State);
static_assert(State + 32 * KiB == RecordBytes);
static_assert(StateL1 + 2 * 32 * KiB == L1Bytes);
static_assert(UbBytes == 180 * KiB && UbBytes <= 192 * KiB);
static_assert(DeltaL0C + 64 * KiB == L0CBytes);
static_assert((RecordBytes & 255U) == 0);
} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Core Plan
// ==========================================================================
// Shared by Host, device specializations and the independent CPU protocol test.
// Logical tasks/slots are independent of physical workers.
namespace KdaC32Core {
enum class Family : uint64_t { H4Dense=1,H8Dense=2,H4Cu=3,H8Cu=4 };
constexpr uint64_t Version=1;
// Base UB layout: UbBytes=180KiB; packed gamma adds8KiB;
// dense gate-preindex adds128B. Compare live allocation to available capacity,
// not a nominal192KiB (the actual A3 query reports196352B, not196608B).
constexpr uint64_t RequiredUb=180*1024+8*1024+128;
struct Capabilities {
    uint64_t arch,aic,aiv,ub,l1,l0a,l0b,l0c;
};
struct Plan {
    uint64_t version,family,activeAic,scoreAic,consumerAic,prepareAiv,
        consumerAiv,valueBands,slots,logicalTasks,layoutId;
};
struct Packet {
    uint64_t heads,chunks,dual,hasInitial,exportState,sequences;
    int64_t cu[4];
    Plan plan;
    FlashKdaC32Core::StateIO state;
    uint64_t lowerBits,roundsOffset,metadataVersion,tokenBegin;
};
static_assert(sizeof(Plan)==88 && sizeof(Packet)==232 &&
    offsetof(Packet,cu)==48 && offsetof(Packet,plan)==80 && offsetof(Packet,state)==168 && offsetof(Packet,lowerBits)==200);

constexpr Plan Geometry(Family family,uint64_t active)
{
    const bool dense=family==Family::H4Dense || family==Family::H8Dense;
    const uint64_t heads=family==Family::H4Dense || family==Family::H4Cu ? 4:8;
    const uint64_t consumers=2*heads,producers=active-consumers;
    return {Version,uint64_t(family),active,producers,consumers,
        family==Family::H4Cu ? 2*producers:2*active,
        family==Family::H4Cu ? 2*consumers:0,dense?2U:1U,dense?8U:4U,
        dense?heads:3*heads,uint64_t(family)};
}
constexpr bool SupportedFamily(Family family) {
    return uint64_t(family)>=1 && uint64_t(family)<=4;
}
constexpr bool Fits(const Capabilities& c,uint64_t active)
{
    // Live peak includes packed gamma and128B gate-preindex scratch.
    // Zero/unknown capacities fail closed; ACL's UB=0 is not a capacity proof.
    return c.arch==2201 && (active==20 || active==24) && active<=c.aic &&
        2*active<=c.aiv && c.ub>=RequiredUb && c.l1>=200*1024 &&
        c.l0a>=64*1024 && c.l0b>=56*1024 && c.l0c>=128*1024;
}
inline bool Select(const Capabilities& c,Family family,uint64_t requested,Plan& plan)
{
    // No measured 24-worker policy yet. Resource availability alone never
    // promotes an unmeasured H/T combination. 24 is an explicit dev control.
    const uint64_t active=requested==0 ? 20:requested;
    if(!SupportedFamily(family) || !Fits(c,active))return false;
    plan=Geometry(family,active);return true;
}
template<Family F,uint32_t Active> struct StaticPlan {
    static_assert(SupportedFamily(F) && (Active==20 || Active==24));
    static constexpr auto Value=Geometry(F,Active);
    static constexpr uint32_t Producers=Value.scoreAic,Consumers=Value.consumerAic,
        Supply=Value.prepareAiv,Slots=Value.slots,Bands=Value.valueBands,
        Tasks=Value.logicalTasks;
    static_assert(Producers+Consumers==Active &&
        Value.prepareAiv+Value.consumerAiv==2*Active);
};
} // namespace KdaC32Core


// ==========================================================================
// Owner Head
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeOwnerHead {
__aicore__ inline uint32_t Head(uint32_t heads,uint32_t producers,uint32_t group,uint32_t lane){return (group+producers*lane)%heads;}
}


// ==========================================================================
// Slots8 Layout
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeSlots8Layout {
constexpr uint32_t Slots=8,FlagsPerHeadBand=7232;
__aicore__ inline uint64_t Free(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t Factor(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+uint64_t(Slots)*aiv*128+uint64_t(aiv)*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t Solve(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+2ULL*Slots*aiv*128+uint64_t(aiv)*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t FlagBytes(uint32_t aiv){return uint64_t(aiv)*(448ULL*Slots+32);}
}


// ==========================================================================
// H4 Tasks
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeH4CubeSchedule {
constexpr uint32_t Heads=4,Supply=40;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline Job Decode(uint32_t f){return Job{f%Heads,f/Heads,f%Heads,f/Heads};}
__aicore__ inline uint32_t Head(uint32_t consumer,uint32_t bands){return consumer/bands;}
__aicore__ inline uint32_t Band(uint32_t consumer,uint32_t bands){return consumer%bands;}
}


// ==========================================================================
// H8 Tasks
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeH8CubeSchedule {
constexpr uint32_t Heads=8,Bands=2,Slots=8,Supply=40,Consumers=16,Producers=4;
constexpr uint32_t RecordBytes=180*1024,MetadataBytes=1024,FlagsPerHeadBand=7232;
constexpr uint64_t HeadBytes=Slots*(RecordBytes+MetadataBytes);
constexpr uint64_t ScratchBytes=Heads*Bands*RecordBytes;
constexpr uint64_t FlagsBytes=Heads*Bands*FlagsPerHeadBand;
constexpr uint64_t GammaFlagsBytes=Heads*Slots*128;
constexpr uint64_t WorkspaceBytes=Heads*HeadBytes+ScratchBytes+FlagsBytes+GammaFlagsBytes+34*1024;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline Job Decode(uint32_t f){return Job{f%Heads,f/Heads,f%Heads,f/Heads};}
__aicore__ inline uint32_t Head(uint32_t consumer,uint32_t bands){return consumer/bands;}
__aicore__ inline uint32_t Band(uint32_t consumer,uint32_t bands){return consumer%bands;}
static_assert(Supply%Heads==0 && Supply/Heads<Slots);
static_assert(Consumers==Heads*Bands && Consumers+Producers==20);
static_assert(WorkspaceBytes==14969856);
}


// ==========================================================================
// Varlen Tasks
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::CuSchedule {
constexpr uint32_t Heads=4,Consumers=8,Producers=12,Tasks=12;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline bool Supported(uint32_t firstCut,uint32_t shortChunks,uint32_t chunks){
    return firstCut>0 && firstCut<shortChunks && shortChunks<=chunks/2;
}
// Four long streams (seq2) and four short streams (seq0 followed by seq1).
// Feed both from step0. Once short streams end, compact the long tail;
// no invalid padded jobs or unmatched hardware flag tokens are introduced.
__aicore__ inline Job Decode(uint32_t f,uint32_t firstCut,uint32_t shortChunks){
    uint32_t head,chunk;
    if(f<8*shortChunks){
        const uint32_t stream=f%8,step=f/8;head=stream%4;
        chunk=stream<4?shortChunks+step:step;
    }else{
        const uint32_t tail=f-8*shortChunks;head=tail%4;chunk=2*shortChunks+tail/4;
    }
    const uint32_t seq=chunk>=shortChunks?2U:(chunk>=firstCut?1U:0U);
    return Job{head,chunk,seq*4+head,chunk-(seq==2?shortChunks:(seq==1?firstCut:0U))};
}
__aicore__ inline uint32_t Encode(uint32_t chunk,uint32_t head,uint32_t shortChunks){
    if(chunk<shortChunks)return chunk*8+4+head;
    const uint32_t step=chunk-shortChunks;
    return step<shortChunks?step*8+head:8*shortChunks+(step-shortChunks)*4+head;
}
}


// ==========================================================================
// Varlen Roles
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::CuSplitSchedule {
constexpr uint32_t Heads=8,Consumers=16,Producers=4,Tasks=24;
__aicore__ inline int32_t SupplyWorker(uint32_t group,uint32_t lane){
    if(group<4)return int32_t(2*group+lane);
    const uint32_t consumer=group-4;
    if(lane==0)return int32_t(8+consumer);
    return consumer>=8?int32_t(24+consumer-8):-1;
}
__aicore__ inline int32_t CorrHead(uint32_t group,uint32_t lane){return group>=4 && group<12 && lane==1?int32_t(group-4):-1;}
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline bool Supported(uint32_t a,uint32_t b,uint32_t n){return a>0 && a<b && b<=n/2;}
__aicore__ inline Job Decode(uint32_t f,uint32_t a,uint32_t b){
    uint32_t head,chunk;
    if(f<16*b){const uint32_t stream=f%16,step=f/16;head=stream%8;chunk=stream<8?b+step:step;}
    else{const uint32_t tail=f-16*b;head=tail%8;chunk=2*b+tail/8;}
    const uint32_t seq=chunk>=b?2U:(chunk>=a?1U:0U);
    return Job{head,chunk,seq*8+head,chunk-(seq==2?b:(seq==1?a:0U))};
}
__aicore__ inline uint32_t Encode(uint32_t chunk,uint32_t head,uint32_t b){
    if(chunk<b)return 16*chunk+8+head;
    const uint32_t step=chunk-b;return step<b?16*step+head:16*b+8*(step-b)+head;
}
}


// ==========================================================================
// Tail Layout
// ==========================================================================
namespace KdaC32Tail {
constexpr uint64_t Ceil32(uint64_t n) {return n/32+(n%32!=0);}
constexpr uint64_t Align512(uint64_t n) {return (n+511)/512*512;}
// Pure layout shared by host sizing, device accesses and CPU bounds checks.
template<uint64_t Heads,uint64_t Sequences,uint64_t BaseBytes> struct Layout {
    static constexpr uint64_t H=Heads,S=Sequences;
    static_assert((Heads==4 || Heads==8) && (Sequences==1 || Sequences==3));
    static constexpr uint64_t Meta=Align512(BaseBytes),MetaBytes=1024;
    static constexpr uint64_t Q=0,K=8192*Heads,V=2*8192*Heads;
    static constexpr uint64_t G=3*8192*Heads,Beta=G+16384*Heads;
    static constexpr uint64_t Output=Beta+128*Heads,SequenceBytes=Output+8192*Heads;
    static constexpr uint64_t Sequence(uint64_t s) {return Meta+MetaBytes+s*SequenceBytes;}
    static constexpr uint64_t Bytes=Sequence(Sequences);
    static_assert(Meta%512==0 && SequenceBytes==49280*Heads && SequenceBytes%512==0);
};
} // namespace KdaC32Tail


// ==========================================================================
// Core Sync
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::Repair {
__aicore__ inline uint32_t Group() {
#if defined(__DAV_C220_VEC__)
    return AscendC::GetBlockIdx()/2;
#else
    return AscendC::GetBlockIdx();
#endif
}
}


// ==========================================================================
// Bounded cross-core counters
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
struct FusedTilingData {
    uint64_t nChunks,scaleBf16,gateScaleBits,headNum,seqLen;
    uint64_t hasInitialState,outputFinalState,qkGroup,taskCount,hvNumReal;
    uint64_t blockNum,varlenMode,outTokenMajor,epsilonBits,gateFlags;
    uint64_t cuData[1025];
};

// Cross-core flags have a bounded hardware counter. Rotate each direction
// after fifteen handshakes, as in the existing A5 SyncCV implementation.
__aicore__ inline uint32_t VecReadyFlag(uint32_t chunk,uint32_t stage) {
    return ((chunk*3+stage)/15)&1U;
}
__aicore__ inline uint32_t CubeReadyFlag(uint32_t chunk,uint32_t stage) {
    return 2U+(((chunk*3+stage)/15)&1U);
}
__aicore__ inline uint32_t StateReadyFlag(uint32_t chunk) {
    return 4U+((chunk/15)&1U);
}

}


// ==========================================================================
// Producer record layout and epochs
// ==========================================================================
#ifndef KDA_C32_INDEPENDENT_Y_INPUTS
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#endif

namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t PcSlots=4;
template<bool BF> struct PcBridgeType {using Type=float;};
template<> struct PcBridgeType<true> {using Type=bfloat16_t;};
constexpr uint32_t PcMetadataBytes=KiB;
constexpr uint32_t PcHeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);
// DAV2201 scalar bypass stores only affect the first 32 B of each 128 B
// segment. One consumer lane writes each epoch, and its producer lane only
// reads it; keep every epoch in a distinct aligned segment.
constexpr uint32_t PcFreeEpochStride=128;

__aicore__ inline __gm__ int32_t *PcFreeEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t offset=2*PcSlots*aivCount*32ULL+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+offset);
}

__aicore__ inline __gm__ int32_t *PcFactorEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t factorBase=2*PcSlots*aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride+aivCount*32ULL;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+factorBase+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride);
}

__aicore__ inline __gm__ int32_t *PcSolveEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t solveBase=2*PcSlots*aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride+aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+solveBase+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride);
}

__aicore__ inline void PcWaitEpoch(__gm__ int32_t *epoch,uint32_t expected)
{
    while(AscendC::ReadGmBypassDCache<int32_t>(epoch)<int32_t(expected)) {
        // The producer has useful lookahead work before reaching this wait.
        // On a miss, avoid an unbounded dense GM scalar-read stream.
        const uint64_t retry=AscendC::GetSystemCycle()+4;
        while(AscendC::GetSystemCycle()<retry) {}
    }
}

}


// ==========================================================================
// Tail packing and token addressing
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeTail {
template<class L> struct Memory {
    __aicore__ static inline uint32_t Begin(GM_ADDR config,uint32_t seq) {
        return uint32_t(reinterpret_cast<const __gm__ uint64_t*>(config)[6+seq]);
    }
    __aicore__ static inline uint32_t End(GM_ADDR config,uint32_t seq) {
        return uint32_t(reinterpret_cast<const __gm__ uint64_t*>(config)[7+seq]);
    }
    __aicore__ static inline uint32_t Chunks(GM_ADDR config,uint32_t seq) {
        const uint32_t n=End(config,seq)-Begin(config,seq);return n/32+(n%32!=0);
    }
    __aicore__ static inline uint32_t Rows(GM_ADDR config,uint32_t seq) {return (End(config,seq)-Begin(config,seq))%32;}
    __aicore__ static inline bool Partial(GM_ADDR config,uint32_t seq,uint32_t local) {return Rows(config,seq)!=0 && local+1==Chunks(config,seq);}
    __aicore__ static inline uint32_t Token(GM_ADDR config,uint32_t seq,uint32_t local) {return Partial(config,seq,local)?0:Begin(config,seq)+32*local;}
    __aicore__ static inline uint32_t OutputToken(GM_ADDR config,uint32_t seq,uint32_t local) {return Partial(config,seq,local)?0:Begin(config,seq)+32*local;}
    __aicore__ static inline uint32_t VirtualCut(GM_ADDR config,uint32_t seq) {
        uint32_t n=0;for(uint32_t s=0;s<seq;++s)n+=Chunks(config,s);return n;
    }
    template<class T> __aicore__ static inline void Input(AscendC::GlobalTensor<T>& tensor,
        GM_ADDR workspace,GM_ADDR config,uint32_t seq,uint32_t local,uint64_t field) {
        if(Partial(config,seq,local)) tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace+L::Sequence(seq)+field));
    }
    template<class T> __aicore__ static inline void Output(AscendC::GlobalTensor<T>& tensor,
        GM_ADDR workspace,GM_ADDR config,uint32_t seq,uint32_t local) {
        if(Partial(config,seq,local)) tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace+L::Sequence(seq)+L::Output));
    }
#if defined(__DAV_C220_VEC__)
    template<class T> __aicore__ static inline void PackField(AscendC::LocalTensor<T> tile,
        GM_ADDR input,GM_ADDR output,uint32_t start,uint32_t head,uint32_t rows) {
        AscendC::Duplicate(tile,static_cast<T>(0),32*128);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::GlobalTensor<T> source,target;source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        constexpr uint16_t blocks=128*sizeof(T)/32;
        // Every q/k/v/g row is 256/512 bytes, even at an arbitrary seq start.
        AscendC::DataCopyParams in{uint16_t(rows),blocks,uint16_t((L::H-1)*blocks),0};
        AscendC::DataCopy(tile,source[(uint64_t(start)*L::H+head)*128],in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopyParams out{32,blocks,0,uint16_t((L::H-1)*blocks)};
        AscendC::DataCopy(target[head*128],tile,out);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
    __aicore__ static inline void Pack(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
        GM_ADDR workspace,GM_ADDR config,uint32_t worker) {
        if(worker>=L::H*L::S)return;
        const uint32_t seq=worker/L::H,head=worker%L::H,rows=Rows(config,seq);
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*1024);
        if(rows) {
            const uint32_t start=End(config,seq)-rows;const auto base=workspace+L::Sequence(seq);
            auto bf=ub.Get<bfloat16_t>();auto fp=ub.Get<float>();
            PackField(bf,q,base+L::Q,start,head,rows);PackField(bf,k,base+L::K,start,head,rows);
            PackField(bf,v,base+L::V,start,head,rows);PackField(fp,g,base+L::G,start,head,rows);
            if(head==0) {
                AscendC::Duplicate(fp,0.0F,32*L::H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::GlobalTensor<float> source,target;source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+L::Beta));
                AscendC::DataCopyExtParams cp{1,uint32_t(rows*L::H*sizeof(float)),0,0,0};
                AscendC::DataCopyPadExtParams<float> pad{true,0,uint8_t((8-(rows*L::H)%8)%8),0.0F};
                AscendC::DataCopyPad(fp,source[uint64_t(start)*L::H],cp,pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                AscendC::DataCopy(target,fp,32*L::H);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }
        }
        // No mutable GM control metadata: every core derives virtual cuts
        // from the immutable SDK tiling. Only raw tail data crosses this barrier.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ static inline void Finish(GM_ADDR workspace,GM_ADDR output,GM_ADDR config,uint32_t worker) {
        if(worker>=L::H*L::S)return;
        const uint32_t seq=worker/L::H,head=worker%L::H,rows=Rows(config,seq);if(!rows)return;
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,8*1024);auto tile=ub.Get<bfloat16_t>();
        AscendC::GlobalTensor<bfloat16_t> source,target;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+L::Sequence(seq)+L::Output));target.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        AscendC::DataCopyParams in{uint16_t(rows),8,uint16_t((L::H-1)*8),0};AscendC::DataCopy(tile,source[head*128],in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopyParams out{uint16_t(rows),8,0,uint16_t((L::H-1)*8)};
        AscendC::DataCopy(target[(uint64_t(End(config,seq)-rows)*L::H+head)*128],tile,out);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
};
} // namespace KdaForward::Arch22::Chunk32::NativeTail

#endif // per-configuration device declarations
