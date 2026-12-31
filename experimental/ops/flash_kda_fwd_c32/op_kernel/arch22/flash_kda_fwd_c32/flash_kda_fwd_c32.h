// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Complete C32 pipeline. Configurations instantiate shared bodies without
// duplicating source files; the private prefix retains stable symbols for codegen comparison.
// Re-entrant includes below are bounded to the fourteen supported policies.
#if !defined(FLASH_KDA_C32_ROUTE)
#ifndef FLASH_KDA_C32_PIPELINE_H
#define FLASH_KDA_C32_PIPELINE_H

// h4-dense-short
#define FLASH_KDA_C32_ROUTE 1
#define FLASH_KDA_C32_PREFIX FLC32V01_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS true
#define KDA_C32_SCORE_ORDER 0
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 2
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h4-dense-long
#define FLASH_KDA_C32_ROUTE 2
#define FLASH_KDA_C32_PREFIX FLC32V02_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS true
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 true
#define KDA_NATIVE_VALUE_BANDS 2
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h4-varlen-short
#define FLASH_KDA_C32_ROUTE 3
#define FLASH_KDA_C32_PREFIX FLC32V03_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS true
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 1
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 1
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h4-varlen-long
#define FLASH_KDA_C32_ROUTE 4
#define FLASH_KDA_C32_PREFIX FLC32V04_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 1
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h8-dense
#define FLASH_KDA_C32_ROUTE 5
#define FLASH_KDA_C32_PREFIX FLC32V05_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 true
#define KDA_NATIVE_VALUE_BANDS 2
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#define KDA_NATIVE_GATE_PREINDEX true
#define KDA_C32_GATE_PREFIX_REPEAT_SCAN true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h8-varlen-short
#define FLASH_KDA_C32_ROUTE 6
#define FLASH_KDA_C32_PREFIX FLC32V06_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS true
#define KDA_C32_SCORE_ORDER 0
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 1
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h8-varlen-long
#define FLASH_KDA_C32_ROUTE 7
#define FLASH_KDA_C32_PREFIX FLC32V07_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#define KDA_C32_SCORE_ORDER 0
#define KDA_C32_NEXT_INPUT_POLICY 2
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 1
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h4-dense-short-tail
#define FLASH_KDA_C32_ROUTE 8
#define FLASH_KDA_C32_PREFIX FLC32V08_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS true
#define KDA_C32_SCORE_ORDER 0
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 2
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h4-dense-long-tail
#define FLASH_KDA_C32_ROUTE 9
#define FLASH_KDA_C32_PREFIX FLC32V09_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS true
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 true
#define KDA_NATIVE_VALUE_BANDS 2
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h4-varlen-short-tail
#define FLASH_KDA_C32_ROUTE 10
#define FLASH_KDA_C32_PREFIX FLC32V10_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS true
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 1
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 1
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h4-varlen-long-tail
#define FLASH_KDA_C32_ROUTE 11
#define FLASH_KDA_C32_PREFIX FLC32V11_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 1
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h8-dense-tail
#define FLASH_KDA_C32_ROUTE 12
#define FLASH_KDA_C32_PREFIX FLC32V12_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 true
#define KDA_NATIVE_VALUE_BANDS 2
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#define KDA_NATIVE_GATE_PREINDEX true
#define KDA_C32_GATE_PREFIX_REPEAT_SCAN true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h8-varlen-short-tail
#define FLASH_KDA_C32_ROUTE 13
#define FLASH_KDA_C32_PREFIX FLC32V13_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS true
#define KDA_C32_SCORE_ORDER 0
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 1
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

// h8-varlen-long-tail
#define FLASH_KDA_C32_ROUTE 14
#define FLASH_KDA_C32_PREFIX FLC32V14_
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#define KDA_C32_SCORE_ORDER 0
#define KDA_C32_NEXT_INPUT_POLICY 2
#define KDA_D_BRIDGE_BF16 false
#define KDA_NATIVE_VALUE_BANDS 1
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#include "flash_kda_fwd_c32.h"
#undef FLASH_KDA_C32_ROUTE

namespace FlashKdaC32 {
namespace H4DenseShort = FLC32V01_KdaForward::FLC32V01_Arch22::FLC32V01_Chunk32::FLC32V01_CoreH4CubeCorr;
namespace H4DenseLong = FLC32V02_KdaForward::FLC32V02_Arch22::FLC32V02_Chunk32::FLC32V02_CoreH4CubeCorr;
namespace H4VarlenShort = FLC32V03_KdaForward::FLC32V03_Arch22::FLC32V03_Chunk32::FLC32V03_CoreCuParallel;
namespace H4VarlenLong = FLC32V04_KdaForward::FLC32V04_Arch22::FLC32V04_Chunk32::FLC32V04_CoreCuParallel;
namespace H8Dense = FLC32V05_KdaForward::FLC32V05_Arch22::FLC32V05_Chunk32::FLC32V05_CoreH8CubeCorr;
namespace H8VarlenShort = FLC32V06_KdaForward::FLC32V06_Arch22::FLC32V06_Chunk32::FLC32V06_CoreCuCubeCorr;
namespace H8VarlenLong = FLC32V07_KdaForward::FLC32V07_Arch22::FLC32V07_Chunk32::FLC32V07_CoreCuCubeCorr;
namespace H4DenseShortTail = FLC32V08_KdaForward::FLC32V08_Arch22::FLC32V08_Chunk32::FLC32V08_CoreH4CubeCorrTail;
namespace H4DenseLongTail = FLC32V09_KdaForward::FLC32V09_Arch22::FLC32V09_Chunk32::FLC32V09_CoreH4CubeCorrTail;
namespace H4VarlenShortTail = FLC32V10_KdaForward::FLC32V10_Arch22::FLC32V10_Chunk32::FLC32V10_CoreCuParallelTail;
namespace H4VarlenLongTail = FLC32V11_KdaForward::FLC32V11_Arch22::FLC32V11_Chunk32::FLC32V11_CoreCuParallelTail;
namespace H8DenseTail = FLC32V12_KdaForward::FLC32V12_Arch22::FLC32V12_Chunk32::FLC32V12_CoreH8CubeCorrTail;
namespace H8VarlenShortTail = FLC32V13_KdaForward::FLC32V13_Arch22::FLC32V13_Chunk32::FLC32V13_CoreCuCubeCorrTail;
namespace H8VarlenLongTail = FLC32V14_KdaForward::FLC32V14_Arch22::FLC32V14_Chunk32::FLC32V14_CoreCuCubeCorrTail;
// Generic positive segmentation: reuse the dense numerical pipelines with
// local token/state slices. All actors execute the same ordered rounds.
template<uint32_t Heads,uint32_t ActiveAic>
__aicore__ inline void GeneralRun(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,float lower) {
    const auto* root=reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
    GM_ADDR frames=workspace+root->roundsOffset;
    // AIV MTE3 generated these frames after launch. Invalidate scalar cache
    // after the gang join, before any actor reads any newly emitted view.
    AscendC::GlobalTensor<uint64_t> metadata;metadata.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(frames));
    AscendC::DataCacheCleanAndInvalid<uint64_t,AscendC::CacheLine::ENTIRE_DATA_CACHE,AscendC::DcciDst::CACHELINE_OUT>(metadata);
    for(uint32_t seq=0;seq<uint32_t(root->sequences);++seq) {
        GM_ADDR frame=frames+uint64_t(seq)*256;
        const auto* view=reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(frame);
        const uint64_t begin=view->tokenBegin,length=uint64_t(view->cu[1]);
        const uint64_t bfOffset=begin*Heads*128*2;
        GM_ADDR qi=q+bfOffset;GM_ADDR ki=k+bfOffset;GM_ADDR vi=v+bfOffset;
        GM_ADDR gi=g+begin*Heads*128*4;GM_ADDR bi=beta+begin*Heads*4;GM_ADDR oi=output+bfOffset;
        GM_ADDR seed=root->hasInitial ? initial+uint64_t(seq)*Heads*32768:initial;
        GM_ADDR state=root->exportState ? final+uint64_t(seq)*Heads*65536:final;
        // Tail-capable dense bodies also handle aligned lengths. Their beta
        // DMA accepts odd H4 token starts (16-byte shifted), unlike the legacy
        // aligned-only dense loader. Keep legacy fast routes unchanged.
        if constexpr(Heads==4) {
            if(length<=16384)H4DenseShortTail::Run<ActiveAic>(qi,ki,vi,gi,bi,alog,dt,seed,workspace,oi,state,frame,frame+48,lower);
            else H4DenseLongTail::Run<ActiveAic>(qi,ki,vi,gi,bi,alog,dt,seed,workspace,oi,state,frame,frame+48,lower);
        } else {
            H8DenseTail::Run<ActiveAic>(qi,ki,vi,gi,bi,alog,dt,seed,workspace,oi,state,frame,frame+48,lower);
        }
        // Retired numerical I/O precedes the next Initialize/slot reuse.
        // Includes otherwise idle actors and the final round's writers.
        AscendC::SyncAll<false>();
    }
}
}
#endif // FLASH_KDA_C32_PIPELINE_H
#else // instantiate one configuration
// Instantiate shared headers under the selected configuration namespace.
#define FLASH_KDA_C32_JOIN_INNER(a,b) a##b
#define FLASH_KDA_C32_JOIN(a,b) FLASH_KDA_C32_JOIN_INNER(a,b)
#define Arch22 FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,Arch22)
#define Chunk32 FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,Chunk32)
#define CoreCuCubeCorr FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CoreCuCubeCorr)
#define CoreCuCubeCorrTail FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CoreCuCubeCorrTail)
#define CoreCuParallel FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CoreCuParallel)
#define CoreCuParallelTail FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CoreCuParallelTail)
#define CoreH4CubeCorr FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CoreH4CubeCorr)
#define CoreH4CubeCorrTail FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CoreH4CubeCorrTail)
#define CoreH8CubeCorr FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CoreH8CubeCorr)
#define CoreH8CubeCorrTail FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CoreH8CubeCorrTail)
#define CuSchedule FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CuSchedule)
#define CuSplitSchedule FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,CuSplitSchedule)
#define KdaC32Core FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,KdaC32Core)
#define KdaC32Tail FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,KdaC32Tail)
#define KdaForward FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,KdaForward)
#define NativeCuAvRoles FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,NativeCuAvRoles)
#define NativeH4CubeSchedule FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,NativeH4CubeSchedule)
#define NativeH8CubeSchedule FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,NativeH8CubeSchedule)
#define NativeOwnerHead FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,NativeOwnerHead)
#define NativeSlots8Layout FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,NativeSlots8Layout)
#define NativeTail FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,NativeTail)
#define Repair FLASH_KDA_C32_JOIN(FLASH_KDA_C32_PREFIX,Repair)

#include "flash_kda_fwd_c32_common.h"
#include "flash_kda_fwd_c32_matmul.h"
#include "flash_kda_fwd_c32_vec.h"

#if FLASH_KDA_C32_ROUTE==1 || FLASH_KDA_C32_ROUTE==2

// ==========================================================================
// H4 Dense pipeline
// ==========================================================================
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
namespace KdaForward::Arch22::Chunk32::CoreH4CubeCorr {
static_assert(!KDA_NATIVE_TRACE,"CorePlan trace layout is not registered");
constexpr uint32_t PcSlots=NativeSlots8Layout::Slots;
__aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Free(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Factor(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Solve(aiv,slot,index));}

constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert((Bands==2 || Bands==4) && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX && !KDA_NATIVE_TRACE);
constexpr uint32_t Heads=4,Tasks=4,ConsumerCount=Heads*Bands;
constexpr uint32_t HeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(h)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(h)*Bands*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(h)*Bands*NativeSlots8Layout::FlagsPerHeadBand;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(h)*PcSlots*128;}
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*PcSlots+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+Repair::Group()*1024+field*128),value);
}
template<uint32_t ActiveAic>
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t consumer=group-ProducerCount,head=NativeH4CubeSchedule::Head(consumer,Bands),band=NativeH4CubeSchedule::Band(consumer,Bands);
        GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t slot=0;slot<PcSlots;++slot){
            AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*consumer+lane),0);
            if(band==0){
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,head,slot),0);
            }
        }
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(heads)+consumer*RecordBytes+State));
        AscendC::DataCopy(state[lane*64*Columns],zero,64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0){
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],zero,8192);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if(lane==0){
            AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),1024);AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for(uint32_t i=0;i<32;++i)zero.SetValue(i*33,static_cast<bfloat16_t>(1));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(gm[32*KiB/2],zero,1024);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
#endif
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t chunk,uint32_t bank,uint32_t task,uint32_t local,float lower){
    PrepareGatePrefix32(ub,g,beta,alog,dt,chunk*32,head,heads,bank,lower);
    if constexpr(KDA_C32_SCORE_ORDER==0){
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,0,bank,0.08837890625F,lower);
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,1,bank,0.08837890625F,lower);
    }else{
        PrepareFactors32<true,true,false,1>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,0,bank,0.08837890625F,lower);
        PrepareFactors32<true,true,false,2>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,1,bank,0.08837890625F,lower);
        G4ProjectHalf<true>(ub,p,0,bank,0.08837890625F);G4ProjectHalf<false>(ub,p,1,bank,0.08837890625F);
    }
    auto betaLocal=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto gammaLocal=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(meta,betaLocal,32);AscendC::DataCopy(meta[32],gammaLocal,128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,local%PcSlots,2*task+1),int32_t(local/PcSlots+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(bank)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> vg,AscendC::GlobalTensor<bfloat16_t> record,uint32_t chunk,uint32_t head,uint32_t bank){
    auto rawK=ub.GetWithOffset<bfloat16_t>(2048,WorkUb),rawV=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+4*KiB);
    auto work=ub.GetWithOffset<float>(2048,WorkUb+8*KiB),rows=ub.GetWithOffset<float>(128,WorkUb+16*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+20*KiB);
    for(uint32_t half=0;half<2;++half){
        auto beta=ub.GetWithOffset<float>(16,MetadataUb+bank*2*KiB+half*64);
        AscendC::DataCopy(rawK,record[KplusP/2+half*2048],2048);
        AscendC::DataCopyParams cp{16,8,uint16_t((Heads-1)*8),0};AscendC::DataCopy(rawV,vg[(uint64_t(chunk*32+half*16)*Heads+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Brcb(rows,beta,2,{1,8});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(work,rawK,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(work,work,-1.0F,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[KplusP/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::Cast(work,rawV,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[Ccorr/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> qg,AscendC::GlobalTensor<bfloat16_t> kg,AscendC::GlobalTensor<bfloat16_t> vg,
    AscendC::GlobalTensor<float> gg,AscendC::GlobalTensor<float> bg,
    AscendC::GlobalTensor<float> ag,AscendC::GlobalTensor<float> dg,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank,float lower){
    const auto j=NativeH4CubeSchedule::Decode(f);
    const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> meta,score;
    GM_ADDR flags=workspace+Flags(Heads);
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,Heads,head,chunk,bank,task,local,lower);
    ScaleCubeCorr(ub,vg,record,chunk,head,bank);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=NativeH4CubeSchedule::Decode(f);
    const uint32_t task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;
    GM_ADDR flags=workspace+Flags(Heads);GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task+1),epoch);
    constexpr uint32_t x=WorkUb;
    auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
    auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
    auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
    auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
    auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
    AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
template<uint32_t ActiveAic>
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB+(KDA_NATIVE_GATE_PREINDEX?128:0));
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(KDA_NATIVE_GATE_PREINDEX){
        auto bi=ub.GetWithOffset<uint32_t>(32,UbBytes+8*KiB);const uint32_t head=NativeH4CubeSchedule::Decode(worker).head;
        for(uint32_t row=0;row<32;++row)bi.SetValue(row,(row*Heads+head)*sizeof(float));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(Heads);
    for(uint32_t f=worker,n=0;f<Heads*chunks;f+=SupplyCount,++n){
        const auto j=NativeH4CubeSchedule::Decode(f);const uint32_t bank=n&1U;
        if(j.local>=PcSlots)for(uint32_t b=0;b<Bands;++b)PcWaitEpoch(PcFreeEpochPtr(flags,2*ConsumerCount,j.local%PcSlots,2*(j.head*Bands+b)),j.local/PcSlots);
        PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,f,bank,lower);
        SolveOne(ub,workspace,firstCut,shortChunks,f,bank);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}__aicore__ inline void ExportVector(GM_ADDR workspace,GM_ADDR final,uint32_t head){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto fp=ub.Get<float>();auto bf=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for(uint32_t band=0;band<Bands;++band){
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes));
        for(uint32_t half=0;half<2;++half){
            AscendC::DataCopy(bf,state[half*64*Columns],64*Columns);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp,bf,AscendC::RoundMode::CAST_NONE,64*Columns);AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[head*16384+half*8192+band*Columns],fp,cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
template<uint32_t ActiveAic>
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();GM_ADDR flags=workspace+Flags(Heads);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,at=0,factorWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=Repair::Group(),n=0;f<Heads*chunks;f+=ProducerCount,++n){
        const auto j=NativeH4CubeSchedule::Decode(f);const uint32_t slot=j.local%PcSlots,epoch=j.local/PcSlots+1,pb=(n&1U)*PFieldBytes/2;
        GM_ADDR rec=workspace+uint64_t(j.task)*HeadBytes+slot*RecordBytes;record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),epoch);
        if constexpr(KDA_NATIVE_TRACE)factorWait+=AscendC::GetSystemCycle()-at;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));Trace(workspace,Heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,1,factorWait);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
template<uint32_t ActiveAic>
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=Heads,ordinal=Repair::Group()-ProducerCount,head=NativeH4CubeSchedule::Head(ordinal,Bands),band=NativeH4CubeSchedule::Band(ordinal,Bands),chunks=uint32_t(cfg->chunks);
    const uint32_t firstCut=0,shortChunks=0,firstChunk=0,pastChunk=chunks;
    uint32_t sequence=0,endChunk=chunks;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    auto dRetired=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80*KiB/2],initial,0,heads,head,band);else LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    AscendC::GlobalTensor<bfloat16_t> identity;identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)+32*KiB));
    LoadProjectFactor32<32>(nz[28*KiB/2],identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    BulkLeft<32,32>(aa[28*KiB/2],nz[28*KiB/2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=false;

        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk,task=head;
        const uint32_t local=chunk;
        const uint32_t slot=local%PcSlots,epoch=local/PcSlots+1;
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset){if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[oldH],initial,0,heads,head,band);else LoadProjectState128<Columns>(nz[oldH],state);}
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        // Accumulate raw online BV into the negative beta-scaled projection.
        AscendC::Nd2NzParams bv{};bv.ndNum=1;bv.nValue=32;bv.dValue=Columns;bv.srcDValue=128;bv.dstNzNStride=1;bv.dstNzC0Stride=32;
        AscendC::DataCopy(nz[32*KiB/2],record[Ccorr/2+band*Columns],bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.k=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[28*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto cp=AscendC::FixpipeParamsV220(Columns,32,32,32,false);cp.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[32*KiB/2],cc[32*KiB/4],cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // FactorEven already dominates the actual Gamma DMA retirement.
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // No Corr AIV readers exist in this complete path. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Every value band releases its own final-reader epoch.
        AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*ordinal),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){
            AscendC::GlobalTensor<bfloat16_t> aux;aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+sequence*32*KiB));
            auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(aux,cc[64*KiB/4],hg);
        }
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out[(uint64_t(chunk)*32*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(dRetired);e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
template<uint32_t ActiveAic>
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t chunks=uint32_t(cfg->chunks),group=Repair::Group();
    Initialize<ActiveAic>(workspace,Heads);AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)ProduceScoreCube<ActiveAic>(workspace,chunks,0,0);else ConsumeCube<ActiveAic>(v,initial,workspace,output,final,config,cu);
#elif defined(__DAV_C220_VEC__)
    ProduceVector<ActiveAic>(q,k,v,g,beta,alog,dt,workspace,chunks,0,0,2*group+AscendC::GetSubBlockIdx(),lower);
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if(group>=ProducerCount && AscendC::GetSubBlockIdx()==1){const uint32_t consumer=group-ProducerCount;if(NativeH4CubeSchedule::Band(consumer,Bands)==0)ExportVector(workspace,final,NativeH4CubeSchedule::Head(consumer,Bands));}
#endif
    }
}
}

#endif

#if FLASH_KDA_C32_ROUTE==3 || FLASH_KDA_C32_ROUTE==4

// ==========================================================================
// H4 Varlen pipeline
// ==========================================================================
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
namespace KdaForward::Arch22::Chunk32::CoreCuParallel {
static_assert(!KDA_NATIVE_TRACE,"CorePlan trace layout is not registered");
constexpr uint32_t Tasks=12,ConsumerCount=8;
constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert(Bands==1 && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX && !KDA_NATIVE_TRACE);
constexpr uint32_t HeadBytes=PcHeadBytes;
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(Tasks)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(ConsumerCount)*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(Tasks)*3648;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(Tasks)*512;}
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*4+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+Repair::Group()*1024+field*128),value);
}
template<uint32_t ActiveAic>
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads) {
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t stream=group-ProducerCount,head=stream%4;GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t seq=(stream<4?2:0);seq<(stream<4?3:2);++seq){
            const uint32_t task=seq*4+head,index=2*task+lane;
            for(uint32_t slot=0;slot<4;++slot){
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,task,slot),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,index),0);
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0) {
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto x=ub.Get<bfloat16_t>();AscendC::Duplicate(x,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        if constexpr(!KDA_NATIVE_PACKED_GAMMA)for(uint32_t row=0;row<64;++row)x.SetValue(row*128+lane*64+row,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],x,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}
#if defined(__DAV_C220_VEC__)
template<uint32_t Heads,uint32_t Producers>
__aicore__ inline uint64_t Prepare(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,AscendC::GlobalTensor<bfloat16_t> v,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    GM_ADDR workspace,GM_ADDR flags,uint32_t group,uint32_t lane,uint32_t ordinal,uint32_t firstCut,uint32_t shortChunks,float lower)
{
    const uint32_t job=group+Producers*ordinal;const auto mapped=CuSchedule::Decode(job,firstCut,shortChunks);
    const uint32_t head=mapped.head,chunk=mapped.chunk,task=mapped.task,local=mapped.local,slot=local%PcSlots;
    uint64_t before=0,waited=0;if constexpr(KDA_NATIVE_TRACE)before=AscendC::GetSystemCycle();
    if(local>=PcSlots)for(uint32_t l=0;l<2*Bands;l+=(KDA_NATIVE_SINGLE_FREE?2:1))PcWaitEpoch(PcFreeEpochPtr(flags,2*Tasks,slot,2*task+l),local/PcSlots);
    if constexpr(KDA_NATIVE_TRACE)waited=AscendC::GetSystemCycle()-before;
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> p;AscendC::GlobalTensor<float> meta;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    if constexpr(KDA_NATIVE_PACK_V){
        // Raw V packing is part of this FULL producer, before FactorEpoch.
        // No arithmetic or state-dependent products are moved outside launch.
        auto values=ub.GetWithOffset<bfloat16_t>(4096,VUb);
        AscendC::DataCopyParams cp{32,8,uint16_t((Heads-1)*8),0};
        AscendC::DataCopy(values,v[(uint64_t(chunk)*32*Heads+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopy(p[Ccorr/2],values,4096);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    PcPrepareOwnedFactors(ub,q,k,g,beta,alog,dt,p,meta,flags,2*Tasks,2*task+lane,slot,
        chunk*32,head,Heads,ordinal&1U,local/PcSlots+1,VecReadyFlag(ordinal,0),0.08837890625F,lower);
    if constexpr(KDA_C32_SCORE_ORDER==2)PcG4FinishPending(ub,p,flags,2*Tasks,slot,2*task+lane,ordinal&1U,local/PcSlots+1,0.08837890625F);
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(ordinal&1U)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,task,slot),int32_t(local/PcSlots+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    return waited;
}
#endif
template<uint32_t Heads,uint32_t Producers,uint32_t Consumers=ConsumerCount>
__aicore__ inline void Produce(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,float lower)
{
    static_assert(Consumers+Producers==20 || Consumers+Producers==24);
    const uint32_t group=Repair::Group(),total=Heads*chunks,jobs=(total+Producers-1-group)/Producers;
    GM_ADDR flags=workspace+Flags(Heads);
    AscendC::TPipe pipe;AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,freeWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();

#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+(KDA_NATIVE_PACKED_GAMMA?8*KiB:0));
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        AscendC::Duplicate(indices,uint32_t(512),2048);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg;AscendC::GlobalTensor<float> gg,bg,ag,dg;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
#endif
    for(uint32_t n=0;n<jobs;++n) {
        const uint32_t job=group+Producers*n;const auto mapped=CuSchedule::Decode(job,firstCut,shortChunks);
        const uint32_t head=mapped.head,chunk=mapped.chunk,task=mapped.task,local=mapped.local,slot=local%PcSlots,bank=n&1U;
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
#if defined(__DAV_C220_CUBE__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(n,0));
        const uint32_t pb=bank*PFieldBytes/2;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(n,0));
#elif defined(__DAV_C220_VEC__)
        const bool owner=lane==bank;
        if(n==0) {if(owner)freeWait+=Prepare<Heads,Producers>(ub,qg,kg,vg,gg,bg,ag,dg,workspace,flags,group,lane,0,firstCut,shortChunks,lower);else AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(0,0));}
        // The peer's score token precedes any potentially blocking future lease.
        if(owner && n+1<jobs)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(n+1,0));
        if(!owner && n+1<jobs)freeWait+=Prepare<Heads,Producers>(ub,qg,kg,vg,gg,bg,ag,dg,workspace,flags,group,lane,n+1,firstCut,shortChunks,lower);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(n,0));
        if(owner) {
            constexpr uint32_t x=WorkUb;
            auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
            auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
            auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
            auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
            auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
            auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
            AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+bank),int32_t(local/PcSlots+1));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    if constexpr(KDA_NATIVE_TRACE)Trace(workspace,Heads,0,AscendC::GetSystemCycle()-begin);
#elif defined(__DAV_C220_VEC__)
    if constexpr(KDA_NATIVE_TRACE){Trace(workspace,Heads,6+lane,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,4+lane,freeWait);}
#endif
}

template<uint32_t ActiveAic>
__aicore__ inline void Consume(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=4,ordinal=Repair::Group()-ProducerCount,head=ordinal%4,band=0,chunks=uint32_t(cfg->chunks);
    const uint32_t sequences=cfg->reserved?uint32_t(cfg->reserved):1;
    const auto* boundaries=reinterpret_cast<const __gm__ uint64_t*>(cu);
    const uint32_t firstCut=uint32_t(boundaries[1]/32),shortChunks=uint32_t(boundaries[2]/32);
    const uint32_t firstChunk=ordinal<4?shortChunks:0,pastChunk=ordinal<4?chunks:shortChunks;
    uint32_t sequence=ordinal<4?2:0,endChunk=ordinal<4?chunks:firstCut;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
    LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto hh=ub.GetWithOffset<float>(64*Columns,0),d=ub.GetWithOffset<float>(16*Columns,32*KiB);
    auto work=ub.GetWithOffset<float>(16*Columns,40*KiB);
    auto values=ub.GetWithOffset<bfloat16_t>(16*Columns,48*KiB);
    auto roundedCorr=ub.GetWithOffset<bfloat16_t>(16*Columns,52*KiB),dinput=ub.GetWithOffset<bfloat16_t>(16*Columns,56*KiB);
    auto beta=ub.GetWithOffset<float>(16,60*KiB),rows=ub.GetWithOffset<float>(128,61*KiB);
    auto roundedState=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    AscendC::GlobalTensor<bfloat16_t> vg;vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    if(cfg->hasInitial){
        FlashKdaC32StateIO::LoadSeedHalf<Columns>(roundedState,initial,sequence,heads,head,band,lane);
    }else AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
#endif
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=chunk>firstChunk && chunk==endChunk;
        if(reset){++sequence;endChunk=uint32_t(boundaries[sequence+1]/32);}
        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk-firstChunk,task=sequence*4+head;
        const uint32_t local=chunk-(sequence==2?shortChunks:(sequence==1?firstCut:0));
        const uint32_t slot=local%4,epoch=local/4+1,owner=(CuSchedule::Encode(chunk,head,shortChunks)/ProducerCount)&1U;
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
#if defined(__DAV_C220_CUBE__)
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset){AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);LoadProjectState128<Columns>(nz[oldH],state);}
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto p=AscendC::FixpipeParamsV220(Columns,32,32,Columns,false);
        if constexpr(KDA_D_BRIDGE_BF16){p.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(dbf,cc[32*KiB/4],p);}
        else {p.quantPre=QuantMode_t::NoQuant;AscendC::Fixpipe<float,float,ProjectNdOutput>(df,cc[32*KiB/4],p);}
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(step,0));
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(!KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+owner),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(step,0));
        if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));wc+=AscendC::GetSystemCycle()-at;}
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);LoadProjectFactor32<Columns>(nz[32*KiB/2],corr);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // Corr-ready proves both AIV metadata readers retired. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Corr-ready already joins both AIV readers; a mirrored Free is optional.
        for(uint32_t lane=0;lane<2;lane+=(KDA_NATIVE_SINGLE_FREE?2:1))AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,2*task+lane),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(state,cc[64*KiB/4],hg);}
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out[(uint64_t(chunk)*32*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
        if(cfg->exportState && sequenceEnd)AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(5);
#elif defined(__DAV_C220_VEC__)
        if(reset){
            // Model varlen rows have independent zero initial states. Reset
            // is generated inside the FULL launch, after the prior sequence.
            if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedHalf<Columns>(roundedState,initial,sequence,heads,head,band,lane);
            else AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
        }
        AscendC::GlobalTensor<float> meta;meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace+uint64_t(task)*HeadBytes+4*RecordBytes+slot*PcMetadataBytes));
        AscendC::DataCopy(beta,meta[lane*16],16);
        if constexpr(KDA_NATIVE_PACK_V){
            AscendC::DataCopyParams cp{16,uint16_t(Columns/16),uint16_t((128-Columns)/16),0};
            AscendC::DataCopy(values,record[Ccorr/2+lane*16*128+band*Columns],cp);
        }else if constexpr(KDA_NATIVE_V_BATCH){
            AscendC::DataCopyParams copy{16,uint16_t(Columns/16),uint16_t((heads*128-Columns)/16),0};
            AscendC::DataCopy(values,vg[(uint64_t(chunk*32+lane*16)*heads+head)*128+band*Columns],copy);
        }else for(uint32_t row=0;row<16;++row)AscendC::DataCopy(values[row*Columns],vg[(uint64_t(chunk*32+lane*16+row)*heads+head)*128+band*Columns],Columns);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(step,0));
        if constexpr(KDA_D_BRIDGE_BF16){
            AscendC::DataCopy(dinput,dbf[lane*16*Columns],16*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(d,dinput,AscendC::RoundMode::CAST_NONE,16*Columns);AscendC::PipeBarrier<PIPE_V>();
        }else AscendC::DataCopy(d,df[lane*16*Columns],16*Columns);
        if constexpr(Columns==128)CorrectValues16Batch128(values,d,beta,work,rows,roundedCorr);else CorrectValues16Batch64(values,d,beta,work,rows,roundedCorr);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(corr[lane*16*Columns],roundedCorr,16*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(step,0));
        if(cfg->exportState && sequenceEnd){
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(5);
            AscendC::DataCopy(roundedState,state[lane*64*Columns],64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(hh,roundedState,AscendC::RoundMode::CAST_NONE,64*Columns);
            AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+(uint64_t(sequence)*heads+head)*64*KiB));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams copy{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[lane*8192+band*Columns],hh,copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    if constexpr(KDA_NATIVE_TRACE){Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
#elif defined(__DAV_C220_VEC__)
    if constexpr(KDA_NATIVE_TRACE)Trace(workspace,heads,6+lane,AscendC::GetSystemCycle()-begin);
#endif
}
template<uint32_t ActiveAic>
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const auto* bounds=reinterpret_cast<const __gm__ uint64_t*>(cu);
    const uint32_t chunks=uint32_t(cfg->chunks),firstCut=uint32_t(bounds[1]/32),shortChunks=uint32_t(bounds[2]/32);
    if(bounds[0]!=0 || bounds[3]!=uint64_t(chunks)*32 || bounds[1]%32 || bounds[2]%32 || !CuSchedule::Supported(firstCut,shortChunks,chunks))return;
    Initialize<ActiveAic>(workspace,4);AscendC::SyncAll<false>();
    if(Repair::Group()<ProducerCount)Produce<4,ProducerCount,ConsumerCount>(q,k,v,g,beta,alog,dt,workspace,chunks,firstCut,shortChunks,lower);
    else Consume<ActiveAic>(v,initial,workspace,output,final,config,cu);
}
}

#endif

#if FLASH_KDA_C32_ROUTE==5

// ==========================================================================
// H8 Dense pipeline
// ==========================================================================
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
namespace KdaForward::Arch22::Chunk32::CoreH8CubeCorr {
static_assert(!KDA_NATIVE_TRACE,"CorePlan trace layout is not registered");
constexpr uint32_t PcSlots=NativeSlots8Layout::Slots;
__aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Free(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Factor(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Solve(aiv,slot,index));}

constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert(Bands==2 && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX && !KDA_NATIVE_TRACE);
constexpr uint32_t Heads=NativeH8CubeSchedule::Heads,Tasks=Heads,ConsumerCount=Heads*Bands;
static_assert(ConsumerCount==16 && Columns==64 && PcSlots==8);
static_assert(RecordBytes==NativeH8CubeSchedule::RecordBytes && PcMetadataBytes==NativeH8CubeSchedule::MetadataBytes);
constexpr uint32_t HeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(h)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(h)*Bands*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(h)*Bands*NativeSlots8Layout::FlagsPerHeadBand;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(h)*PcSlots*128;}
static_assert(NativeH8CubeSchedule::WorkspaceBytes==14969856);
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*PcSlots+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+Repair::Group()*1024+field*128),value);
}
template<uint32_t ActiveAic>
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t consumer=group-ProducerCount,head=NativeH8CubeSchedule::Head(consumer,Bands),band=NativeH8CubeSchedule::Band(consumer,Bands);
        GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t slot=0;slot<PcSlots;++slot){
            AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*consumer+lane),0);
            if(band==0){
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,head,slot),0);
            }
        }
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(heads)+consumer*RecordBytes+State));
        AscendC::DataCopy(state[lane*64*Columns],zero,64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0){
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],zero,8192);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if(lane==0){
            AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),1024);AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for(uint32_t i=0;i<32;++i)zero.SetValue(i*33,static_cast<bfloat16_t>(1));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(gm[32*KiB/2],zero,1024);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
#endif
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t chunk,uint32_t bank,uint32_t task,uint32_t local,float lower){
    PrepareGatePrefix32(ub,g,beta,alog,dt,chunk*32,head,heads,bank,lower);
    if constexpr(KDA_C32_SCORE_ORDER==0){
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,0,bank,0.08837890625F,lower);
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,1,bank,0.08837890625F,lower);
    }else{
        PrepareFactors32<true,true,false,1>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,0,bank,0.08837890625F,lower);
        PrepareFactors32<true,true,false,2>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,1,bank,0.08837890625F,lower);
        G4ProjectHalf<true>(ub,p,0,bank,0.08837890625F);G4ProjectHalf<false>(ub,p,1,bank,0.08837890625F);
    }
    auto betaLocal=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto gammaLocal=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(meta,betaLocal,32);AscendC::DataCopy(meta[32],gammaLocal,128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,local%PcSlots,2*task+1),int32_t(local/PcSlots+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(bank)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> vg,AscendC::GlobalTensor<bfloat16_t> record,uint32_t chunk,uint32_t head,uint32_t bank){
    auto rawK=ub.GetWithOffset<bfloat16_t>(2048,WorkUb),rawV=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+4*KiB);
    auto work=ub.GetWithOffset<float>(2048,WorkUb+8*KiB),rows=ub.GetWithOffset<float>(128,WorkUb+16*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+20*KiB);
    for(uint32_t half=0;half<2;++half){
        auto beta=ub.GetWithOffset<float>(16,MetadataUb+bank*2*KiB+half*64);
        AscendC::DataCopy(rawK,record[KplusP/2+half*2048],2048);
        AscendC::DataCopyParams cp{16,8,uint16_t((Heads-1)*8),0};AscendC::DataCopy(rawV,vg[(uint64_t(chunk*32+half*16)*Heads+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Brcb(rows,beta,2,{1,8});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(work,rawK,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(work,work,-1.0F,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[KplusP/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::Cast(work,rawV,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[Ccorr/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> qg,AscendC::GlobalTensor<bfloat16_t> kg,AscendC::GlobalTensor<bfloat16_t> vg,
    AscendC::GlobalTensor<float> gg,AscendC::GlobalTensor<float> bg,
    AscendC::GlobalTensor<float> ag,AscendC::GlobalTensor<float> dg,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank,float lower){
    const auto j=NativeH8CubeSchedule::Decode(f);
    const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> meta,score;
    GM_ADDR flags=workspace+Flags(Heads);
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,Heads,head,chunk,bank,task,local,lower);
    ScaleCubeCorr(ub,vg,record,chunk,head,bank);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=NativeH8CubeSchedule::Decode(f);
    const uint32_t task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;
    GM_ADDR flags=workspace+Flags(Heads);GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task+1),epoch);
    constexpr uint32_t x=WorkUb;
    auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
    auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
    auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
    auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
    auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
    AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
template<uint32_t ActiveAic>
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB+(KDA_NATIVE_GATE_PREINDEX?128:0));
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(KDA_NATIVE_GATE_PREINDEX){
        auto bi=ub.GetWithOffset<uint32_t>(32,UbBytes+8*KiB);const uint32_t head=NativeH8CubeSchedule::Decode(worker).head;
        for(uint32_t row=0;row<32;++row)bi.SetValue(row,(row*Heads+head)*sizeof(float));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(Heads);
    // Each worker owns one head and advances five chunks. No future-slot
    // lookahead: +5 is smaller than the eight-slot credit depth.
    for(uint32_t f=worker,n=0;f<Heads*chunks;f+=SupplyCount,++n){
        const auto j=NativeH8CubeSchedule::Decode(f);const uint32_t bank=n&1U;
        if(j.local>=PcSlots)for(uint32_t b=0;b<Bands;++b)PcWaitEpoch(PcFreeEpochPtr(flags,2*ConsumerCount,j.local%PcSlots,2*(j.head*Bands+b)),j.local/PcSlots);
        PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,f,bank,lower);
        SolveOne(ub,workspace,firstCut,shortChunks,f,bank);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}__aicore__ inline void ExportVector(GM_ADDR workspace,GM_ADDR final,uint32_t head){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto fp=ub.Get<float>();auto bf=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for(uint32_t band=0;band<Bands;++band){
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes));
        for(uint32_t half=0;half<2;++half){
            AscendC::DataCopy(bf,state[half*64*Columns],64*Columns);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp,bf,AscendC::RoundMode::CAST_NONE,64*Columns);AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[head*16384+half*8192+band*Columns],fp,cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
template<uint32_t ActiveAic>
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();GM_ADDR flags=workspace+Flags(Heads);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,at=0,factorWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=Repair::Group(),n=0;f<Heads*chunks;f+=ProducerCount,++n){
        const auto j=NativeH8CubeSchedule::Decode(f);const uint32_t slot=j.local%PcSlots,epoch=j.local/PcSlots+1,pb=(n&1U)*PFieldBytes/2;
        GM_ADDR rec=workspace+uint64_t(j.task)*HeadBytes+slot*RecordBytes;record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),epoch);
        if constexpr(KDA_NATIVE_TRACE)factorWait+=AscendC::GetSystemCycle()-at;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));Trace(workspace,Heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,1,factorWait);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
template<uint32_t ActiveAic>
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=Heads,ordinal=Repair::Group()-ProducerCount,head=NativeH8CubeSchedule::Head(ordinal,Bands),band=NativeH8CubeSchedule::Band(ordinal,Bands),chunks=uint32_t(cfg->chunks);
    const uint32_t firstCut=0,shortChunks=0,firstChunk=0,pastChunk=chunks;
    uint32_t sequence=0,endChunk=chunks;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    auto dRetired=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80*KiB/2],initial,0,heads,head,band);else LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    AscendC::GlobalTensor<bfloat16_t> identity;identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)+32*KiB));
    LoadProjectFactor32<32>(nz[28*KiB/2],identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    BulkLeft<32,32>(aa[28*KiB/2],nz[28*KiB/2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=false;

        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk,task=head;
        const uint32_t local=chunk;
        const uint32_t slot=local%PcSlots,epoch=local/PcSlots+1;
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset){if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[oldH],initial,0,heads,head,band);else LoadProjectState128<Columns>(nz[oldH],state);}
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        // Accumulate raw online BV into the negative beta-scaled projection.
        AscendC::Nd2NzParams bv{};bv.ndNum=1;bv.nValue=32;bv.dValue=Columns;bv.srcDValue=128;bv.dstNzNStride=1;bv.dstNzC0Stride=32;
        AscendC::DataCopy(nz[32*KiB/2],record[Ccorr/2+band*Columns],bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.k=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[28*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto cp=AscendC::FixpipeParamsV220(Columns,32,32,32,false);cp.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[32*KiB/2],cc[32*KiB/4],cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // FactorEven already dominates the actual Gamma DMA retirement.
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // No Corr AIV readers exist in this complete path. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Every value band releases its own final-reader epoch.
        AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*ordinal),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){
            AscendC::GlobalTensor<bfloat16_t> aux;aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+sequence*32*KiB));
            auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(aux,cc[64*KiB/4],hg);
        }
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out[(uint64_t(chunk)*32*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(dRetired);e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
template<uint32_t ActiveAic>
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t chunks=uint32_t(cfg->chunks),group=Repair::Group();
    Initialize<ActiveAic>(workspace,Heads);AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)ProduceScoreCube<ActiveAic>(workspace,chunks,0,0);else ConsumeCube<ActiveAic>(v,initial,workspace,output,final,config,cu);
#elif defined(__DAV_C220_VEC__)
    ProduceVector<ActiveAic>(q,k,v,g,beta,alog,dt,workspace,chunks,0,0,2*group+AscendC::GetSubBlockIdx(),lower);
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if(group>=ProducerCount && AscendC::GetSubBlockIdx()==1){const uint32_t consumer=group-ProducerCount;if(NativeH8CubeSchedule::Band(consumer,Bands)==0)ExportVector(workspace,final,NativeH8CubeSchedule::Head(consumer,Bands));}
#endif
    }
}
}

#endif

#if FLASH_KDA_C32_ROUTE==6 || FLASH_KDA_C32_ROUTE==7

// ==========================================================================
// H8 Varlen pipeline
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::CoreCuCubeCorr {
static_assert(!KDA_NATIVE_TRACE,"CorePlan trace layout is not registered");
using namespace NativeCuAvRoles;
template<uint32_t ActiveAic>
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads) {
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t stream=group-ProducerCount,head=stream%8;GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t seq=(stream<8?2:0);seq<(stream<8?3:2);++seq){
            const uint32_t task=seq*8+head,index=2*task+lane;
            for(uint32_t slot=0;slot<4;++slot){
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,task,slot),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,index),0);
            }
        }
        const uint32_t ordinal=group-ProducerCount;
        AscendC::WriteGmBypassDCache<int32_t>(lane==0?DReady(workspace,ordinal):CorrReady(workspace,ordinal),0);
        // Both AVs initialize separate 64-row halves before the global start.
        AscendC::TPipe statePipe;AscendC::TBuf<AscendC::TPosition::VECCALC> stateUb;statePipe.InitBuffer(stateUb,16*KiB);
        auto zero=stateUb.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(8)+ordinal*RecordBytes+State));
        AscendC::DataCopy(state[lane*8192],zero,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0) {
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto x=ub.Get<bfloat16_t>();AscendC::Duplicate(x,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        if constexpr(!KDA_NATIVE_PACKED_GAMMA)for(uint32_t row=0;row<64;++row)x.SetValue(row*128+lane*64+row,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],x,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}
static_assert(!KDA_NATIVE_TRACE);
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t chunk,uint32_t bank,uint32_t task,uint32_t local,float lower){
    PrepareGatePrefix32(ub,g,beta,alog,dt,chunk*32,head,heads,bank,lower);
    PrepareFactors32<true,true,false,1>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,0,bank,0.08837890625F,lower);
    PrepareFactors32<true,true,false,2>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,1,bank,0.08837890625F,lower);
    // Both actual score halves are retired; projection inputs are not ready yet.
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,local%4,2*task+1),int32_t(local/4+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    G4ProjectHalf<true>(ub,p,0,bank,0.08837890625F);G4ProjectHalf<false>(ub,p,1,bank,0.08837890625F);
    auto betaLocal=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto gammaLocal=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(meta,betaLocal,32);AscendC::DataCopy(meta[32],gammaLocal,128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    // Full FactorEven is published only after the beta operands retire.
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(bank)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> vg,AscendC::GlobalTensor<bfloat16_t> record,uint32_t chunk,uint32_t head,uint32_t bank){
    auto rawK=ub.GetWithOffset<bfloat16_t>(2048,WorkUb),rawV=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+4*KiB);
    auto work=ub.GetWithOffset<float>(2048,WorkUb+8*KiB),rows=ub.GetWithOffset<float>(128,WorkUb+16*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+20*KiB);
    for(uint32_t half=0;half<2;++half){
        auto beta=ub.GetWithOffset<float>(16,MetadataUb+bank*2*KiB+half*64);
        AscendC::DataCopy(rawK,record[KplusP/2+half*2048],2048);
        AscendC::DataCopyParams cp{16,8,56,0};AscendC::DataCopy(rawV,vg[(uint64_t(chunk*32+half*16)*8+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Brcb(rows,beta,2,{1,8});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(work,rawK,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(work,work,-1.0F,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[KplusP/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::Cast(work,rawV,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[Ccorr/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> qg,AscendC::GlobalTensor<bfloat16_t> kg,AscendC::GlobalTensor<bfloat16_t> vg,
    AscendC::GlobalTensor<float> gg,AscendC::GlobalTensor<float> bg,
    AscendC::GlobalTensor<float> ag,AscendC::GlobalTensor<float> dg,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank,float lower){
    const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
    const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%4,epoch=local/4+1;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> meta,score;
    GM_ADDR flags=workspace+Flags(8);
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+4*RecordBytes+slot*PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,8,head,chunk,bank,task,local,lower);
    ScaleCubeCorr(ub,vg,record,chunk,head,bank);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,8,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
    const uint32_t task=j.task,local=j.local,slot=local%4,epoch=local/4+1;
    GM_ADDR flags=workspace+Flags(8);GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+1),epoch);
    constexpr uint32_t x=WorkUb;
    auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
    auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
    auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
    auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
    auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
    AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
template<uint32_t ActiveAic>
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB);
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(8);
    bool prepared=false;
    for(uint32_t f=worker,n=0;f<8*chunks;f+=SupplyCount,++n){
        const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
        const uint32_t bank=n&1U;
        if(!prepared){
            if(j.local>=4)for(uint32_t lane=0;lane<2;++lane)PcWaitEpoch(PcFreeEpochPtr(flags,2*Tasks,j.local%4,2*j.task+lane),j.local/4);
            PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,f,bank,lower);
        }
        bool nextPrepared=false;
        const uint32_t next=f+SupplyCount;
        if(next<8*chunks){
            const auto future=CuSplitSchedule::Decode(next,firstCut,shortChunks);
            bool free=true;
            if(future.local>=4)for(uint32_t lane=0;lane<2;++lane)
                free=free && AscendC::ReadGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,future.local%4,2*future.task+lane))>=int32_t(future.local/4);
            // Never block a current Solve on a future record lease.
            if(free){PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,next,bank^1U,lower);nextPrepared=true;}
        }
        SolveOne(ub,workspace,firstCut,shortChunks,f,bank);
        prepared=nextPrepared;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
template<uint32_t ActiveAic>
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();GM_ADDR flags=workspace+Flags(8);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,at=0,factorWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=Repair::Group(),n=0;f<8*chunks;f+=ProducerCount,++n){
        const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);const uint32_t slot=j.local%4,epoch=j.local/4+1,pb=(n&1U)*PFieldBytes/2;
        GM_ADDR rec=workspace+uint64_t(j.task)*HeadBytes+slot*RecordBytes;record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*j.task+1),epoch);
        if constexpr(KDA_NATIVE_TRACE)factorWait+=AscendC::GetSystemCycle()-at;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*j.task+1),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));Trace(workspace,8,0,AscendC::GetSystemCycle()-begin);Trace(workspace,8,1,factorWait);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
template<uint32_t ActiveAic>
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=8,ordinal=Repair::Group()-ProducerCount,head=ordinal%8,band=0,chunks=uint32_t(cfg->chunks);
    const uint32_t sequences=cfg->reserved?uint32_t(cfg->reserved):1;
    const auto* boundaries=reinterpret_cast<const __gm__ uint64_t*>(cu);
    const uint32_t firstCut=uint32_t(boundaries[1]/32),shortChunks=uint32_t(boundaries[2]/32);
    const uint32_t firstChunk=ordinal<8?shortChunks:0,pastChunk=ordinal<8?chunks:shortChunks;
    uint32_t sequence=ordinal<8?2:0,endChunk=ordinal<8?chunks:firstCut;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    auto dRetired=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80*KiB/2],initial,sequence,heads,head,band);else LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    AscendC::GlobalTensor<bfloat16_t> identity;identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(8)+32*KiB+4096));
    LoadProjectFactor32<32>(nz[28*KiB/2],identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    BulkLeft<32,32>(aa[28*KiB/2],nz[28*KiB/2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=chunk>firstChunk && chunk==endChunk;
        if(reset){++sequence;endChunk=uint32_t(boundaries[sequence+1]/32);}
        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk-firstChunk,task=sequence*8+head;
        const uint32_t local=chunk-(sequence==2?shortChunks:(sequence==1?firstCut:0));
        const uint32_t slot=local%4,epoch=local/4+1;
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset){if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[oldH],initial,sequence,heads,head,band);else LoadProjectState128<Columns>(nz[oldH],state);}
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        // Accumulate raw online BV into the negative beta-scaled projection.
        LoadProjectFactor32(nz[32*KiB/2],record[Ccorr/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.k=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[28*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto cp=AscendC::FixpipeParamsV220(Columns,32,32,32,false);cp.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[32*KiB/2],cc[32*KiB/4],cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(!KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // Corr-ready proves both AIV metadata readers retired. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Corr-ready already joins both AIV readers; a mirrored Free is optional.
        for(uint32_t lane=0;lane<2;lane+=(KDA_NATIVE_SINGLE_FREE?2:1))AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,2*task+lane),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){
            AscendC::GlobalTensor<bfloat16_t> aux;aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+sequence*32*KiB));
            auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(aux,cc[64*KiB/4],hg);
        }
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out[(uint64_t(chunk)*32*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(dRetired);e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
template<uint32_t ActiveAic>
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const auto* bounds=reinterpret_cast<const __gm__ uint64_t*>(cu);
    const uint32_t chunks=uint32_t(cfg->chunks),firstCut=uint32_t(bounds[1]/32),shortChunks=uint32_t(bounds[2]/32);
    if(bounds[0]!=0 || bounds[3]!=uint64_t(chunks)*32 || bounds[1]%32 || bounds[2]%32 || !CuSplitSchedule::Supported(firstCut,shortChunks,chunks))return;
    if constexpr(KDA_NATIVE_TRACE)for(uint32_t field=0;field<8;++field){
#if defined(__DAV_C220_CUBE__)
        Trace(workspace,8,field,0);
#elif defined(__DAV_C220_VEC__)
        VectorTrace(workspace,field,0);
#endif
    }
    Initialize<ActiveAic>(workspace,8);
#if defined(__DAV_C220_VEC__)
    if(Repair::Group()==0 && AscendC::GetSubBlockIdx()==0){
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,2*KiB);
        auto eye=ub.Get<bfloat16_t>();AscendC::Duplicate(eye,static_cast<bfloat16_t>(0),1024);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for(uint32_t i=0;i<32;++i)eye.SetValue(i*33,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(8)+32*KiB+4096));AscendC::DataCopy(gm,eye,1024);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
    AscendC::SyncAll<false>();
    const uint32_t group=Repair::Group();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)CoreCuCubeCorr::ProduceScoreCube<ActiveAic>(workspace,chunks,firstCut,shortChunks);else CoreCuCubeCorr::ConsumeCube<ActiveAic>(v,initial,workspace,output,final,config,cu);
#elif defined(__DAV_C220_VEC__)
    const uint32_t worker=2*group+AscendC::GetSubBlockIdx();
    CoreCuCubeCorr::ProduceVector<ActiveAic>(q,k,v,g,beta,alog,dt,workspace,chunks,firstCut,shortChunks,worker,lower);
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        const int32_t corrHead=CuSplitSchedule::CorrHead(group,AscendC::GetSubBlockIdx());if(corrHead>=0)ExportVector(workspace,final,uint32_t(corrHead));
#endif
    }
}
}

#endif

#if FLASH_KDA_C32_ROUTE==8 || FLASH_KDA_C32_ROUTE==9

// ==========================================================================
// H4 Dense Tail pipeline
// ==========================================================================
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
namespace KdaForward::Arch22::Chunk32::CoreH4CubeCorrTail {
static_assert(!KDA_NATIVE_TRACE,"CorePlan trace layout is not registered");
using TailLayout=KdaC32Tail::Layout<4,1,7502336>;
using TailMemory=NativeTail::Memory<TailLayout>;
constexpr uint32_t PcSlots=NativeSlots8Layout::Slots;
__aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Free(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Factor(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Solve(aiv,slot,index));}

constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert((Bands==2 || Bands==4) && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX && !KDA_NATIVE_TRACE);
constexpr uint32_t Heads=4,Tasks=4,ConsumerCount=Heads*Bands;
constexpr uint32_t HeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(h)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(h)*Bands*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(h)*Bands*NativeSlots8Layout::FlagsPerHeadBand;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(h)*PcSlots*128;}
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*PcSlots+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+Repair::Group()*1024+field*128),value);
}
template<uint32_t ActiveAic>
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t consumer=group-ProducerCount,head=NativeH4CubeSchedule::Head(consumer,Bands),band=NativeH4CubeSchedule::Band(consumer,Bands);
        GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t slot=0;slot<PcSlots;++slot){
            AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*consumer+lane),0);
            if(band==0){
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,head,slot),0);
            }
        }
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(heads)+consumer*RecordBytes+State));
        AscendC::DataCopy(state[lane*64*Columns],zero,64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0){
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],zero,8192);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if(lane==0){
            AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),1024);AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for(uint32_t i=0;i<32;++i)zero.SetValue(i*33,static_cast<bfloat16_t>(1));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(gm[32*KiB/2],zero,1024);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
#endif
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t token,uint32_t bank,uint32_t task,uint32_t local,uint32_t validRows,float lower){
    NativeTail::PrepareGatePrefix32Unaligned(ub,g,beta,alog,dt,token,head,heads,bank,lower,validRows);
    if constexpr(KDA_C32_SCORE_ORDER==0){
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,token,head,heads,0,bank,0.08837890625F,lower);
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,token,head,heads,1,bank,0.08837890625F,lower);
    }else{
        PrepareFactors32<true,true,false,1>(ub,q,k,g,beta,alog,dt,p,token,head,heads,0,bank,0.08837890625F,lower);
        PrepareFactors32<true,true,false,2>(ub,q,k,g,beta,alog,dt,p,token,head,heads,1,bank,0.08837890625F,lower);
        G4ProjectHalf<true>(ub,p,0,bank,0.08837890625F);G4ProjectHalf<false>(ub,p,1,bank,0.08837890625F);
    }
    auto betaLocal=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto gammaLocal=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(meta,betaLocal,32);AscendC::DataCopy(meta[32],gammaLocal,128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,local%PcSlots,2*task+1),int32_t(local/PcSlots+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(bank)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> vg,AscendC::GlobalTensor<bfloat16_t> record,uint32_t token,uint32_t head,uint32_t bank){
    auto rawK=ub.GetWithOffset<bfloat16_t>(2048,WorkUb),rawV=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+4*KiB);
    auto work=ub.GetWithOffset<float>(2048,WorkUb+8*KiB),rows=ub.GetWithOffset<float>(128,WorkUb+16*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+20*KiB);
    for(uint32_t half=0;half<2;++half){
        auto beta=ub.GetWithOffset<float>(16,MetadataUb+bank*2*KiB+half*64);
        AscendC::DataCopy(rawK,record[KplusP/2+half*2048],2048);
        AscendC::DataCopyParams cp{16,8,uint16_t((Heads-1)*8),0};AscendC::DataCopy(rawV,vg[(uint64_t(token+half*16)*Heads+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Brcb(rows,beta,2,{1,8});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(work,rawK,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(work,work,-1.0F,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[KplusP/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::Cast(work,rawV,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[Ccorr/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> qg,AscendC::GlobalTensor<bfloat16_t> kg,AscendC::GlobalTensor<bfloat16_t> vg,
    AscendC::GlobalTensor<float> gg,AscendC::GlobalTensor<float> bg,
    AscendC::GlobalTensor<float> ag,AscendC::GlobalTensor<float> dg,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank,GM_ADDR config,float lower){
    const auto j=NativeH4CubeSchedule::Decode(f);
    const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;

    const uint32_t seq=task/4,token=TailMemory::Token(config,seq,local);
    TailMemory::Input(qg,workspace,config,seq,local,TailLayout::Q);TailMemory::Input(kg,workspace,config,seq,local,TailLayout::K);
    TailMemory::Input(vg,workspace,config,seq,local,TailLayout::V);TailMemory::Input(gg,workspace,config,seq,local,TailLayout::G);
    TailMemory::Input(bg,workspace,config,seq,local,TailLayout::Beta);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> meta,score;
    GM_ADDR flags=workspace+Flags(Heads);
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,Heads,head,token,bank,task,local,TailMemory::Partial(config,seq,local)?TailMemory::Rows(config,seq):32,lower);
    ScaleCubeCorr(ub,vg,record,token,head,bank);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=NativeH4CubeSchedule::Decode(f);
    const uint32_t task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;
    GM_ADDR flags=workspace+Flags(Heads);GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task+1),epoch);
    constexpr uint32_t x=WorkUb;
    auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
    auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
    auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
    auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
    auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
    AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
template<uint32_t ActiveAic>
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker,GM_ADDR config,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB+(KDA_NATIVE_GATE_PREINDEX?128:0));
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(KDA_NATIVE_GATE_PREINDEX){
        auto bi=ub.GetWithOffset<uint32_t>(32,UbBytes+8*KiB);const uint32_t head=NativeH4CubeSchedule::Decode(worker).head;
        for(uint32_t row=0;row<32;++row)bi.SetValue(row,(row*Heads+head)*sizeof(float));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(Heads);
    for(uint32_t f=worker,n=0;f<Heads*chunks;f+=SupplyCount,++n){
        const auto j=NativeH4CubeSchedule::Decode(f);const uint32_t bank=n&1U;
        if(j.local>=PcSlots)for(uint32_t b=0;b<Bands;++b)PcWaitEpoch(PcFreeEpochPtr(flags,2*ConsumerCount,j.local%PcSlots,2*(j.head*Bands+b)),j.local/PcSlots);
        PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,f,bank,config,lower);
        SolveOne(ub,workspace,firstCut,shortChunks,f,bank);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}__aicore__ inline void ExportVector(GM_ADDR workspace,GM_ADDR final,uint32_t head){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto fp=ub.Get<float>();auto bf=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for(uint32_t band=0;band<Bands;++band){
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes));
        for(uint32_t half=0;half<2;++half){
            AscendC::DataCopy(bf,state[half*64*Columns],64*Columns);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp,bf,AscendC::RoundMode::CAST_NONE,64*Columns);AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[head*16384+half*8192+band*Columns],fp,cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
template<uint32_t ActiveAic>
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();GM_ADDR flags=workspace+Flags(Heads);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,at=0,factorWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=Repair::Group(),n=0;f<Heads*chunks;f+=ProducerCount,++n){
        const auto j=NativeH4CubeSchedule::Decode(f);const uint32_t slot=j.local%PcSlots,epoch=j.local/PcSlots+1,pb=(n&1U)*PFieldBytes/2;
        GM_ADDR rec=workspace+uint64_t(j.task)*HeadBytes+slot*RecordBytes;record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),epoch);
        if constexpr(KDA_NATIVE_TRACE)factorWait+=AscendC::GetSystemCycle()-at;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));Trace(workspace,Heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,1,factorWait);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
template<uint32_t ActiveAic>
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=Heads,ordinal=Repair::Group()-ProducerCount,head=NativeH4CubeSchedule::Head(ordinal,Bands),band=NativeH4CubeSchedule::Band(ordinal,Bands),chunks=uint32_t(cfg->chunks);
    const uint32_t firstCut=0,shortChunks=0,firstChunk=0,pastChunk=chunks;
    uint32_t sequence=0,endChunk=chunks;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    auto dRetired=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80*KiB/2],initial,0,heads,head,band);else LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    AscendC::GlobalTensor<bfloat16_t> identity;identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)+32*KiB));
    LoadProjectFactor32<32>(nz[28*KiB/2],identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    BulkLeft<32,32>(aa[28*KiB/2],nz[28*KiB/2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=false;

        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk,task=head;
        const uint32_t local=chunk;
        const uint32_t slot=local%PcSlots,epoch=local/PcSlots+1;
        const uint32_t outputToken=TailMemory::OutputToken(config,0,local);
        auto currentOut=out;TailMemory::Output(currentOut,workspace,config,0,local);
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset){if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[oldH],initial,0,heads,head,band);else LoadProjectState128<Columns>(nz[oldH],state);}
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        // Accumulate raw online BV into the negative beta-scaled projection.
        AscendC::Nd2NzParams bv{};bv.ndNum=1;bv.nValue=32;bv.dValue=Columns;bv.srcDValue=128;bv.dstNzNStride=1;bv.dstNzC0Stride=32;
        AscendC::DataCopy(nz[32*KiB/2],record[Ccorr/2+band*Columns],bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.k=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[28*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto cp=AscendC::FixpipeParamsV220(Columns,32,32,32,false);cp.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[32*KiB/2],cc[32*KiB/4],cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // FactorEven already dominates the actual Gamma DMA retirement.
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // No Corr AIV readers exist in this complete path. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Every value band releases its own final-reader epoch.
        AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*ordinal),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){
            AscendC::GlobalTensor<bfloat16_t> aux;aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+sequence*32*KiB));
            auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(aux,cc[64*KiB/4],hg);
        }
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(currentOut[(uint64_t(outputToken)*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(dRetired);e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
template<uint32_t ActiveAic>
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t chunks=uint32_t(cfg->chunks),group=Repair::Group();
    Initialize<ActiveAic>(workspace,Heads);
#if defined(__DAV_C220_VEC__)
    TailMemory::Pack(q,k,v,g,beta,workspace,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)ProduceScoreCube<ActiveAic>(workspace,chunks,0,0);else ConsumeCube<ActiveAic>(v,initial,workspace,output,final,config,workspace+TailLayout::Meta);
#elif defined(__DAV_C220_VEC__)
    ProduceVector<ActiveAic>(q,k,v,g,beta,alog,dt,workspace,chunks,0,0,2*group+AscendC::GetSubBlockIdx(),config,lower);
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
    TailMemory::Finish(workspace,output,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if(group>=ProducerCount && AscendC::GetSubBlockIdx()==1){const uint32_t consumer=group-ProducerCount;if(NativeH4CubeSchedule::Band(consumer,Bands)==0)ExportVector(workspace,final,NativeH4CubeSchedule::Head(consumer,Bands));}
#endif
    }
}
}

#endif

#if FLASH_KDA_C32_ROUTE==10 || FLASH_KDA_C32_ROUTE==11

// ==========================================================================
// H4 Varlen Tail pipeline
// ==========================================================================
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
namespace KdaForward::Arch22::Chunk32::CoreCuParallelTail {
static_assert(!KDA_NATIVE_TRACE,"CorePlan trace layout is not registered");
using TailLayout=KdaC32Tail::Layout<4,3,10453760>;
using TailMemory=NativeTail::Memory<TailLayout>;
constexpr uint32_t Tasks=12,ConsumerCount=8;
constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert(Bands==1 && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX && !KDA_NATIVE_TRACE);
constexpr uint32_t HeadBytes=PcHeadBytes;
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(Tasks)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(ConsumerCount)*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(Tasks)*3648;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(Tasks)*512;}
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*4+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+Repair::Group()*1024+field*128),value);
}
template<uint32_t ActiveAic>
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads) {
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t stream=group-ProducerCount,head=stream%4;GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t seq=(stream<4?2:0);seq<(stream<4?3:2);++seq){
            const uint32_t task=seq*4+head,index=2*task+lane;
            for(uint32_t slot=0;slot<4;++slot){
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,task,slot),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,index),0);
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0) {
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto x=ub.Get<bfloat16_t>();AscendC::Duplicate(x,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        if constexpr(!KDA_NATIVE_PACKED_GAMMA)for(uint32_t row=0;row<64;++row)x.SetValue(row*128+lane*64+row,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],x,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}
#if defined(__DAV_C220_VEC__)
template<uint32_t Heads,uint32_t Producers>
__aicore__ inline uint64_t Prepare(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,AscendC::GlobalTensor<bfloat16_t> v,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    GM_ADDR workspace,GM_ADDR flags,uint32_t group,uint32_t lane,uint32_t ordinal,uint32_t firstCut,uint32_t shortChunks,GM_ADDR config,float lower)
{
    const uint32_t job=group+Producers*ordinal;const auto mapped=CuSchedule::Decode(job,firstCut,shortChunks);
    const uint32_t head=mapped.head,chunk=mapped.chunk,task=mapped.task,local=mapped.local,slot=local%PcSlots;
    const uint32_t seq=task/Heads,token=TailMemory::Token(config,seq,local);
    TailMemory::Input(q,workspace,config,seq,local,TailLayout::Q);TailMemory::Input(k,workspace,config,seq,local,TailLayout::K);
    TailMemory::Input(v,workspace,config,seq,local,TailLayout::V);TailMemory::Input(g,workspace,config,seq,local,TailLayout::G);
    TailMemory::Input(beta,workspace,config,seq,local,TailLayout::Beta);
    uint64_t before=0,waited=0;if constexpr(KDA_NATIVE_TRACE)before=AscendC::GetSystemCycle();
    if(local>=PcSlots)for(uint32_t l=0;l<2*Bands;l+=(KDA_NATIVE_SINGLE_FREE?2:1))PcWaitEpoch(PcFreeEpochPtr(flags,2*Tasks,slot,2*task+l),local/PcSlots);
    if constexpr(KDA_NATIVE_TRACE)waited=AscendC::GetSystemCycle()-before;
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> p;AscendC::GlobalTensor<float> meta;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    if constexpr(KDA_NATIVE_PACK_V){
        // Raw V packing is part of this FULL producer, before FactorEpoch.
        // No arithmetic or state-dependent products are moved outside launch.
        auto values=ub.GetWithOffset<bfloat16_t>(4096,VUb);
        AscendC::DataCopyParams cp{32,8,uint16_t((Heads-1)*8),0};
        AscendC::DataCopy(values,v[(uint64_t(token)*Heads+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopy(p[Ccorr/2],values,4096);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    NativeTail::PcPrepareOwnedFactorsUnaligned(ub,q,k,g,beta,alog,dt,p,meta,flags,2*Tasks,2*task+lane,slot,
        token,head,Heads,ordinal&1U,local/PcSlots+1,VecReadyFlag(ordinal,0),0.08837890625F,lower,TailMemory::Partial(config,seq,local)?TailMemory::Rows(config,seq):32);
    if constexpr(KDA_C32_SCORE_ORDER==2)PcG4FinishPending(ub,p,flags,2*Tasks,slot,2*task+lane,ordinal&1U,local/PcSlots+1,0.08837890625F);
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(ordinal&1U)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,task,slot),int32_t(local/PcSlots+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    return waited;
}
#endif
template<uint32_t Heads,uint32_t Producers,uint32_t Consumers=ConsumerCount>
__aicore__ inline void Produce(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,GM_ADDR config,float lower)
{
    static_assert(Consumers+Producers==20 || Consumers+Producers==24);
    const uint32_t group=Repair::Group(),total=Heads*chunks,jobs=(total+Producers-1-group)/Producers;
    GM_ADDR flags=workspace+Flags(Heads);
    AscendC::TPipe pipe;AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,freeWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();

#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+(KDA_NATIVE_PACKED_GAMMA?8*KiB:0));
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        AscendC::Duplicate(indices,uint32_t(512),2048);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg;AscendC::GlobalTensor<float> gg,bg,ag,dg;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
#endif
    for(uint32_t n=0;n<jobs;++n) {
        const uint32_t job=group+Producers*n;const auto mapped=CuSchedule::Decode(job,firstCut,shortChunks);
        const uint32_t head=mapped.head,chunk=mapped.chunk,task=mapped.task,local=mapped.local,slot=local%PcSlots,bank=n&1U;
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
#if defined(__DAV_C220_CUBE__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(n,0));
        const uint32_t pb=bank*PFieldBytes/2;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(n,0));
#elif defined(__DAV_C220_VEC__)
        const bool owner=lane==bank;
        if(n==0) {if(owner)freeWait+=Prepare<Heads,Producers>(ub,qg,kg,vg,gg,bg,ag,dg,workspace,flags,group,lane,0,firstCut,shortChunks,config,lower);else AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(0,0));}
        // The peer's score token precedes any potentially blocking future lease.
        if(owner && n+1<jobs)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(n+1,0));
        if(!owner && n+1<jobs)freeWait+=Prepare<Heads,Producers>(ub,qg,kg,vg,gg,bg,ag,dg,workspace,flags,group,lane,n+1,firstCut,shortChunks,config,lower);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(n,0));
        if(owner) {
            constexpr uint32_t x=WorkUb;
            auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
            auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
            auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
            auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
            auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
            auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
            AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+bank),int32_t(local/PcSlots+1));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    if constexpr(KDA_NATIVE_TRACE)Trace(workspace,Heads,0,AscendC::GetSystemCycle()-begin);
#elif defined(__DAV_C220_VEC__)
    if constexpr(KDA_NATIVE_TRACE){Trace(workspace,Heads,6+lane,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,4+lane,freeWait);}
#endif
}

template<uint32_t ActiveAic>
__aicore__ inline void Consume(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=4,ordinal=Repair::Group()-ProducerCount,head=ordinal%4,band=0,chunks=uint32_t(cfg->chunks);
    const uint32_t sequences=cfg->reserved?uint32_t(cfg->reserved):1;
    // Virtual boundaries are derived from immutable SDK tiling, not mutable workspace.
    const uint32_t firstCut=TailMemory::VirtualCut(config,1),shortChunks=TailMemory::VirtualCut(config,2);
    const uint32_t firstChunk=ordinal<4?shortChunks:0,pastChunk=ordinal<4?chunks:shortChunks;
    uint32_t sequence=ordinal<4?2:0,endChunk=ordinal<4?chunks:firstCut;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
    LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto hh=ub.GetWithOffset<float>(64*Columns,0),d=ub.GetWithOffset<float>(16*Columns,32*KiB);
    auto work=ub.GetWithOffset<float>(16*Columns,40*KiB);
    auto values=ub.GetWithOffset<bfloat16_t>(16*Columns,48*KiB);
    auto roundedCorr=ub.GetWithOffset<bfloat16_t>(16*Columns,52*KiB),dinput=ub.GetWithOffset<bfloat16_t>(16*Columns,56*KiB);
    auto beta=ub.GetWithOffset<float>(16,60*KiB),rows=ub.GetWithOffset<float>(128,61*KiB);
    auto roundedState=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    AscendC::GlobalTensor<bfloat16_t> vg;vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    if(cfg->hasInitial){
        FlashKdaC32StateIO::LoadSeedHalf<Columns>(roundedState,initial,sequence,heads,head,band,lane);
    }else AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
#endif
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=chunk>firstChunk && chunk==endChunk;
        if(reset){++sequence;endChunk=TailMemory::VirtualCut(config,sequence+1);}
        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk-firstChunk,task=sequence*4+head;
        const uint32_t local=chunk-(sequence==2?shortChunks:(sequence==1?firstCut:0));
        const uint32_t slot=local%4,epoch=local/4+1,owner=(CuSchedule::Encode(chunk,head,shortChunks)/ProducerCount)&1U;
        const uint32_t inputToken=TailMemory::Token(config,sequence,local),outputToken=TailMemory::OutputToken(config,sequence,local);
#if defined(__DAV_C220_CUBE__)
        auto currentOut=out;TailMemory::Output(currentOut,workspace,config,sequence,local);
#elif defined(__DAV_C220_VEC__)
        auto currentV=vg;TailMemory::Input(currentV,workspace,config,sequence,local,TailLayout::V);
#endif
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
#if defined(__DAV_C220_CUBE__)
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset){AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);LoadProjectState128<Columns>(nz[oldH],state);}
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto p=AscendC::FixpipeParamsV220(Columns,32,32,Columns,false);
        if constexpr(KDA_D_BRIDGE_BF16){p.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(dbf,cc[32*KiB/4],p);}
        else {p.quantPre=QuantMode_t::NoQuant;AscendC::Fixpipe<float,float,ProjectNdOutput>(df,cc[32*KiB/4],p);}
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(step,0));
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(!KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+owner),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(step,0));
        if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));wc+=AscendC::GetSystemCycle()-at;}
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);LoadProjectFactor32<Columns>(nz[32*KiB/2],corr);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // Corr-ready proves both AIV metadata readers retired. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Corr-ready already joins both AIV readers; a mirrored Free is optional.
        for(uint32_t lane=0;lane<2;lane+=(KDA_NATIVE_SINGLE_FREE?2:1))AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,2*task+lane),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(state,cc[64*KiB/4],hg);}
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(currentOut[(uint64_t(outputToken)*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
        if(cfg->exportState && sequenceEnd)AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(5);
#elif defined(__DAV_C220_VEC__)
        if(reset){
            // Model varlen rows have independent zero initial states. Reset
            // is generated inside the FULL launch, after the prior sequence.
            if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedHalf<Columns>(roundedState,initial,sequence,heads,head,band,lane);
            else AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
        }
        AscendC::GlobalTensor<float> meta;meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace+uint64_t(task)*HeadBytes+4*RecordBytes+slot*PcMetadataBytes));
        AscendC::DataCopy(beta,meta[lane*16],16);
        if constexpr(KDA_NATIVE_PACK_V){
            AscendC::DataCopyParams cp{16,uint16_t(Columns/16),uint16_t((128-Columns)/16),0};
            AscendC::DataCopy(values,record[Ccorr/2+lane*16*128+band*Columns],cp);
        }else if constexpr(KDA_NATIVE_V_BATCH){
            AscendC::DataCopyParams copy{16,uint16_t(Columns/16),uint16_t((heads*128-Columns)/16),0};
            AscendC::DataCopy(values,currentV[(uint64_t(inputToken+lane*16)*heads+head)*128+band*Columns],copy);
        }else for(uint32_t row=0;row<16;++row)AscendC::DataCopy(values[row*Columns],currentV[(uint64_t(inputToken+lane*16+row)*heads+head)*128+band*Columns],Columns);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(step,0));
        if constexpr(KDA_D_BRIDGE_BF16){
            AscendC::DataCopy(dinput,dbf[lane*16*Columns],16*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(d,dinput,AscendC::RoundMode::CAST_NONE,16*Columns);AscendC::PipeBarrier<PIPE_V>();
        }else AscendC::DataCopy(d,df[lane*16*Columns],16*Columns);
        if constexpr(Columns==128)CorrectValues16Batch128(values,d,beta,work,rows,roundedCorr);else CorrectValues16Batch64(values,d,beta,work,rows,roundedCorr);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(corr[lane*16*Columns],roundedCorr,16*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(step,0));
        if(cfg->exportState && sequenceEnd){
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(5);
            AscendC::DataCopy(roundedState,state[lane*64*Columns],64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(hh,roundedState,AscendC::RoundMode::CAST_NONE,64*Columns);
            AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+(uint64_t(sequence)*heads+head)*64*KiB));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams copy{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[lane*8192+band*Columns],hh,copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    if constexpr(KDA_NATIVE_TRACE){Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
#elif defined(__DAV_C220_VEC__)
    if constexpr(KDA_NATIVE_TRACE)Trace(workspace,heads,6+lane,AscendC::GetSystemCycle()-begin);
#endif
}
template<uint32_t ActiveAic>
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H4Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t chunks=uint32_t(cfg->chunks),firstCut=TailMemory::VirtualCut(config,1),shortChunks=TailMemory::VirtualCut(config,2);
    if(!CuSchedule::Supported(firstCut,shortChunks,chunks))return;
    Initialize<ActiveAic>(workspace,4);
#if defined(__DAV_C220_VEC__)
    TailMemory::Pack(q,k,v,g,beta,workspace,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    AscendC::SyncAll<false>();
    if(Repair::Group()<ProducerCount)Produce<4,ProducerCount,ConsumerCount>(q,k,v,g,beta,alog,dt,workspace,chunks,firstCut,shortChunks,config,lower);
    else Consume<ActiveAic>(v,initial,workspace,output,final,config,workspace+TailLayout::Meta);
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
    TailMemory::Finish(workspace,output,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
}
}

#endif

#if FLASH_KDA_C32_ROUTE==12

// ==========================================================================
// H8 Dense Tail pipeline
// ==========================================================================
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
namespace KdaForward::Arch22::Chunk32::CoreH8CubeCorrTail {
static_assert(!KDA_NATIVE_TRACE,"CorePlan trace layout is not registered");
using TailLayout=KdaC32Tail::Layout<8,1,14969856>;
using TailMemory=NativeTail::Memory<TailLayout>;
constexpr uint32_t PcSlots=NativeSlots8Layout::Slots;
__aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Free(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Factor(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Solve(aiv,slot,index));}

constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert(Bands==2 && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX && !KDA_NATIVE_TRACE);
constexpr uint32_t Heads=NativeH8CubeSchedule::Heads,Tasks=Heads,ConsumerCount=Heads*Bands;
static_assert(ConsumerCount==16 && Columns==64 && PcSlots==8);
static_assert(RecordBytes==NativeH8CubeSchedule::RecordBytes && PcMetadataBytes==NativeH8CubeSchedule::MetadataBytes);
constexpr uint32_t HeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(h)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(h)*Bands*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(h)*Bands*NativeSlots8Layout::FlagsPerHeadBand;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(h)*PcSlots*128;}
static_assert(NativeH8CubeSchedule::WorkspaceBytes==14969856);
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*PcSlots+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+Repair::Group()*1024+field*128),value);
}
template<uint32_t ActiveAic>
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t consumer=group-ProducerCount,head=NativeH8CubeSchedule::Head(consumer,Bands),band=NativeH8CubeSchedule::Band(consumer,Bands);
        GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t slot=0;slot<PcSlots;++slot){
            AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*consumer+lane),0);
            if(band==0){
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,head,slot),0);
            }
        }
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(heads)+consumer*RecordBytes+State));
        AscendC::DataCopy(state[lane*64*Columns],zero,64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0){
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],zero,8192);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if(lane==0){
            AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),1024);AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for(uint32_t i=0;i<32;++i)zero.SetValue(i*33,static_cast<bfloat16_t>(1));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(gm[32*KiB/2],zero,1024);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
#endif
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t token,uint32_t bank,uint32_t task,uint32_t local,uint32_t validRows,float lower){
    NativeTail::PrepareGatePrefix32Unaligned(ub,g,beta,alog,dt,token,head,heads,bank,lower,validRows);
    if constexpr(KDA_C32_SCORE_ORDER==0){
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,token,head,heads,0,bank,0.08837890625F,lower);
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,token,head,heads,1,bank,0.08837890625F,lower);
    }else{
        PrepareFactors32<true,true,false,1>(ub,q,k,g,beta,alog,dt,p,token,head,heads,0,bank,0.08837890625F,lower);
        PrepareFactors32<true,true,false,2>(ub,q,k,g,beta,alog,dt,p,token,head,heads,1,bank,0.08837890625F,lower);
        G4ProjectHalf<true>(ub,p,0,bank,0.08837890625F);G4ProjectHalf<false>(ub,p,1,bank,0.08837890625F);
    }
    auto betaLocal=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto gammaLocal=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(meta,betaLocal,32);AscendC::DataCopy(meta[32],gammaLocal,128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,local%PcSlots,2*task+1),int32_t(local/PcSlots+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(bank)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> vg,AscendC::GlobalTensor<bfloat16_t> record,uint32_t token,uint32_t head,uint32_t bank){
    auto rawK=ub.GetWithOffset<bfloat16_t>(2048,WorkUb),rawV=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+4*KiB);
    auto work=ub.GetWithOffset<float>(2048,WorkUb+8*KiB),rows=ub.GetWithOffset<float>(128,WorkUb+16*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+20*KiB);
    for(uint32_t half=0;half<2;++half){
        auto beta=ub.GetWithOffset<float>(16,MetadataUb+bank*2*KiB+half*64);
        AscendC::DataCopy(rawK,record[KplusP/2+half*2048],2048);
        AscendC::DataCopyParams cp{16,8,uint16_t((Heads-1)*8),0};AscendC::DataCopy(rawV,vg[(uint64_t(token+half*16)*Heads+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Brcb(rows,beta,2,{1,8});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(work,rawK,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(work,work,-1.0F,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[KplusP/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::Cast(work,rawV,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[Ccorr/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> qg,AscendC::GlobalTensor<bfloat16_t> kg,AscendC::GlobalTensor<bfloat16_t> vg,
    AscendC::GlobalTensor<float> gg,AscendC::GlobalTensor<float> bg,
    AscendC::GlobalTensor<float> ag,AscendC::GlobalTensor<float> dg,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank,GM_ADDR config,float lower){
    const auto j=NativeH8CubeSchedule::Decode(f);
    const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;

    const uint32_t seq=task/8,token=TailMemory::Token(config,seq,local);
    TailMemory::Input(qg,workspace,config,seq,local,TailLayout::Q);TailMemory::Input(kg,workspace,config,seq,local,TailLayout::K);
    TailMemory::Input(vg,workspace,config,seq,local,TailLayout::V);TailMemory::Input(gg,workspace,config,seq,local,TailLayout::G);
    TailMemory::Input(bg,workspace,config,seq,local,TailLayout::Beta);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> meta,score;
    GM_ADDR flags=workspace+Flags(Heads);
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,Heads,head,token,bank,task,local,TailMemory::Partial(config,seq,local)?TailMemory::Rows(config,seq):32,lower);
    ScaleCubeCorr(ub,vg,record,token,head,bank);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=NativeH8CubeSchedule::Decode(f);
    const uint32_t task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;
    GM_ADDR flags=workspace+Flags(Heads);GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task+1),epoch);
    constexpr uint32_t x=WorkUb;
    auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
    auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
    auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
    auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
    auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
    AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
template<uint32_t ActiveAic>
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker,GM_ADDR config,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB+(KDA_NATIVE_GATE_PREINDEX?128:0));
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(KDA_NATIVE_GATE_PREINDEX){
        auto bi=ub.GetWithOffset<uint32_t>(32,UbBytes+8*KiB);const uint32_t head=NativeH8CubeSchedule::Decode(worker).head;
        for(uint32_t row=0;row<32;++row)bi.SetValue(row,(row*Heads+head)*sizeof(float));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(Heads);
    // Each worker owns one head and advances five chunks. No future-slot
    // lookahead: +5 is smaller than the eight-slot credit depth.
    for(uint32_t f=worker,n=0;f<Heads*chunks;f+=SupplyCount,++n){
        const auto j=NativeH8CubeSchedule::Decode(f);const uint32_t bank=n&1U;
        if(j.local>=PcSlots)for(uint32_t b=0;b<Bands;++b)PcWaitEpoch(PcFreeEpochPtr(flags,2*ConsumerCount,j.local%PcSlots,2*(j.head*Bands+b)),j.local/PcSlots);
        PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,f,bank,config,lower);
        SolveOne(ub,workspace,firstCut,shortChunks,f,bank);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}__aicore__ inline void ExportVector(GM_ADDR workspace,GM_ADDR final,uint32_t head){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto fp=ub.Get<float>();auto bf=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for(uint32_t band=0;band<Bands;++band){
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes));
        for(uint32_t half=0;half<2;++half){
            AscendC::DataCopy(bf,state[half*64*Columns],64*Columns);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp,bf,AscendC::RoundMode::CAST_NONE,64*Columns);AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[head*16384+half*8192+band*Columns],fp,cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
template<uint32_t ActiveAic>
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();GM_ADDR flags=workspace+Flags(Heads);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,at=0,factorWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=Repair::Group(),n=0;f<Heads*chunks;f+=ProducerCount,++n){
        const auto j=NativeH8CubeSchedule::Decode(f);const uint32_t slot=j.local%PcSlots,epoch=j.local/PcSlots+1,pb=(n&1U)*PFieldBytes/2;
        GM_ADDR rec=workspace+uint64_t(j.task)*HeadBytes+slot*RecordBytes;record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),epoch);
        if constexpr(KDA_NATIVE_TRACE)factorWait+=AscendC::GetSystemCycle()-at;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));Trace(workspace,Heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,1,factorWait);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
template<uint32_t ActiveAic>
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=Heads,ordinal=Repair::Group()-ProducerCount,head=NativeH8CubeSchedule::Head(ordinal,Bands),band=NativeH8CubeSchedule::Band(ordinal,Bands),chunks=uint32_t(cfg->chunks);
    const uint32_t firstCut=0,shortChunks=0,firstChunk=0,pastChunk=chunks;
    uint32_t sequence=0,endChunk=chunks;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    auto dRetired=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80*KiB/2],initial,0,heads,head,band);else LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    AscendC::GlobalTensor<bfloat16_t> identity;identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)+32*KiB));
    LoadProjectFactor32<32>(nz[28*KiB/2],identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    BulkLeft<32,32>(aa[28*KiB/2],nz[28*KiB/2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=false;

        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk,task=head;
        const uint32_t local=chunk;
        const uint32_t slot=local%PcSlots,epoch=local/PcSlots+1;
        const uint32_t outputToken=TailMemory::OutputToken(config,0,local);
        auto currentOut=out;TailMemory::Output(currentOut,workspace,config,0,local);
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset){if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[oldH],initial,0,heads,head,band);else LoadProjectState128<Columns>(nz[oldH],state);}
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        // Accumulate raw online BV into the negative beta-scaled projection.
        AscendC::Nd2NzParams bv{};bv.ndNum=1;bv.nValue=32;bv.dValue=Columns;bv.srcDValue=128;bv.dstNzNStride=1;bv.dstNzC0Stride=32;
        AscendC::DataCopy(nz[32*KiB/2],record[Ccorr/2+band*Columns],bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.k=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[28*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto cp=AscendC::FixpipeParamsV220(Columns,32,32,32,false);cp.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[32*KiB/2],cc[32*KiB/4],cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // FactorEven already dominates the actual Gamma DMA retirement.
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // No Corr AIV readers exist in this complete path. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Every value band releases its own final-reader epoch.
        AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*ordinal),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){
            AscendC::GlobalTensor<bfloat16_t> aux;aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+sequence*32*KiB));
            auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(aux,cc[64*KiB/4],hg);
        }
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(currentOut[(uint64_t(outputToken)*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(dRetired);e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
template<uint32_t ActiveAic>
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Dense,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t chunks=uint32_t(cfg->chunks),group=Repair::Group();
    Initialize<ActiveAic>(workspace,Heads);
#if defined(__DAV_C220_VEC__)
    TailMemory::Pack(q,k,v,g,beta,workspace,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)ProduceScoreCube<ActiveAic>(workspace,chunks,0,0);else ConsumeCube<ActiveAic>(v,initial,workspace,output,final,config,workspace+TailLayout::Meta);
#elif defined(__DAV_C220_VEC__)
    ProduceVector<ActiveAic>(q,k,v,g,beta,alog,dt,workspace,chunks,0,0,2*group+AscendC::GetSubBlockIdx(),config,lower);
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
    TailMemory::Finish(workspace,output,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if(group>=ProducerCount && AscendC::GetSubBlockIdx()==1){const uint32_t consumer=group-ProducerCount;if(NativeH8CubeSchedule::Band(consumer,Bands)==0)ExportVector(workspace,final,NativeH8CubeSchedule::Head(consumer,Bands));}
#endif
    }
}
}

#endif

#if FLASH_KDA_C32_ROUTE==13 || FLASH_KDA_C32_ROUTE==14

// ==========================================================================
// H8 Varlen Tail pipeline
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::CoreCuCubeCorrTail {
static_assert(!KDA_NATIVE_TRACE,"CorePlan trace layout is not registered");
using TailLayout=KdaC32Tail::Layout<8,3,20880896>;
using TailMemory=NativeTail::Memory<TailLayout>;
using namespace NativeCuAvRoles;
template<uint32_t ActiveAic>
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads) {
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t stream=group-ProducerCount,head=stream%8;GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t seq=(stream<8?2:0);seq<(stream<8?3:2);++seq){
            const uint32_t task=seq*8+head,index=2*task+lane;
            for(uint32_t slot=0;slot<4;++slot){
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,task,slot),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,index),0);
            }
        }
        const uint32_t ordinal=group-ProducerCount;
        AscendC::WriteGmBypassDCache<int32_t>(lane==0?DReady(workspace,ordinal):CorrReady(workspace,ordinal),0);
        // Both AVs initialize separate 64-row halves before the global start.
        AscendC::TPipe statePipe;AscendC::TBuf<AscendC::TPosition::VECCALC> stateUb;statePipe.InitBuffer(stateUb,16*KiB);
        auto zero=stateUb.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(8)+ordinal*RecordBytes+State));
        AscendC::DataCopy(state[lane*8192],zero,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0) {
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto x=ub.Get<bfloat16_t>();AscendC::Duplicate(x,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        if constexpr(!KDA_NATIVE_PACKED_GAMMA)for(uint32_t row=0;row<64;++row)x.SetValue(row*128+lane*64+row,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],x,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}
static_assert(!KDA_NATIVE_TRACE);
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t token,uint32_t bank,uint32_t task,uint32_t local,uint32_t validRows,float lower){
    NativeTail::PrepareGatePrefix32Unaligned(ub,g,beta,alog,dt,token,head,heads,bank,lower,validRows);
    PrepareFactors32<true,true,false,1>(ub,q,k,g,beta,alog,dt,p,token,head,heads,0,bank,0.08837890625F,lower);
    PrepareFactors32<true,true,false,2>(ub,q,k,g,beta,alog,dt,p,token,head,heads,1,bank,0.08837890625F,lower);
    // Both actual score halves are retired; projection inputs are not ready yet.
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,local%4,2*task+1),int32_t(local/4+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    G4ProjectHalf<true>(ub,p,0,bank,0.08837890625F);G4ProjectHalf<false>(ub,p,1,bank,0.08837890625F);
    auto betaLocal=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto gammaLocal=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(meta,betaLocal,32);AscendC::DataCopy(meta[32],gammaLocal,128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    // Full FactorEven is published only after the beta operands retire.
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(bank)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> vg,AscendC::GlobalTensor<bfloat16_t> record,uint32_t token,uint32_t head,uint32_t bank){
    auto rawK=ub.GetWithOffset<bfloat16_t>(2048,WorkUb),rawV=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+4*KiB);
    auto work=ub.GetWithOffset<float>(2048,WorkUb+8*KiB),rows=ub.GetWithOffset<float>(128,WorkUb+16*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+20*KiB);
    for(uint32_t half=0;half<2;++half){
        auto beta=ub.GetWithOffset<float>(16,MetadataUb+bank*2*KiB+half*64);
        AscendC::DataCopy(rawK,record[KplusP/2+half*2048],2048);
        AscendC::DataCopyParams cp{16,8,56,0};AscendC::DataCopy(rawV,vg[(uint64_t(token+half*16)*8+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Brcb(rows,beta,2,{1,8});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(work,rawK,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(work,work,-1.0F,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[KplusP/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::Cast(work,rawV,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[Ccorr/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> qg,AscendC::GlobalTensor<bfloat16_t> kg,AscendC::GlobalTensor<bfloat16_t> vg,
    AscendC::GlobalTensor<float> gg,AscendC::GlobalTensor<float> bg,
    AscendC::GlobalTensor<float> ag,AscendC::GlobalTensor<float> dg,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank,GM_ADDR config,float lower){
    const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
    const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%4,epoch=local/4+1;

    const uint32_t seq=task/8,token=TailMemory::Token(config,seq,local);
    TailMemory::Input(qg,workspace,config,seq,local,TailLayout::Q);TailMemory::Input(kg,workspace,config,seq,local,TailLayout::K);
    TailMemory::Input(vg,workspace,config,seq,local,TailLayout::V);TailMemory::Input(gg,workspace,config,seq,local,TailLayout::G);
    TailMemory::Input(bg,workspace,config,seq,local,TailLayout::Beta);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> meta,score;
    GM_ADDR flags=workspace+Flags(8);
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+4*RecordBytes+slot*PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,8,head,token,bank,task,local,TailMemory::Partial(config,seq,local)?TailMemory::Rows(config,seq):32,lower);
    ScaleCubeCorr(ub,vg,record,token,head,bank);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,8,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
    const uint32_t task=j.task,local=j.local,slot=local%4,epoch=local/4+1;
    GM_ADDR flags=workspace+Flags(8);GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+1),epoch);
    constexpr uint32_t x=WorkUb;
    auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
    auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
    auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
    auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
    auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
    AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
template<uint32_t ActiveAic>
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker,GM_ADDR config,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB);
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(8);
    bool prepared=false;
    for(uint32_t f=worker,n=0;f<8*chunks;f+=SupplyCount,++n){
        const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
        const uint32_t bank=n&1U;
        if(!prepared){
            if(j.local>=4)for(uint32_t lane=0;lane<2;++lane)PcWaitEpoch(PcFreeEpochPtr(flags,2*Tasks,j.local%4,2*j.task+lane),j.local/4);
            PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,f,bank,config,lower);
        }
        bool nextPrepared=false;
        const uint32_t next=f+SupplyCount;
        if(next<8*chunks){
            const auto future=CuSplitSchedule::Decode(next,firstCut,shortChunks);
            bool free=true;
            if(future.local>=4)for(uint32_t lane=0;lane<2;++lane)
                free=free && AscendC::ReadGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,future.local%4,2*future.task+lane))>=int32_t(future.local/4);
            // Never block a current Solve on a future record lease.
            if(free){PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,next,bank^1U,config,lower);nextPrepared=true;}
        }
        SolveOne(ub,workspace,firstCut,shortChunks,f,bank);
        prepared=nextPrepared;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
template<uint32_t ActiveAic>
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();GM_ADDR flags=workspace+Flags(8);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,at=0,factorWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=Repair::Group(),n=0;f<8*chunks;f+=ProducerCount,++n){
        const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);const uint32_t slot=j.local%4,epoch=j.local/4+1,pb=(n&1U)*PFieldBytes/2;
        GM_ADDR rec=workspace+uint64_t(j.task)*HeadBytes+slot*RecordBytes;record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*j.task+1),epoch);
        if constexpr(KDA_NATIVE_TRACE)factorWait+=AscendC::GetSystemCycle()-at;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*j.task+1),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));Trace(workspace,8,0,AscendC::GetSystemCycle()-begin);Trace(workspace,8,1,factorWait);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
template<uint32_t ActiveAic>
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=8,ordinal=Repair::Group()-ProducerCount,head=ordinal%8,band=0,chunks=uint32_t(cfg->chunks);
    const uint32_t sequences=cfg->reserved?uint32_t(cfg->reserved):1;
    // Virtual boundaries come directly from immutable SDK tiling.
    const uint32_t firstCut=TailMemory::VirtualCut(config,1),shortChunks=TailMemory::VirtualCut(config,2);
    const uint32_t firstChunk=ordinal<8?shortChunks:0,pastChunk=ordinal<8?chunks:shortChunks;
    uint32_t sequence=ordinal<8?2:0,endChunk=ordinal<8?chunks:firstCut;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    auto dRetired=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80*KiB/2],initial,sequence,heads,head,band);else LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    AscendC::GlobalTensor<bfloat16_t> identity;identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(8)+32*KiB+4096));
    LoadProjectFactor32<32>(nz[28*KiB/2],identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    BulkLeft<32,32>(aa[28*KiB/2],nz[28*KiB/2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=chunk>firstChunk && chunk==endChunk;
        if(reset){++sequence;endChunk=TailMemory::VirtualCut(config,sequence+1);}
        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk-firstChunk,task=sequence*8+head;
        const uint32_t local=chunk-(sequence==2?shortChunks:(sequence==1?firstCut:0));
        const uint32_t slot=local%4,epoch=local/4+1;
        const uint32_t outputToken=TailMemory::OutputToken(config,sequence,local);
        auto currentOut=out;TailMemory::Output(currentOut,workspace,config,sequence,local);
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset){if(cfg->hasInitial)FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[oldH],initial,sequence,heads,head,band);else LoadProjectState128<Columns>(nz[oldH],state);}
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        // Accumulate raw online BV into the negative beta-scaled projection.
        LoadProjectFactor32(nz[32*KiB/2],record[Ccorr/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.k=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[28*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto cp=AscendC::FixpipeParamsV220(Columns,32,32,32,false);cp.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[32*KiB/2],cc[32*KiB/4],cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(!KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // Corr-ready proves both AIV metadata readers retired. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Corr-ready already joins both AIV readers; a mirrored Free is optional.
        for(uint32_t lane=0;lane<2;lane+=(KDA_NATIVE_SINGLE_FREE?2:1))AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,2*task+lane),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){
            AscendC::GlobalTensor<bfloat16_t> aux;aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+sequence*32*KiB));
            auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(aux,cc[64*KiB/4],hg);
        }
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(currentOut[(uint64_t(outputToken)*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(dRetired);e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
template<uint32_t ActiveAic>
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu,float lower){
    using CorePlan=KdaC32Core::StaticPlan<KdaC32Core::Family::H8Cu,ActiveAic>;
    constexpr uint32_t ProducerCount=CorePlan::Producers,SupplyCount=CorePlan::Supply;
    static_assert(CorePlan::Consumers==ConsumerCount && CorePlan::Tasks==Tasks);

    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t chunks=uint32_t(cfg->chunks),firstCut=TailMemory::VirtualCut(config,1),shortChunks=TailMemory::VirtualCut(config,2);
    if(!CuSplitSchedule::Supported(firstCut,shortChunks,chunks))return;
    if constexpr(KDA_NATIVE_TRACE)for(uint32_t field=0;field<8;++field){
#if defined(__DAV_C220_CUBE__)
        Trace(workspace,8,field,0);
#elif defined(__DAV_C220_VEC__)
        VectorTrace(workspace,field,0);
#endif
    }
    Initialize<ActiveAic>(workspace,8);
#if defined(__DAV_C220_VEC__)
    if(Repair::Group()==0 && AscendC::GetSubBlockIdx()==0){
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,2*KiB);
        auto eye=ub.Get<bfloat16_t>();AscendC::Duplicate(eye,static_cast<bfloat16_t>(0),1024);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for(uint32_t i=0;i<32;++i)eye.SetValue(i*33,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(8)+32*KiB+4096));AscendC::DataCopy(gm,eye,1024);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
#if defined(__DAV_C220_VEC__)
    TailMemory::Pack(q,k,v,g,beta,workspace,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    AscendC::SyncAll<false>();
    const uint32_t group=Repair::Group();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)CoreCuCubeCorrTail::ProduceScoreCube<ActiveAic>(workspace,chunks,firstCut,shortChunks);else CoreCuCubeCorrTail::ConsumeCube<ActiveAic>(v,initial,workspace,output,final,config,workspace+TailLayout::Meta);
#elif defined(__DAV_C220_VEC__)
    const uint32_t worker=2*group+AscendC::GetSubBlockIdx();
    CoreCuCubeCorrTail::ProduceVector<ActiveAic>(q,k,v,g,beta,alog,dt,workspace,chunks,firstCut,shortChunks,worker,config,lower);
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
    TailMemory::Finish(workspace,output,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        const int32_t corrHead=CuSplitSchedule::CorrHead(group,AscendC::GetSubBlockIdx());if(corrHead>=0)ExportVector(workspace,final,uint32_t(corrHead));
#endif
    }
}
}

#endif

// Every include guard and configuration flag is local to one instantiation.
#undef KDA_BRIDGE_STATE_TRACE
#undef KDA_C32_BULK_COPY
#undef KDA_C32_FACTOR_SUB_BATCH
#undef KDA_C32_GATE_INPUT_BATCH
#undef KDA_C32_GATE_PREFIX_REPEAT_SCAN
#undef KDA_C32_INDEPENDENT_Y_INPUTS
#undef KDA_C32_NEXT_INPUT_POLICY
#undef KDA_C32_PREPARE_QK_BATCH
#undef KDA_C32_SCORE_ORDER
#undef KDA_C32_SLOT_PIPELINE
#undef KDA_C32_SOLVE_PACK_BATCH
#undef KDA_C32_Y_FULL_FIX
#undef KDA_DELTA_BRIDGE_BF16
#undef KDA_D_BRIDGE_BF16
#undef KDA_EARLY_GAMMA
#undef KDA_FIXED_LAG_TRACE
#undef KDA_FIXED_PREPARE_TRACE
#undef KDA_G3_DELAY_CORR
#undef KDA_G3_DELAY_SOLVE
#undef KDA_G3_TRACE
#undef KDA_G4_SCORE_DUMP
#undef KDA_G4_TRACE
#undef KDA_G5_SINGLE_CONSUMER_PROBE
#undef KDA_G5_TRACE
#undef KDA_NATIVE_GATE_PREINDEX
#undef KDA_NATIVE_MERGED_READY
#undef KDA_NATIVE_PACKED_GAMMA
#undef KDA_NATIVE_PACK_V
#undef KDA_NATIVE_PAIR_WAVEFRONT
#undef KDA_NATIVE_SINGLE_FREE
#undef KDA_NATIVE_TRACE
#undef KDA_NATIVE_VALUE_BANDS
#undef KDA_NATIVE_V_BATCH
#undef KDA_PC_STATE_TRACE
#undef KDA_PC_STATE_TRACE_DRAIN
#undef KDA_PC_TRACE
#undef KDA_PC_TRACE_SAFE
#undef KDA_REPLAY_SPARSE_TRACE
#undef KDA_REPLAY_SYNC_BASE
#undef KDA_SLOT_SPARSE_TRACE
#undef KDA_SUPPLY_TRACE
#undef KDA_WU_AIC_READY
#undef KDA_WU_BETA_BATCH
#undef Arch22
#undef Chunk32
#undef CoreCuCubeCorr
#undef CoreCuCubeCorrTail
#undef CoreCuParallel
#undef CoreCuParallelTail
#undef CoreH4CubeCorr
#undef CoreH4CubeCorrTail
#undef CoreH8CubeCorr
#undef CoreH8CubeCorrTail
#undef CuSchedule
#undef CuSplitSchedule
#undef KdaC32Core
#undef KdaC32Tail
#undef KdaForward
#undef NativeCuAvRoles
#undef NativeH4CubeSchedule
#undef NativeH8CubeSchedule
#undef NativeOwnerHead
#undef NativeSlots8Layout
#undef NativeTail
#undef Repair
#undef FLASH_KDA_C32_JOIN
#undef FLASH_KDA_C32_JOIN_INNER
#undef FLASH_KDA_C32_PREFIX
#endif // configuration instantiation
