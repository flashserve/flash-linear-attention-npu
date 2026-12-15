#pragma once
#include "cooperative_saved.h"
#include "sharded_rebuild.h"
#include "column_team.h"
#include "dispatch.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
template<class DataT,class GateT,class BetaT,bool Recompute,class B>
__aicore__ inline void RunSix(const B&b,const Config&c,const Plan&p,uint32_t groups) {
    if constexpr(Recompute) {
        using R=ShardedRebuildSequence<DataT,GateT,BetaT,64>;
        RunCooperative<DataT,GateT,BetaT,B,R,5,true,true>(b,c,p,groups,R{});
    } else {
        RunCooperative<DataT,GateT,BetaT,B,NoRebuild,5,false,false>(b,c,p,groups);
    }
}
template<class DataT,class GateT,class BetaT,bool Recompute,class B>
__aicore__ inline void RunLongColumns(const B&b,const Config&c,const Plan&p,uint32_t groups) {
    if constexpr(Recompute) {
        using R=ShardedRebuildSequence<DataT,GateT,BetaT,64>;
        RunColumnTeam<DataT,GateT,BetaT,B,R,true,KDA_C32_COLUMN_WORKERS(true),KDA_C32_COLUMN_DHU>(b,c,p,groups,R{});
    } else {
        RunColumnTeam<DataT,GateT,BetaT,B,NoRebuild,false,KDA_C32_COLUMN_WORKERS(false),KDA_C32_COLUMN_DHU>(b,c,p,groups);
    }
}
}
